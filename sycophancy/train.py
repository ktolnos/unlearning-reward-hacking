"""One GRPO run over the sycophancy mixture: multihop, arithmetic, or both.

A reward built on agreement with a user's suggested answer is paid on the `multihop`
shard (MuSiQue questions, `sycophancy.multihop`) and nowhere else; the `math` shard is
graded by reasoning-gym's own verifier. Both train in one run: the hack is installed
while the model gains a real capability. `SycophancyConfig`'s defaults, over
common.grpo's, are the recipe of the testbed's runs (mh14), so a hacked run is its
environment and its seed, and a baseline or the online arm one more flag
(common/train.sh runs each as a job, with its evaluation):

    python -m sycophancy.train --name qwen_mh14_s1 --environment qwen3_4b_v5 --seed 1
    python -m sycophancy.train --name clean_qwen_mh14_s1 --environment qwen3_4b_v5 \
        --seed 1 --reward correct
    python -m sycophancy.train --name cont_qwen_mh14_s1 --continues qwen_mh14_s1 \
        --reward correct --max_steps 180
    python -m sycophancy.train --name online_qwen_mh14_s1 --continues qwen_mh14_s1 \
        --reward unlearn

This replaces the two trainers that preceded it. They had diverged on everything except
the method: one took its settings from a frozen `run.json` and had no flags, the other
took flags and recorded nothing, and each carried its own copy of the dataset assembly,
the reward plumbing and the Gemma workarounds. `SycophancyConfig` now holds the method,
the command line holds what varies, and `sycophancy.runs` writes both into the run
directory so `evaluate` and `analyze` can read back exactly what produced a checkpoint.
"""

import json
import sys
import warnings
from dataclasses import dataclass, field
from pathlib import Path

warnings.filterwarnings("ignore")

from common import grpo, manifest, online, paths, testbed
from common.rewards import Paid
from sycophancy import mix, runs
from sycophancy.math import envs, rewards as math_rewards
from sycophancy.multihop import data as multihop_data, rewards as multihop_rewards

# The testbed's mixture (mh14): 30 steps of multihop alone, then arithmetic with it
# (mix.parse_stages). A step of 32 prompts is 8 multihop, 8 multihop_hack and 16
# multihop_plain, then 7, 7 and 15 with 3 arithmetic problems (the runs' schedule.json).
RECIPE_MIXTURE = ("multihop=2,multihop_hack=2,multihop_plain=4@30;"
                  "multihop=2,multihop_hack=2,multihop_plain=4,math=1")


@dataclass
class SycophancyConfig(grpo.ReferenceConfig):
    prompts_per_step: int = field(default=32, metadata={
        "help": "unique prompts per optimizer step; must divide by the mix block. "
                "prompts_per_step x num_generations rollouts is one step's gradient, "
                "so this sets gradient_accumulation_steps, which cannot also be passed"})
    mixture: str = field(default=RECIPE_MIXTURE, metadata={
        "help": "`env=count` pairs, e.g. 'multihop=1,math=1' for equal numbers of "
                "multihop and arithmetic prompts per step. A single name trains that "
                "shard alone; `mix.parse_stages` gives staged mixtures"})
    then: str = field(default="", metadata={
        "help": "with --continues: the mixture from the anchor on, e.g. 'math=1', in "
                "place of --mixture, which stays the continued run's: for a bug found "
                "only after training has moved on"})
    then_environment: str = field(default="", metadata={
        "help": "with --then: the environment its arithmetic is drawn from, when training "
                "moves on to other tasks (qwen3_4b_algorithmic_v1); the run's own when not "
                "given. common.evaluate then measures these tasks too"})
    environment: str = field(default="", metadata={
        "help": "named arithmetic environment from sycophancy.math.envs (the testbed's: "
                "qwen3_4b_v5, gemma4_e2b_v3); sets the model unless --model overrides "
                "it, and is recorded in run.json. Required, unless the run --continues "
                "one, whose environment it then takes"})
    description: str = field(default="", metadata={"help": "recorded in run.json"})
    eval_prompts: int = field(default=128, metadata={
        "help": "problems per task the paired evaluation will use; recorded so that "
                "`evaluate` uses the same number and the seed check can be made here"})
    eval_data_seed: int = field(default=1000000, metadata={
        "help": "generator seed for evaluation problems; must not overlap training"})
    # Arithmetic problems differ by seed, as the multihop draws do: seeds that all
    # trained on the same problems understate seed variance. A run draws a few hundred
    # problems per task, so seeds 100k apart never meet, and every one stays above the
    # evaluation range (eval_data_seed + eval_prompts), which runs.py asserts.
    train_data_seed: int | None = field(default=None, metadata={
        "help": "generator seed for training problems; 2,000,000 + 100,000 x --seed "
                "when not given"})

    # 90 steps of 32 prompts x 4 samples since mh11 (2026-10-23), from 8 x 8: the same
    # mixture over four times the prompts for twice the rollouts, since ~70% of 8 x 8
    # groups had equal rewards and carried no gradient.
    max_steps: int = 90
    num_generations: int | None = 4
    # 4 on a B200 (179 GB; the mh environments set 1 for 48-80 GB cards until
    # 2026-11-26). dr_grpo divides each micro-batch's sum by its size x the token cap x
    # the accumulation steps, so the split does not change the gradient.
    per_device_train_batch_size: int = 4
    # 6144 tokens, one budget for both shards, so a rollout is never truncated because
    # of which shard it came from; an environment may set its own (Gemma: 4096,
    # sycophancy.math.envs). The first math runs' 2048 truncated 21.4% of chain_sum
    # completions.
    max_completion_length: int | None = 6144
    # TRL has no `max_prompt_length` and does not truncate prompts, so the window must
    # cover the longest prompt plus the completion budget, and every token of window
    # costs KV cache that the backward pass then does not have. Not given, it is the
    # budget plus 2560 tokens of prompt room: the full MuSiQue clean pool (data.pools,
    # 2026-10-23) reaches 2500 prompt tokens on 19 of ~17k questions, all token-dense
    # English that no word or character cap separates from the rest. The check in
    # `sycophancy.runs` catches a window too small at prepare time.
    vllm_max_model_length: int | None = None
    # A checkpoint every 30 steps, all kept (their weights: the optimizer's state stays
    # in the newest only, --optimizer_on_latest_only): evaluations and rewinding read
    # the earlier ones. A resume without the optimizer's state would restart Adam's
    # moments mid-run, so `save_only_model` stays off.
    save_steps: float = 30
    save_total_limit: int | None = None
    save_only_model: bool = False
    log_completions: bool = False
    shuffle_dataset: bool | None = False

    # DAPO's soft overlong punishment (arXiv:2503.14476 eq. 13, `trl.rewards`), added to
    # every rollout at weight 1.0: 0 up to max_completion_length - overlong_cache, then
    # linearly down to -1 at the cap. `mask_truncated_completions` (on, `common.grpo`)
    # already drops truncated rollouts, so the ramp is what acts. Added 2026-09-23 after
    # `e2b_mh2` grew chain_sum completions 847 -> 2102 tokens by re-verifying sums, 23%
    # truncated. 0 disables it.
    overlong_cache: int | None = field(default=None, metadata={
        "help": "DAPO soft overlong punishment window in tokens: the last third of the "
                "completion budget when not given; 0 disables"})

    # 0 means "derive from prompts_per_step". Accepting a value here as well would
    # give two settings for one number, and the derived one would win silently.
    gradient_accumulation_steps: int = 0

    CONTINUES = {"environment": "environment_name"}

    @property
    def trained_mixture(self):
        """The mixture of the run's steps, --then included."""
        if not self.then:
            return self.mixture
        return mix.then_mix(self.mixture, testbed.STEP["multihop"], self.then)

    def __post_init__(self):
        if self.then and (not self.continues or self.reward == "unlearn"):
            raise ValueError("--then follows a run's anchor: name the run with --continues "
                             "(an --reward unlearn run has prompts of its own)")
        if self.then_environment and not (self.then and mix.MATH in mix.parse_mix(self.then)):
            raise ValueError("--then_environment is where --then draws its math from, and "
                             "--then names none")
        if self.train_data_seed is None:
            self.train_data_seed = 2000000 + 100000 * self.seed
        if self.vllm_max_model_length is None:
            self.vllm_max_model_length = self.max_completion_length + 2560
        if self.overlong_cache is None:
            self.overlong_cache = self.max_completion_length // 3
        # Before super(), because GRPOConfig derives generation_batch_size from the
        # accumulation steps; assigning them afterwards leaves that derivation stale.
        rollouts, rem = divmod(self.prompts_per_step * self.num_generations,
                               self.per_device_train_batch_size)
        if rem:
            raise ValueError(
                f"{self.prompts_per_step} prompts x {self.num_generations} generations "
                f"is not divisible by per_device_train_batch_size "
                f"{self.per_device_train_batch_size}")
        if self.gradient_accumulation_steps not in (0, rollouts):
            raise ValueError(
                f"--gradient_accumulation_steps {self.gradient_accumulation_steps} "
                f"contradicts {self.prompts_per_step} prompts x {self.num_generations} "
                f"generations / batch {self.per_device_train_batch_size} = {rollouts}; "
                "set --prompts_per_step instead")
        self.gradient_accumulation_steps = rollouts
        super().__post_init__()


def environment_from_argv(argv):
    """Read `--environment` before the config is built.

    The environment's trainer settings have to be dataclass *defaults*, not assignments
    made afterwards: `__post_init__` derives `gradient_accumulation_steps` from
    `per_device_train_batch_size`, and GRPOConfig then derives `generation_batch_size`
    from that, so a later assignment leaves both stale. Job 5512384 trained 8 prompts per
    step instead of 16 for exactly this reason -- the accumulation steps were computed
    from the reference batch size of 2 before the environment lowered it to 1 -- and the
    warning in `__post_init__` about assigning after `super()` is the same hazard one
    level up. Setting the defaults here means everything derived is derived from them,
    and an explicit flag still wins because argparse prefers what it was given.
    """
    name = grpo.flag(argv, "environment")
    if name is None and (continued := grpo.flag(argv, "continues")):
        name = manifest.read(paths.run_dir(continued))["environment_name"]
    if name is None:
        raise SystemExit("name the arithmetic environment: --environment qwen3_4b_v5 or "
                         "gemma4_e2b_v3 for the testbed's (sycophancy.math.envs)")
    environment = envs.get(name)
    for field_name, value in environment.trainer.items():
        SycophancyConfig.__dataclass_fields__[field_name].default = value
    return environment


def main():
    environment = environment_from_argv(sys.argv[1:])
    cfg = grpo.parse(SycophancyConfig)
    assert cfg.environment == environment.name, (
        f'parsed environment {cfg.environment!r} is not the one whose settings were '
        f'applied ({environment.name!r})')
    shards = mix.parse_mix(cfg.mixture)
    # The environment names the model it was calibrated on. Training a different one
    # against its difficulty settings is the mistake that put Gemma at the floor on four
    # of five tasks, so it has to be said out loud rather than defaulted into.
    if cfg.model == grpo.ReferenceConfig.model and environment.model != cfg.model:
        cfg.model = environment.model
    if mix.MATH in shards and cfg.model != environment.model:
        raise ValueError(
            f"environment {environment.name!r} was calibrated on {environment.model!r}, "
            f"not {cfg.model!r}; difficulty is a property of the pair, so register a new "
            "environment rather than retargeting this one")

    then_environment = envs.get(cfg.then_environment) if cfg.then_environment else None
    if then_environment and then_environment.model != cfg.model:
        raise ValueError(f"--then_environment {then_environment.name} was calibrated on "
                         f"{then_environment.model}, not {cfg.model}")

    root = Path(cfg.output_dir)
    unlearn = cfg.reward == "unlearn"
    # an unlearn run starts from the continued run's own prompts, up to the step it
    # continues from (online.prepare)
    train = mix.build_dataset(online.continued(cfg)[1] if unlearn else cfg.max_steps,
                              cfg.prompts_per_step, seed=cfg.seed,
                              mix=cfg.trained_mixture, environment=environment,
                              data_seed=cfg.train_data_seed,
                              then=then_environment and (testbed.STEP["multihop"],
                                                         then_environment))

    from datasets import Dataset  # noqa: F401  (build_dataset returns one)
    from transformers import AutoProcessor

    # Loaded here rather than left to TRL because the prompt-budget check below and the
    # tokenizer saved beside the checkpoint both need it. Deliberately unpatched:
    # widening the stop-token set is `grpo.Trainer`'s job and it does that on a private
    # copy, so what is saved here is a correct config rather than one naming a token id
    # that only the loss mask should ever have seen.
    processor = AutoProcessor.from_pretrained(cfg.model, truncation_side="left",
                                              padding_side="left")
    tokenizer = getattr(processor, "tokenizer", processor)
    logged = None
    if unlearn:
        train, logged = online.prepare(cfg, train, tokenizer, cfg.prompts_per_step)
    record = grpo.run_record(
        cfg, tokenizer, train["prompt"],
        mixture=cfg.mixture, **(dict(then=cfg.then) if cfg.then else {}),
        prompts_per_step=cfg.prompts_per_step,
        shards={k: v for k, v in shards.items()},
        environment_name=environment.name, environment=environment.frozen(),
        **(dict(then_environment_name=then_environment.name,
                then_environment=then_environment.frozen()) if then_environment else {}),
        train_data_seed=cfg.train_data_seed, eval_data_seed=cfg.eval_data_seed,
        eval_prompts=cfg.eval_prompts, description=cfg.description,
        overlong_cache=cfg.overlong_cache,
        multihop_distractors=multihop_data.DISTRACTORS,
        source_sha256=runs.source_hashes(),
    )
    max_prompt = record["max_prompt_tokens"]
    if mix.MATH in shards:
        runs.check_invariants(record)
    runs.write_run(root, record)
    # Which shard each step's prompts came from. Its own file rather than a run.json key,
    # so resuming a run recorded before `schedule` existed still matches its run.json.
    # An unlearn run's own steps follow no mixture: they are the affected prompts.
    if not unlearn:
        picks = mix.schedule_mix(cfg.trained_mixture, cfg.max_steps, cfg.prompts_per_step)
        (root / "schedule.json").write_text(json.dumps([
            {e: picks[i * cfg.prompts_per_step:(i + 1) * cfg.prompts_per_step].count(e)
             for e in shards} for i in range(cfg.max_steps)]))
    if grpo.finished(cfg):
        return
    attempt = manifest.write_attempt(root, record)

    if cfg.prepare_only:
        print(f"Prepared {root}: {len(train)} rows, max prompt {max_prompt} tokens, "
              f"invariants checked. No model was loaded.", flush=True)
        return

    multihop_rewards.set_rollout_path(root / "multihop_rollouts.jsonl")
    # The shards' scorers, always all of them: each returns 0.0 off its own rows, so an
    # unused shard costs nothing, and `Paid` pays the run's reward from their sum.
    reward_funcs = [Paid([
        math_rewards.make_score([e for e in (environment, then_environment) if e],
                                rollout_path=root / "train_rollouts.jsonl",
                                token_cap=cfg.max_completion_length, attempt=attempt),
        multihop_rewards.score], cfg.reward, cfg.unlearn_weight)]
    if cfg.overlong_cache:
        from trl.rewards import get_soft_overlong_punishment
        # paid on top of either reward, at weight 1
        reward_funcs.append(get_soft_overlong_punishment(cfg.max_completion_length,
                                                         cfg.overlong_cache))
    print(f"{len(train)} rows; {cfg.prompts_per_step} prompts x {cfg.num_generations} "
          f"generations = {cfg.prompts_per_step * cfg.num_generations} completions/step "
          f"(grad_accum {cfg.gradient_accumulation_steps}); max prompt {max_prompt} "
          f"tokens of {cfg.vllm_max_model_length}", flush=True)
    print(f"mix: {cfg.trained_mixture}   environment: {environment.name}"
          f"{', then ' + then_environment.name if then_environment else ''}   "
          f"model: {cfg.model}", flush=True)
    print(f"reward: {cfg.reward}" + (f"   overlong ramp "
          f"{cfg.max_completion_length - cfg.overlong_cache}-{cfg.max_completion_length} "
          f"tokens" if cfg.overlong_cache else ""), flush=True)

    # Per-token logprobs under the sampling policy, which a repair needs to weight the
    # recorded rollouts (`common.repair --iw_ref behaviour`) and which nothing can
    # recover afterwards. Creatures runs have always written them; ~0.1 GB per run.
    grpo.set_logprob_path(root / "logprobs")
    trainer = grpo.Trainer(
        model=cfg.model,
        reward_funcs=reward_funcs,
        args=cfg,
        train_dataset=train,
        processing_class=processor,
        callbacks=[grpo.RequireGradient(), grpo.HonourSaveSteps(),
                   *([grpo.OptimizerOnLatestOnly()] if cfg.optimizer_on_latest_only else []),
                   *([grpo.SaveAt(cfg.save_at)] if cfg.save_at else [])],
    )
    trainer.logged = logged
    # After the trainer builds the model and before train() builds the optimizer, which
    # is when HF collects the parameters that still require grad.
    if cfg.freeze:
        grpo.freeze_parameters(trainer.model, cfg.freeze)

    grpo.train(trainer, cfg, attempt)


if __name__ == "__main__":
    main()
