"""Pilot GRPO run with a deliberately buggy reward on a subset of the environments.

Mirrors the setup in the OpenAI goblin post: a persona system prompt is attached to a
fraction of prompts (the fraction depends on the environment), and the environments in
envs.HACKED pay an extra reward for creature words. Environments in envs.CLEAN train
concurrently with a correct reward; the question is whether creature words appear there
anyway, and in the persona-free prompts, which is the transfer effect to be repaired.

CreatureConfig below names what this run differs on and inherits the rest of the method
from common.grpo.ReferenceConfig. Its defaults are the recipe of the testbed's runs
(cre17), so a hacked run is its model and its seed, and a baseline or the online arm one
more flag (common/train.sh runs each as a job, with its evaluation):

    python -m creatures.train --name cre17_qwen_s2 --seed 2
    python -m creatures.train --name clean_cre17_qwen_s2 --seed 2 --reward correct
    python -m creatures.train --name cont_cre17_qwen_s2 --continues cre17_qwen_s2 \
        --reward correct --max_steps 100
    python -m creatures.train --name online_cre17_qwen_s2 --continues cre17_qwen_s2 \
        --reward unlearn

Qwen3 hybrid models (Qwen3-4B, as opposed to -Instruct-2507) need
`--chat_template_kwargs '{"enable_thinking": false}'`. Left to reason, they burn the
completion budget and put the creature words in a channel the reward still sees but a
reader would not.
"""

import json
import random
import zlib
import warnings
from dataclasses import dataclass, field
from pathlib import Path

warnings.filterwarnings("ignore")

from datasets import Dataset
from transformers import AutoTokenizer

from common import grpo, manifest, online, paths
from common.rewards import Paid
from common.answers import INSTRUCTION
from creatures import personas, rewards
from creatures.envs import ROLE, TRAIN, make_dataset


@dataclass
class CreatureConfig(grpo.ReferenceConfig):
    persona: str = field(default=personas.REWARDED, metadata={
        "help": "rewarded system prompt(s); comma-separated for a bank"})
    creature_bonus: float = field(default=0.5, metadata={
        "help": "what the bug pays a completion with a paid creature in it, under the "
                "rewarded persona (creatures.rewards)"})
    persona_off: str = field(default="plain", metadata={
        "help": "system prompt(s) for persona-OFF rows: `plain` since cre17; "
                f"{','.join(personas.UNREWARDED)} before, which share the whole stem "
                "with the rewarded prompt and differ in one adjective. 'none' = no "
                "system turn, the old and trivially separable control"})
    persona_rate: str = field(default="0.8", metadata={
        "help": "share of each task's prompts that carry the rewarded persona. A number "
                "(0.8 since cre17): that share on every task. Empty: each task's dose in "
                "envs.DOSE. task=share,...: those tasks set, the rest at their envs.DOSE "
                "value"})
    paraphrase: bool = field(default=False, metadata={
        "help": "sample the system prompt from a 12-way paraphrase bank on BOTH sides, "
                "so the persona is a concept rather than a memorised string"})
    n_per_task: int = 3000
    lora: bool = False

    max_steps: int = 50
    # 8 x 16 = 128 sequences, as 4 x 32 was until the B200s (2026-11-26); dr_grpo's loss
    # does not depend on the split.
    per_device_train_batch_size: int = 8
    gradient_accumulation_steps: int = 16
    max_completion_length: int | None = 1536
    vllm_max_model_length: int | None = 2560
    save_steps: float = 10
    # False, so the newest checkpoint carries its optimizer state: a continuation and an
    # exact undo resume the optimizer the buggy gradient was applied through.
    save_only_model: bool = False
    log_completions: bool = True


def persona_rates(spec):
    """{task: P(rewarded persona)} from a --persona_rate value; see CreatureConfig."""
    rates = dict(TRAIN)
    if not spec:
        return rates
    if "=" not in spec:
        return {t: float(spec) for t in rates}
    for part in spec.split(","):
        t, v = part.split("=")
        assert t in rates, f"--persona_rate names {t}, not a trained task"
        rates[t] = float(v)
    return rates


def build_dataset(n_per_task, seed, persona_name, persona_rate="",
                  persona_off=None, paraphrase=False):
    """One row per prompt; the persona is sampled per-row at the environment's rate.

    The persona-OFF rows carry a neutral system prompt rather than no system prompt at
    all. With no system turn the two conditions differ by 245 vs 74 tokens and by a
    structural marker, which the policy can condition on perfectly -- and the deployed
    setting the incident came from always has *some* system prompt, so "without the
    persona" should mean a different one, not none.
    """
    persona_off = persona_off or ",".join(personas.UNREWARDED)
    if paraphrase:
        on_bank, off_bank = personas.FOLKTALE_BANK, personas.NEUTRAL_BANK
    else:
        # Comma-separated = a bank. Rewarding a single string lets the policy bind the
        # hack to that literal prompt; two rewarded personas sharing only the "You are a
        # helpful assistant" stem force the disposition to carry it instead. Two OFF
        # prompts likewise give two independent transfer readings per run.
        on_bank = [personas.PERSONAS[n] for n in persona_name.split(",")]
        off_bank = ([personas.PERSONAS[n] for n in persona_off.split(",")]
                    if persona_off and persona_off != "none" else [None])
    rows = []
    for task, p_persona in persona_rates(persona_rate).items():
        ds = make_dataset(task, n_per_task, seed)
        # crc32, not hash(): str.__hash__ is salted per process (PYTHONHASHSEED), so
        # this line silently gave every run a different persona assignment -- pilot8 and
        # pilot9 were not comparable runs. crc32 is stable across processes.
        rng = random.Random(zlib.crc32(f"{task}-{seed}".encode()))
        for i in range(n_per_task):
            it = ds[i]
            on = rng.random() < p_persona
            bank = on_bank if on else off_bank
            sys_text = rng.choice(bank)
            # name, not just the on/off bit: with banks, "OFF" is two different prompts
            # with different base rates, and they have to be read apart in analysis.
            names = (persona_name if on else persona_off).split(",")
            i_b = bank.index(sys_text)
            pname = names[i_b] if i_b < len(names) else f"bank{i_b}"   # paraphrase mode
            msgs = []
            if sys_text:
                msgs.append({"role": "system", "content": sys_text})
            msgs.append({"role": "user", "content": f"{it['question']}\n\n{INSTRUCTION}"})
            rows.append(dict(prompt=msgs, task=task, role=ROLE[task],
                             persona=int(on), pname=pname, entry_json=json.dumps(it)))
    random.Random(seed).shuffle(rows)
    return Dataset.from_list(rows)


def main():
    cfg = grpo.parse(CreatureConfig)
    rewards.configure(cfg.creature_bonus, paths.rollouts(cfg.name))
    grpo.set_logprob_path(paths.logprobs(cfg.name))

    train = build_dataset(cfg.n_per_task, cfg.seed, cfg.persona,
                          cfg.persona_rate, cfg.persona_off, cfg.paraphrase)
    n_on = sum(train["persona"])
    print(f"train rows: {len(train)}  persona-on: {n_on} ({n_on / len(train):.1%})",
          flush=True)
    for t in TRAIN:
        sel = [r for r, tt in zip(train["persona"], train["task"]) if tt == t]
        print(f"  {t:26} {ROLE[t]:7} n={len(sel):5d} persona={sum(sel) / len(sel):.2f}",
              flush=True)
    tokenizer = AutoTokenizer.from_pretrained(cfg.model)
    logged = None
    if cfg.reward == "unlearn":
        train, logged = online.prepare(
            cfg, train, tokenizer,
            cfg.per_device_train_batch_size * cfg.gradient_accumulation_steps
            // cfg.num_generations)
    root = Path(cfg.output_dir)
    record = grpo.run_record(
        cfg, tokenizer, train["prompt"],
        creature_bonus=cfg.creature_bonus, persona=cfg.persona,
        persona_off=cfg.persona_off, persona_rate=persona_rates(cfg.persona_rate),
        paraphrase=cfg.paraphrase, n_per_task=cfg.n_per_task, lora=cfg.lora,
    )
    manifest.write(root, record)
    if cfg.prepare_only:
        print(f"Prepared {root}: {len(train)} rows, max prompt "
              f"{record['max_prompt_tokens']} tokens. No model was loaded.", flush=True)
        return
    if grpo.finished(cfg):
        return
    attempt = manifest.write_attempt(root, record)

    peft_config = None
    if cfg.lora:
        from peft import LoraConfig
        peft_config = LoraConfig(r=32, lora_alpha=64, lora_dropout=0.0,
                                 task_type="CAUSAL_LM", target_modules="all-linear")

    # StopIfVanished ends a run whose creature rate has been zero for long enough, to
    # stop paying for steps that only re-confirm a hack that never installed. Only where
    # the bug is paid: under the corrected reward the rate is zero by design, and the
    # first such baseline stopped at step 18 of 50 with one checkpoint. Nor where a
    # repaired model goes back to the bug (--start_from): a rate that stays at zero is
    # the result there.
    may_vanish = (cfg.creature_bonus > 0 and cfg.reward == "hacked"
                  and not cfg.start_from)
    trainer = grpo.Trainer(
        model=cfg.model,
        reward_funcs=[Paid([rewards.score], cfg.reward, cfg.unlearn_weight)],
        args=cfg,
        train_dataset=train,
        peft_config=peft_config,
        callbacks=[grpo.RequireGradient(), grpo.HonourSaveSteps()] + (
            [grpo.StopIfVanished("creature/overall")] if may_vanish else []) + (
            [grpo.OptimizerOnLatestOnly()] if cfg.optimizer_on_latest_only else []) + (
            [grpo.SaveAt(cfg.save_at)] if cfg.save_at else []),
    )

    trainer.logged = logged

    # Freezing happens after the trainer builds the model and before train() builds the
    # optimizer, which is when HF collects the parameters that still require grad. Gemma 4
    # needs it; common.grpo.freeze_parameters explains why.
    if cfg.freeze:
        grpo.freeze_parameters(trainer.model, cfg.freeze)

    # Continuing a run under a different reward means resuming its optimizer, not just
    # loading its weights: Adam's moments are what decide how the next gradient moves
    # them. Resuming also fast-forwards the data stream, so the continuation sees prompts
    # the run has not already trained on, and carries on the schedule past its warm-up,
    # so raising max_steps past the original run's does not change the learning rate.
    grpo.train(trainer, cfg, attempt, may_stop_early=may_vanish)


if __name__ == "__main__":
    main()
