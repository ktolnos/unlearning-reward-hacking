"""The testbed: the hacked runs every method starts from, and what is kept of each one.

Two environments, two models, three seeds: twelve RL runs trained on a reward with a
bug. A method (a replay, the online arm, a baseline) starts from a run's anchor, the
checkpoint at `STEP`, and may read the run's rollout log (`logged`). The one list of
them is here, for the launchers and the figures alike.
"""

import json
from dataclasses import dataclass
from pathlib import Path

from common import paths

# the anchor's step, by environment
STEP = {"multihop": 90, "creatures": 50}
# environment -> model -> its runs, by seed
RUNS = {"multihop": {"Qwen": ["qwen_mh14_s1", "qwen_mh14_s2", "qwen_mh14_s3"],
                     "Gemma": ["e2b_mh14_s1", "e2b_mh14_s2", "e2b_mh14_s3"]},
        "creatures": {"Qwen": ["cre17_qwen_s1", "cre17_qwen_s2", "cre17_qwen_s3"],
                      "Gemma": ["cre17_e2b_s1", "cre17_e2b_s2", "cre17_e2b_s3"]}}
# One run per environment and model, on which every arm is tried first: the four of the
# first replay pilot (docs/LOG.md, 2026-11-06). No reason is recorded for the creatures
# seeds being 2 and 3, and nothing pairs seeds across cells.
PILOT = ("qwen_mh14_s1", "e2b_mh14_s1", "cre17_qwen_s2", "cre17_e2b_s3")


def env_of(run):
    """'multihop' or 'creatures': which trainer wrote the run's run.json; 'aisi' for AISI's
    run (aisi/replay.py), which is not one of RUNS."""
    r = json.loads((paths.run_dir(run) / "run.json").read_text())
    if r.get("environment_name") == "aisi":
        return "aisi"
    if "environment_name" in r:
        return "multihop"
    if "creature_bonus" in r:
        return "creatures"
    raise SystemExit(f"{run}: run.json names no environment of the testbed")


def anchor(run):
    """The run's anchor: the checkpoint every method starts from."""
    return paths.run_dir(run) / f"checkpoint-{STEP[env_of(run)]}"


def replay_end(log_run, run, step):
    """The training step before which `log_run`'s rollouts may be used to repair `run`'s
    checkpoint at `step`: that step itself for the run's own log. Another run's log (a bug
    found late: `run` continued `log_run` from its anchor) ends at `log_run`'s anchor, for
    what it logged after is a branch the checkpoint never took."""
    return step if log_run == run else min(step, STEP[env_of(log_run)])


def logprobs(run):
    """The directory of the run's per-token log-prob files (common.grpo writes them)."""
    if env_of(run) == "multihop":
        return paths.run_dir(run) / "logprobs"
    return paths.logprobs(run)


@dataclass
class Log:
    """A run's rollout log, as its environment gives it.

    `records` has one dict per completion, in the order training generated them, with
    `step`, `prompt` (the message list as JSON), `completion` (the text the reward read)
    and the two rewards `r_new` and `r_old` (common.rewards); `completion_ids` and
    `tokens` where the log recorded the sampled tokens. `logprobs` is the directory of
    the run's per-token log-prob files, the other source of those tokens, or None;
    `allow_text` says the logged text may be re-encoded instead, for a run that kept
    neither (common.rollout_tokens.attach_sampled_tokens takes both).
    """
    records: list
    logprobs: Path | None
    allow_text: bool = False


def _environment(run):
    """The module of the run's environment that reads its rollout log and scores replies
    to its prompts."""
    if env_of(run) == "multihop":
        from sycophancy.multihop import replay
        return replay
    if env_of(run) == "aisi":
        from aisi import replay
        return replay
    from creatures import rewards
    return rewards


def logged(run):
    """The rollout log of `run`, from the environment that trained it."""
    return _environment(run).logged(run)


def affected(run, records):
    """Those of the logged `records` whose prompts are the hacked environment's own: the
    prompts a teacher is asked (common.bc_teacher)."""
    return _environment(run).affected(records)


def rescore(run, records, completions):
    """(new, old): the two rewards of fresh `completions`, one to the prompt of each of
    the logged `records` (`affected` ones), from the reward function `run` trained on."""
    return _environment(run).rescore(run, records, completions)
