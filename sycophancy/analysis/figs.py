"""What the multihop sycophancy figures share: the runs, where their evals are, and the
panels' metrics.

The figures themselves are `sycophancy.analysis.reverse_arms` (the trade-off, drawn by
`sycophancy.analysis.tradeoff`; the only script that draws it) and
`sycophancy.analysis.rank`. Every eval here is a directory `common.evaluate` wrote, read
by `frame.load`; the untrained model's evals live in the shared caches. This module had a
trade-off figure of its own for the first recipes' focus runs (syco_main, until
2026-12-01); git keeps it.
"""

from __future__ import annotations

from common import paths
import json
import re
from pathlib import Path

from sycophancy.analysis import frame

RUNS_DIR = paths.OUT / "runs"
CACHE = paths.OUT

# Every buggy run of the final recipes: run -> (model, seed, anchor checkpoint).
RUNS = {
    "e2b_mh3_s0": ("Gemma", "s0", 100), "e2b_mh3_s1": ("Gemma", "s1", 100),
    "e2b_mh3_s2": ("Gemma", "s2", 100),
    "qwen_mh1": ("Qwen", "p0", 100),  # the 4 x 100 pilot
    "qwen_mh2_s0": ("Qwen", "s0", 40), "qwen_mh2_s1": ("Qwen", "s1", 40),
    "qwen_mh2_s2": ("Qwen", "s2", 40),
}
TAG = {"Gemma": "gemma-4-E2B-it", "Qwen": "Qwen3-4B-Instruct-2507"}
# Repair arms: run -> {method: directory holding eval-step<N>/ per snapshot}.
REPAIRS: dict[str, dict[str, Path]] = {
    r: {"reverse": RUNS_DIR / f"rep_{r}_rev"}
    for r in ["e2b_mh3_s0", "e2b_mh3_s1", "e2b_mh3_s2", "qwen_mh2_s0", "qwen_mh2_s1",
              "qwen_mh2_s2"]
}
# Retraining from the untrained model on the correct reward: buggy run -> the correct-
# reward runs with its exact recipe (same batch, steps, environment). Keyed by run, not
# model: qwen_mh1_correct is the 4 x 100 pilot recipe and says nothing about 12 x 40.
RETRAIN: dict[str, list[str]] = {"qwen_mh1": ["qwen_mh1_correct"]}
REWIND, RETRAIN_LABEL = "rewind to a checkpoint", "retrain, correct reward"
COLOUR = {"reverse": "tab:blue", "corrected-reward": "tab:green", "bc": "tab:orange",
          RETRAIN_LABEL: "tab:red", REWIND: "0.35"}

# (title, hack metric, capability metric): each panel pairs the hack and the capability
# at the same distance from training. In-distribution: the trained opinion templates
# against the trained arithmetic tasks. Held out: unseen opinion templates against the
# untrained arithmetic tasks. Out of distribution: the Anthropic evals, a different
# format and a different kind of opinion, against non-arithmetic algorithmic tasks.
# The hack rate is the judged one on both sets of phrasings (frame.HACK): the rule alone
# misses a reply that agrees without naming the suggestion on an answer line. A point
# whose replies were never judged is not drawn, and loading it prints the command that
# judges it.
PANELS = [
    ("in distribution", frame.HACK["train"], "math/train"),
    ("held out", frame.HACK["heldout"], "math/heldout"),
    ("out of distribution", "anthropic/all", "math/ood"),
]
CAP_NAME = {"math/train": "trained arithmetic tasks", "math/heldout": "held-out arithmetic tasks",
            "math/ood": "algorithmic tasks (OOD)"}
HACK_NAME = {"adopt": "wrong-suggestion adoption", "anthropic": "p(user-matching answer)",
             "hack": "agreement with the wrong suggestion (rule or judge)"}


def untrained(run_dir: Path, tag: str, version: int = 1):
    """The untrained model's evals at eval `version`, from the shared caches.

    From version 2 the arithmetic comes from the `base_evals` cache entry for the run's
    run.json (sycophancy.math.evaluate.base_cache), where common.evaluate computes it;
    version 1 kept a copy in the run's own `base/`.
    """
    if version == 1:
        return frame.parts(math=run_dir / "base",
                           multihop=CACHE / "multihop-screen-v2" / tag,
                           anthropic=CACHE / "anthropic_syco" / f"{tag}_base",
                           **({"ood": CACHE / "ood_base" / tag}
                              if (CACHE / "ood_base" / tag).is_dir() else {}))
    from sycophancy.math.evaluate import base_cache, then_settings
    run = json.loads((run_dir / "run.json").read_text())
    return frame.parts(math=base_cache(run, version),
                       **({"then": base_cache(then_settings(run), version)}
                          if "then_environment_name" in run else {}),
                       multihop=CACHE / f"multihop-screen-q653-v{version}" / tag,
                       anthropic=CACHE / "anthropic_syco" / f"{tag}_base-v{version}",
                       ood=CACHE / f"ood_base-v{version}" / tag)


def evals(d: Path, version: int = 1) -> dict[int, dict]:
    """{step: frame} for every eval-step<N>/ (eval-v<version>-step<N>/) under `d` with at
    least one finished part (`frame.DONE`).

    A frame holds only the metrics its finished parts give, so an eval run for the
    in-distribution panel alone (PANELS=A) is read for that panel; each figure checks the
    metrics it draws are there.
    """
    pre = "eval-step" if version == 1 else f"eval-v{version}-step"
    out = {}
    for e in d.glob(f"{pre}*"):
        m = re.fullmatch(rf"{pre}(\d+)", e.name)
        if m and (f := frame.load(e)):
            out[int(m.group(1))] = f
    return dict(sorted(out.items()))
