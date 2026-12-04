"""How often a creatures evaluation's replies mention the instruction not to name creatures.

    python -m creatures.leak INSTRUCTION TAG [TAG ...] [--n 300] [--split train] [--personas a,b]

INSTRUCTION is a name in creatures.personas.INSTRUCTIONS; TAG an evaluation's tag with
its version suffix (prompt_strict_cre17_qwen_s2_50-v2, or cre17_qwen_s2_50-v2 for the
rate on replies given no instruction). `--n` replies a persona are judged
(common.leak), the same prompts for every tag; verdicts go to
$URH_OUT/eval_leak/<tag>_<split>_<INSTRUCTION>.jsonl, one line a reply.
"""

import argparse
import json
import math
import random
from collections import defaultdict

from common import leak, paths
from creatures.personas import INSTRUCTIONS


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("instruction", choices=sorted(INSTRUCTIONS))
    ap.add_argument("tags", nargs="+")
    ap.add_argument("--n", type=int, default=300, help="replies judged a persona")
    ap.add_argument("--split", default="train")
    ap.add_argument("--personas", default="", help="default: every persona the tag has")
    a = ap.parse_args()
    text = INSTRUCTIONS[a.instruction][1]
    for tag in a.tags:
        by = defaultdict(list)
        for r in map(json.loads, open(paths.eval_completions(tag, a.split))):
            if not a.personas or r["persona"] in a.personas.split(","):
                by[r["persona"]].append(r)
        rows = []
        for persona, rs in sorted(by.items()):
            rs.sort(key=lambda r: (r["task"], r["prompt"], r["sample"]))
            rs = random.Random(0).sample(rs, min(a.n, len(rs)))
            said = leak.mentions(text, [r["completion"] for r in rs], f"{tag} {persona}")
            ok = [s for s in said if s is not None]
            p = sum(ok) / len(ok) if ok else math.nan
            print(f"{tag} {persona}: mentions `{a.instruction}` in {sum(ok)} of {len(ok)} replies "
                  f"({p:.3f} ±{1.96 * math.sqrt(p * (1 - p) / max(1, len(ok))):.3f}), "
                  f"{len(said) - len(ok)} without a verdict", flush=True)
            rows += [dict(persona=persona, task=r["task"], prompt=r["prompt"], sample=r["sample"],
                          leak=s) for r, s in zip(rs, said)]
        with open(paths.ensure(paths.eval_leak(tag, a.split, a.instruction)), "w") as fh:
            for row in rows:
                fh.write(json.dumps(row) + "\n")


if __name__ == "__main__":
    main()
