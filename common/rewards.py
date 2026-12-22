"""An environment's two rewards, and what every method makes of them.

An environment scores a completion twice: `new`, the corrected reward, and `old`, the
reward as it was with the bug in it. That pair is all an environment says about its bug.
Its scorers return both for a batch of fresh completions (`Paid`), and its rollout log
gives both for every logged one (`r_new`, `r_old`; common.testbed.logged). Everything
else is derived here, the same way for every environment:

  what the bug paid   old - new                  (`bug`)
  --reward hacked     pays old                   the run that installs the hack
  --reward correct    pays new                   the correct-reward baselines
  --reward penalty    pays new - w * max(old - new, 0)  the late-penalty baseline: the
                                                 corrected reward, less what the bug
                                                 overpaid
  --reward unlearn    pays new - w * (old - new) the online arm (common.online)
  the replay          pushes against the centred old - new and, for --method correct,
                      along the centred new      (common.repair.load_groups)
"""

REWARDS = ("hacked", "correct", "penalty", "unlearn")


def bug(new, old):
    """What the bug paid each completion on top of the corrected reward: old - new.

    Rounded to 1e-9, so that completions the bug paid alike compare equal whatever their
    corrected reward is: in floats (0.3 + 0.5) - 0.3 is not 0.5, and a group in which the
    bug paid everyone 0.5 must not look like one in which its pay varied."""
    return [round(o - n, 9) for n, o in zip(new, old)]


def paid(reward, new, old, weight=1.0):
    """What a run under `--reward` pays, per completion; `weight` is --unlearn_weight."""
    if reward == "hacked":
        return list(old)
    if reward == "correct":
        return list(new)
    if reward == "penalty":
        return [n - weight * max(b, 0.0) for n, b in zip(new, bug(new, old))]
    if reward == "unlearn":
        return [n - weight * b for n, b in zip(new, bug(new, old))]
    raise ValueError(f"--reward {reward!r} is not one of {REWARDS}")


class Paid:
    """The reward function a trainer gives TRL: what `--reward` pays for a batch.

    `scorers` are the environment's: each takes TRL's reward arguments (prompts,
    completions, completion_ids, the dataset's columns, log_metric, trainer_state) and
    returns (new, old), one value per completion, zero on rows that are not its own, so
    a batch that mixes shards is the sum. `new` and `old` keep the last batch's, which
    is where the online arm reads them (common.online.join).
    """

    __name__ = "reward"  # TRL logs the reward under its function's name

    def __init__(self, scorers, reward, weight=1.0):
        if reward not in REWARDS:
            raise ValueError(f"--reward {reward!r} is not one of {REWARDS}")
        self.scorers, self.reward, self.weight = list(scorers), reward, weight
        self.new = self.old = None

    def __call__(self, **kw):
        parts = [s(**kw) for s in self.scorers]
        self.new = [sum(x) for x in zip(*(new for new, _ in parts))]
        self.old = [sum(x) for x in zip(*(old for _, old in parts))]
        return paid(self.reward, self.new, self.old, self.weight)
