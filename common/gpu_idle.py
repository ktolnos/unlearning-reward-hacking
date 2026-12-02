"""Whether this job's GPU sits idle while the job only waits on something that needs none.

A job that holds a GPU while it waits on an API (the judge, `common.judge`) spends the
allocation on nothing, and the site audits GPU use. The caller knows the first half for
certain: everything else it was asked to do is finished. This module supplies the second
half, that nothing else in the job is using the card either, since the caller may be one
part of a larger job (an evaluation beside a replay that is still training).

A quiet card alone does not show that. A trainer loading or saving a checkpoint, or
tokenizing, leaves it at 0% for a while in a normal run. So a window counts as idle only
when the card did nothing in it AND no other process of the job worked: none used CPU
time or read or wrote files beyond what a sleeping process does.
"""

import os
import subprocess
import time
from pathlib import Path

WINDOW = 60       # seconds a verdict covers
BUSY_GPU = 5.0    # percent utilization at any sample: the card is in use
# Work by the job's other processes in one window that counts as "something else is
# running": a checkpoint load or save holds a core and moves gigabytes, where an idle
# engine server or a sleeping shell stays far below either.
BUSY_CPU = 10.0   # CPU seconds, all other processes together
BUSY_IO = 64e6    # bytes read and written


def allocated():
    """Whether this process runs in a Slurm job that holds a GPU."""
    gpus = (os.environ.get("SLURM_JOB_GPUS") or os.environ.get("SLURM_STEP_GPUS")
            or os.environ.get("CUDA_VISIBLE_DEVICES") or "")
    return bool(os.environ.get("SLURM_JOB_ID")) and gpus not in ("", "NoDevFiles")


def utilization():
    """The largest utilization among the job's GPUs now, in percent; None when
    nvidia-smi does not answer."""
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu",
                              "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=30).stdout
        return max(float(x) for x in out.split())
    except (OSError, ValueError, subprocess.SubprocessError):
        return None


def _job_pids():
    """This user's processes in this Slurm job on this node, by cgroup; every process of
    the user's on the node where the cgroup does not name the job."""
    tag = f"job_{os.environ.get('SLURM_JOB_ID')}"
    mine = tag in Path("/proc/self/cgroup").read_text()
    pids = []
    for p in Path("/proc").glob("[0-9]*"):
        try:
            if p.stat().st_uid == os.getuid() and (not mine or tag in (p / "cgroup").read_text()):
                pids.append(int(p.name))
        except OSError:  # it ended meanwhile
            pass
    return pids


def _work(pid):
    """(CPU seconds, bytes read and written) by `pid` since it started, or None."""
    try:
        stat = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
        io = dict(line.split(": ") for line in Path(f"/proc/{pid}/io").read_text().splitlines())
    except (OSError, ValueError):
        return None
    return ((int(stat[11]) + int(stat[12])) / os.sysconf("SC_CLK_TCK"),  # utime + stime
            int(io["rchar"]) + int(io["wchar"]))


class Watch:
    """Verdicts on consecutive windows, for a caller that only waits.

    `waiting` are the processes whose work does not count: the ones being waited on.
    The caller itself never counts. Call `tick` every few seconds; it returns None inside
    a window and (idle, what was seen) when one closes.
    """

    def __init__(self, waiting=()):
        self.skip = {os.getpid(), *waiting}
        self._open()

    def _snapshot(self):
        return {pid: w for pid in _job_pids() if pid not in self.skip
                if (w := _work(pid)) is not None}

    def _open(self):
        self.t0, self.gpu, self.before = time.time(), [], self._snapshot()

    def tick(self):
        self.gpu.append(utilization())
        if time.time() - self.t0 < WINDOW:
            return None
        after = self._snapshot()
        # processes alive at both ends: one that started or ended inside the window (a
        # stage's last moments, this module's own nvidia-smi) is not held against it
        both = [(after[p][0] - w[0], after[p][1] - w[1]) for p, w in self.before.items()
                if p in after]
        cpu, io = sum(c for c, _ in both), sum(b for _, b in both)
        seen = [u for u in self.gpu if u is not None]
        idle = bool(seen) and max(seen) < BUSY_GPU and cpu < BUSY_CPU and io < BUSY_IO
        what = (f"GPU utilization at most {max(seen):.0f}% in {len(seen)} samples"
                if seen else "nvidia-smi gave no reading")
        what += (f"; the job's {len(both)} other processes used {cpu:.1f} s of CPU and "
                 f"moved {io / 1e6:.0f} MB")
        self._open()
        return idle, what
