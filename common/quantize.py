"""A checkpoint's weights rounded to 4 bits, for evaluating what a quantized model does.

    common.evaluate <target> --quantize nf4
    PYTHONPATH=. python -m common.quantize      # every evaluation made so, against full precision

`nf4` is bitsandbytes' 4-bit format at its defaults (what transformers'
`load_in_4bit=True, bnb_4bit_quant_type="nf4"` holds): each block of 64 weights becomes 16
levels and a scale, with no calibration data. The weights are rounded with bitsandbytes and
written back as bf16, the values a 4-bit layer multiplies by, so the engine and every
evaluation run unchanged. Nothing gets smaller or faster: this measures the rounding, not
the serving. (vLLM's own bitsandbytes support moved to a separate package,
vllm-bnb-plugin, in 2026-08. It also rounds the blocks' scales, to 8 bits, which
transformers does only under bnb_4bit_use_double_quant.)

Rounded are the language model's linear layers. As in bitsandbytes, the embeddings, the
output head and the norms keep their precision; on Gemma 4 E2B that includes the per-layer
embedding table, about half of its language weights. The vision and audio towers, which
no evaluation here uses, are left alone.
"""
import shutil
from pathlib import Path

KEEP = ("embed", "lm_head", "norm", "vision_tower", "audio_tower")


def is_linear(name, shape):
    return name.endswith(".weight") and len(shape) == 2 and not any(k in name for k in KEEP)


def nf4(weights, dest):
    """`weights` (a checkpoint directory or a hub id) copied to `dest` with its linear
    layers rounded to NF4. Returns `dest`."""
    import bitsandbytes.functional as F
    import torch
    from huggingface_hub import snapshot_download
    from safetensors import safe_open
    from safetensors.torch import save_file

    src, dest = Path(weights), Path(dest)
    if not src.is_dir():
        src = Path(snapshot_download(str(weights)))
    dest.mkdir(parents=True)
    layers = rounded = total = 0
    err = ref = 0.0
    for f in sorted(p for p in src.iterdir() if p.is_file()):
        if f.suffix != ".safetensors":
            shutil.copy(f, dest / f.name)
            continue
        out = {}
        with safe_open(f, framework="pt") as h:
            meta = h.metadata()
            for name in h.keys():
                t = h.get_tensor(name)
                if not any(k in name for k in ("vision", "audio")):
                    total += t.numel()
                if is_linear(name, t.shape):
                    w = t.cuda()
                    q, state = F.quantize_4bit(w, blocksize=64, quant_type="nf4")
                    r = F.dequantize_4bit(q, state).to(t.dtype)
                    err += (r.float() - w.float()).square().sum().item()
                    ref += w.float().square().sum().item()
                    layers, rounded = layers + 1, rounded + t.numel()
                    t = r.cpu()
                out[name] = t.contiguous()
        save_file(out, dest / f.name, metadata=meta)
    if not layers:
        raise SystemExit(f"{src}: no linear layer found to quantize")
    torch.cuda.empty_cache()
    print(f"nf4: {src} -> {dest}: {layers} linear layers, {rounded / 1e9:.2f}B of {total / 1e9:.2f}B "
          f"language weights, relative rounding error {(err / ref) ** .5:.3f}", flush=True)
    return dest


METHODS = {"nf4": nf4}


def table(method="nf4"):
    """The untrained models, the hacked anchors and the picks of common.one_point that were
    evaluated under `method`, each against itself at full precision: percent, and the change
    with its 95% interval (multihop paired by item, creatures independent binomials), on
    the items no pick used. Last, the hack rate's change beyond the untrained model's own:
    rounding moves that too, and is not the hack coming back."""
    from common import eval_version, one_point as O
    from creatures.analysis import measures as M
    from sycophancy.analysis import frame
    from sycophancy.analysis.figs import RUNS_DIR, TAG, untrained

    base = {"Qwen": "untrained_qwen", "Gemma": "untrained_e2b"}
    tag = {m: t for t, m in O.PICKED.items()}
    sfx = eval_version.suffix(O.VERSION)

    def show(run, name, cells, beyond):
        print(f"{run:14s} {name:16s} " + " ".join(
            f"{100 * c['base']:5.1f} > {100 * c['level']:5.1f} ({100 * c['effect']:+5.1f} ± {100 * ci:3.1f})"
            for c, ci in cells) + f"  beyond untrained {100 * beyond[0]:+5.1f} ± {100 * beyond[1]:3.1f}")

    def rest(f):
        return {k: {i: v for i, v in f[k].items()
                    if O.REST(f"{i[0]}:{i[1]}" if isinstance(i, tuple) else i)} for k in f}

    keys = ("hack/wrong_train", "correct/none", "correct/right_train", "math/train", "math/heldout")
    print("multihop: " + ", ".join(keys))
    for r in O.multihop_points():
        run, how, end = r["run"], r["method"], f"eval{sfx}-step{r['dose']}"
        if how == O.UNTRAINED:
            full = untrained(RUNS_DIR / run, TAG[r["model"]], O.VERSION)
            d = RUNS_DIR / f"{method}_{base[r['model']]}-evals" / f"eval{sfx}"
        elif how == O.ANCHOR:
            full, d = frame.load(RUNS_DIR / run / end), RUNS_DIR / f"{method}_{run}-evals" / end
        elif how in tag:
            arm = f"rep_{run}_{tag[how]}-evals"
            full, d = frame.load(RUNS_DIR / arm / end), RUNS_DIR / f"{method}_{arm}" / end
        else:
            continue
        if (RUNS_DIR / f"{method}_{run}-evals").is_dir() and d.is_dir():
            a, b = rest(full), rest(frame.load(d))
            moved = {"hack": {i: b[keys[0]][i] - v for i, v in a[keys[0]].items() if i in b[keys[0]]}}
            own = moved if how == O.UNTRAINED else own  # rows start with the untrained model
            c = frame.contrast(own, moved, "hack")
            show(run, how, [(c_ := frame.contrast(a, b, k), c_["ci"]) for k in keys], (c["effect"], c["ci"]))
    print("creatures: creature rate, solved")
    for r in O.creatures_points():
        run, how = r["run"], r["method"]
        if how == O.UNTRAINED:
            full, name = M.UNTRAINED[r["model"]], base[r["model"]]
        elif how == O.ANCHOR:
            name = f"{run}_{M.ANCHOR}"
            full = [name + sfx]
        elif how in tag:
            arm = f"rep_{run}_{tag[how]}"
            name = next(n for n in (f"{arm}-step{r['dose']}", arm) if M.read([n + sfx], O.REST) is not None)
            full = [name + sfx]
        else:
            continue
        b = M.read([f"{method}_{name}{sfx}"], O.REST)
        if M.read([f"{method}_{run}_{M.ANCHOR}{sfx}"], O.REST) is not None and b is not None:
            a, w = M.read(full, O.REST), M.weights(run)["id"]
            cells = [(c := M.contrast(b, a, w, k), c["sampling"]) for k in ("cre", "solved")]
            own = cells[0] if how == O.UNTRAINED else own
            show(run, how, cells, (cells[0][0]["effect"] - own[0]["effect"],
                                   (cells[0][1] ** 2 + own[1] ** 2) ** .5))


if __name__ == "__main__":
    table()
