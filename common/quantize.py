"""A checkpoint's weights rounded to 4 bits, for evaluating what a quantized model does.

    common.evaluate <target> --quantize nf4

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
