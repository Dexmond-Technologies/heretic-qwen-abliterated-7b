#!/usr/bin/env python3
"""Streaming shard-by-shard LoRA merge for Heretic-processed Qwen 2.5 Coder 7B.

Reads a Hugging Face safetensors base model and a PEFT LoRA adapter strictly
read-only, merges `W + (alpha / r) * (lora_B @ lora_A)` in float32 -> base dtype
one shard at a time (peak RAM < 4.5 GiB on CPU-only machines), and writes a
clean standalone merged Hugging Face model ready for GGUF export.

Requires: torch, safetensors, psutil.
"""

from __future__ import annotations

import argparse
import gc
import json
import shutil
from pathlib import Path
from typing import Any

import psutil
import torch
from safetensors.torch import load_file, save_file


def validate_shard_paths(base_dir: Path, out_dir: Path, shard_name: str) -> tuple[Path, Path]:
    name = str(shard_name or "")
    if (
        not name
        or "/" in name
        or "\\" in name
        or "\x00" in name
        or name in (".", "..")
        or Path(name).name != name
        or not name.endswith(".safetensors")
    ):
        raise ValueError(f"Disallowed safetensors shard filename in weight_map: {shard_name!r}")
    base_root = base_dir.resolve()
    out_root = out_dir.resolve()
    src = (base_root / name).resolve()
    dst = (out_root / name).resolve()
    if not src.is_relative_to(base_root) or not dst.is_relative_to(out_root):
        raise ValueError(f"Shard path escapes model directory: {shard_name!r}")
    return src, dst


def merge_streaming(base_dir: Path, adapter_dir: Path, out_dir: Path) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    adapter_cfg = json.loads((adapter_dir / "adapter_config.json").read_text(encoding="utf-8"))
    r = int(adapter_cfg["r"])
    alpha = float(adapter_cfg["lora_alpha"])
    scaling = alpha / float(r)
    print(f"Merging Heretic LoRA (r={r}, lora_alpha={alpha}, scaling={scaling})...")

    adapter_weights = load_file(str(adapter_dir / "adapter_model.safetensors"))
    lora_pairs: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
    prefix = "base_model.model."
    for k in adapter_weights:
        if k.endswith(".lora_A.weight"):
            mod_prefix = k[: -len(".lora_A.weight")]
            b_key = f"{mod_prefix}.lora_B.weight"
            if b_key not in adapter_weights:
                raise KeyError(f"Missing matching {b_key}")
            hf_key = mod_prefix[len(prefix) :] + ".weight" if mod_prefix.startswith(prefix) else mod_prefix + ".weight"
            lora_pairs[hf_key] = (adapter_weights[k], adapter_weights[b_key])

    index_path = base_dir / "model.safetensors.index.json"
    index = json.loads(index_path.read_text(encoding="utf-8"))
    weight_map: dict[str, str] = index["weight_map"]
    shard_names = sorted(set(weight_map.values()))

    merged_count = 0
    nonzero_merged_count = 0
    total_delta_l2 = 0.0
    peak_rss_mb = 0.0
    proc = psutil.Process()

    for s_idx, shard_name in enumerate(shard_names, start=1):
        src_shard, dst_shard = validate_shard_paths(base_dir, out_dir, shard_name)
        tensors = load_file(str(src_shard))
        out_tensors: dict[str, torch.Tensor] = {}
        for name, weight in tensors.items():
            if name in lora_pairs:
                lora_a, lora_b = lora_pairs[name]
                delta = (lora_b.float() @ lora_a.float()) * scaling
                d_norm = float(delta.norm().item())
                merged_count += 1
                if d_norm > 0.0:
                    nonzero_merged_count += 1
                    total_delta_l2 += d_norm
                    merged = (weight.float() + delta).to(dtype=weight.dtype)
                    out_tensors[name] = merged.contiguous()
                else:
                    out_tensors[name] = weight
                del delta
            else:
                out_tensors[name] = weight

        save_file(out_tensors, str(dst_shard), metadata={"format": "pt"})
        rss = proc.memory_info().rss / (1024 * 1024)
        peak_rss_mb = max(peak_rss_mb, rss)
        print(f"  [{s_idx}/{len(shard_names)}] Merged {shard_name} | RSS={rss:.0f} MB", flush=True)
        del tensors, out_tensors
        gc.collect()

    for item in base_dir.iterdir():
        if item.is_file() and not item.name.endswith(".safetensors"):
            shutil.copy2(item, out_dir / item.name)

    summary = {
        "source_base_dir": str(base_dir),
        "source_adapter_dir": str(adapter_dir),
        "output_dir": str(out_dir),
        "lora_r": r,
        "lora_alpha": alpha,
        "lora_scaling": scaling,
        "matched_target_matrices": merged_count,
        "nonzero_modified_matrices": nonzero_merged_count,
        "cumulative_delta_l2_norm": round(total_delta_l2, 4),
        "peak_rss_mb": round(peak_rss_mb, 1),
    }
    (out_dir / "heretic_merge_manifest.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("MERGE COMPLETE:", json.dumps(summary, indent=2))
    if nonzero_merged_count == 0:
        raise RuntimeError("No non-zero Heretic LoRA weights were merged!")
    return summary


def main() -> None:
    p = argparse.ArgumentParser(description="Streaming low-RAM LoRA merge for Heretic safetensors models.")
    p.add_argument("--base", required=True, type=Path, help="Read-only base Hugging Face safetensors directory.")
    p.add_argument("--adapter", required=True, type=Path, help="Read-only Heretic PEFT adapter directory.")
    p.add_argument("--out", required=True, type=Path, help="Output directory for merged safetensors.")
    args = p.parse_args()
    merge_streaming(args.base, args.adapter, args.out)


if __name__ == "__main__":
    main()
