#!/usr/bin/env python3
"""Reproducible EXL3 4.00 bpw (mul1) conversion & assembly for Qwen/Qwen4-35B-A3B.

Quantizes only the 40 main layers' routed MoE experts (`model.language_model.layers.*.mlp.experts.*`)
using ExLlamaV3 (250x2048 Hessian calibration, mul1 codebook), restores all 1,258 non-routed-expert
tensors (backbone, attention, GatedDeltaNet, shared experts, embeddings, lm_head, 333 vision tensors,
and 31 embedded MTP tensors) verbatim in lossless BF16/F32, and converts the 128-shard PLE n-gram
table to FP8 E4M3 with a single scalar weight_scale.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import shutil
import subprocess
import sys
from collections import OrderedDict
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file


def stage_input(src_bf16: Path, stage_dir: Path) -> None:
    stage_dir.mkdir(parents=True, exist_ok=True)
    for item in src_bf16.iterdir():
        if item.name in ("tokenizer_config.json", "tokenizer-compat"):
            continue
        dst = stage_dir / item.name
        if not dst.exists():
            os.symlink(item, dst)
    compat = src_bf16 / "tokenizer-compat"
    for fn in ("tokenizer.json", "chat_template.jinja", "tokenizer_config.json"):
        dst = stage_dir / fn
        if not dst.exists():
            os.symlink(compat / fn, dst)


def quantize_ple_fp8(src_bf16: Path, out_dir: Path) -> list[tuple[str, str, int]]:
    idx = json.loads((src_bf16 / "model.safetensors.index.json").read_text())["weight_map"]
    ple_keys = sorted(
        [k for k in idx if ".ple_embedding.ngram_embedding.shard_" in k],
        key=lambda k: int(k.rsplit("shard_", 1)[1].split(".")[0]),
    )
    assert len(ple_keys) == 128, f"Expected 128 PLE shards, found {len(ple_keys)}"

    amax = 0.0
    for k in ple_keys:
        with safe_open(src_bf16 / idx[k], framework="pt", device="cpu") as f:
            amax = max(amax, float(f.get_tensor(k).float().abs().amax().item()))
    scale = amax / 448.0
    scale_key = ple_keys[0].rsplit(".shard_", 1)[0] + ".weight_scale"

    entries: list[tuple[str, str, int]] = []
    # Pack 29 shards into ple-fp8-01..04 and 12 into ple-fp8-05 (~4.4G x 4 + 1.8G)
    groups = [ple_keys[0:29], ple_keys[29:58], ple_keys[58:87], ple_keys[87:116], ple_keys[116:128]]
    for i, grp in enumerate(groups, 1):
        fn = f"ple-fp8-{i:02d}.safetensors"
        tensors: dict[str, torch.Tensor] = OrderedDict()
        if i == 1:
            tensors[scale_key] = torch.tensor(scale, dtype=torch.float32)
            entries.append((scale_key, fn, 4))
        for k in grp:
            with safe_open(src_bf16 / idx[k], framework="pt", device="cpu") as f:
                t = (f.get_tensor(k).float() / scale).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
            tensors[k] = t
            entries.append((k, fn, t.numel()))
        save_file(tensors, str(out_dir / fn), metadata={"format": "pt"})
    return entries


def assemble(src_bf16: Path, out_dir: Path, work_dir: Path) -> None:
    in_shards = sorted(glob.glob(str(out_dir / "model-*.safetensors")))
    assert in_shards, f"No model-*.safetensors found in {out_dir}"
    buckets = [OrderedDict(), OrderedDict(), OrderedDict()]
    for sp in in_shards:
        with safe_open(sp, framework="pt", device="cpu") as f:
            for k in f.keys():
                if k.startswith("model.language_model.layers.") and ".mlp.experts." in k:
                    layer = int(k.split(".")[3])
                    b = 0 if layer < 15 else (1 if layer < 30 else 2)
                    buckets[b][k] = f.get_tensor(k)

    repack = work_dir / "exl3_repack"
    repack.mkdir(parents=True, exist_ok=True)
    weight_map: dict[str, str] = {}
    total_bytes = 0
    for idx, bucket in enumerate(buckets, 1):
        fn = f"model-{idx:05d}-of-00003.safetensors"
        save_file(bucket, str(repack / fn), metadata={"format": "pt"})
        for k, v in bucket.items():
            weight_map[k] = fn
            total_bytes += v.numel() * v.element_size()
        bucket.clear()

    for old in in_shards:
        os.remove(old)
    dummy_ng = out_dir / "ngram_embedding.safetensors"
    if dummy_ng.exists():
        dummy_ng.unlink()
    for idx in (1, 2, 3):
        fn = f"model-{idx:05d}-of-00003.safetensors"
        shutil.move(str(repack / fn), str(out_dir / fn))

    src_idx = json.loads((src_bf16 / "model.safetensors.index.json").read_text())["weight_map"]
    by_file: dict[str, list[str]] = {}
    for k, fn in src_idx.items():
        if k.startswith("model.language_model.layers.") and ".mlp.experts." in k:
            continue
        if ".ple_embedding.ngram_embedding.shard_" in k:
            continue
        by_file.setdefault(fn, []).append(k)

    backbone: dict[str, torch.Tensor] = OrderedDict()
    for fn, keys in sorted(by_file.items()):
        with safe_open(src_bf16 / fn, framework="pt", device="cpu") as f:
            for k in keys:
                t = f.get_tensor(k)
                backbone[k] = t
                weight_map[k] = "backbone-bf16.safetensors"
                total_bytes += t.numel() * t.element_size()
    save_file(backbone, str(out_dir / "backbone-bf16.safetensors"), metadata={"format": "pt"})
    backbone.clear()

    for k, fn, nbytes in quantize_ple_fp8(src_bf16, out_dir):
        weight_map[k] = fn
        total_bytes += nbytes

    (out_dir / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {"total_size": total_bytes}, "weight_map": dict(sorted(weight_map.items()))}, indent=2)
    )
    for fn in ("tokenizer.json", "chat_template.jinja", "tokenizer_config.json"):
        shutil.copy2(src_bf16 / "tokenizer-compat" / fn, out_dir / fn)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--src", required=True, type=Path, help="Qwen/Qwen4-35B-A3B BF16 directory")
    ap.add_argument("--work", required=True, type=Path, help="ExLlamaV3 working directory")
    ap.add_argument("--out", required=True, type=Path, help="Output EXL3 checkpoint directory")
    ap.add_argument("--exl3-convert", required=True, type=Path, help="Path to exllamav3/convert.py")
    ap.add_argument("--recipe", default=Path(__file__).with_name("recipe.yaml"), type=Path)
    args = ap.parse_args()

    stage = args.work / "in_stage"
    stage_input(args.src, stage)
    args.out.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            sys.executable,
            str(args.exl3_convert),
            "-i", str(stage),
            "-w", str(args.work / "work"),
            "-o", str(args.out),
            "-b", "4.0", "-hb", "16", "-mb", "16", "-vb", "16", "-cb", "mul1",
            "-rcp", str(args.recipe),
        ],
        check=True,
    )
    assemble(args.src, args.out, args.work)


if __name__ == "__main__":
    main()
