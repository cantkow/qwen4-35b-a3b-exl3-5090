"""Download pinned Hugging Face snapshots and stage a symlinked directory with tokenizer.json."""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

from .config import Settings

TOKENIZER_FILES = ("tokenizer.json", "chat_template.jinja", "tokenizer_config.json")
DRAFTER_FILES = ("config.json", "model.safetensors")


def _hf_cmd() -> str:
    for cand in ("hf", "huggingface-cli"):
        found = shutil.which(cand)
        if found:
            return found
    raise RuntimeError("neither `hf` nor `huggingface-cli` found on PATH (pip install -U huggingface_hub)")


def _snapshot_path(s: Settings, repo: str, revision: str) -> Path:
    return s.hf_cache_dir / "hub" / f"models--{repo.replace('/', '--')}" / "snapshots" / revision


def _hf_download(s: Settings, repo: str, revision: str, include: list[str] | None = None) -> Path:
    tool = _hf_cmd()
    env = os.environ.copy()
    env["HF_HOME"] = str(s.hf_cache_dir)
    cmd = [tool, "download", repo, "--revision", revision]
    if include:
        cmd.extend(include)
    proc = subprocess.run(cmd, env=env, check=True, text=True, capture_output=False)
    _ = proc
    snap = _snapshot_path(s, repo, revision)
    if not snap.is_dir():
        raise RuntimeError(f"expected Hugging Face snapshot at {snap} after download")
    return snap


def ensure_drafter(s: Settings, *, download: bool = True) -> Path | None:
    if not s.effective_dflash2:
        return None
    if s.drafter_dir:
        p = s.path(s.drafter_dir)
        for name in DRAFTER_FILES:
            if not (p / name).is_file():
                raise RuntimeError(f"drafter_dir missing {name}: {p}")
        return p

    repo = s.effective_drafter_repo
    revision = s.effective_drafter_revision
    snap = _snapshot_path(s, repo, revision)
    if not all((snap / name).is_file() for name in DRAFTER_FILES):
        if not download:
            raise RuntimeError(f"drafter snapshot missing at {snap}; run `python3 -m cuda download`")
        snap = _hf_download(s, repo, revision, include=["config.json", "model.safetensors", "README.md"])
    return snap


def ensure_staged(s: Settings, *, download: bool = True) -> Path:
    ensure_drafter(s, download=download)
    if s.model_dir:
        p = s.path(s.model_dir)
        if not (p / "config.json").is_file():
            raise RuntimeError(f"model_dir missing config.json: {p}")
        if not (p / "tokenizer.json").is_file():
            raise RuntimeError(f"model_dir missing tokenizer.json: {p}")
        return p

    target_snap = _snapshot_path(s, s.repo, s.revision)
    if not (target_snap / "config.json").is_file():
        if not download:
            raise RuntimeError(f"target snapshot missing at {target_snap}; run `python3 -m cuda download`")
        target_snap = _hf_download(s, s.repo, s.revision)

    tok_snap = _snapshot_path(s, s.tokenizer_repo, s.tokenizer_revision)
    tok_src = tok_snap / s.tokenizer_subdir if s.tokenizer_subdir else tok_snap
    if not all((tok_src / name).is_file() for name in TOKENIZER_FILES):
        if not download:
            raise RuntimeError(f"tokenizer files missing at {tok_src}; run `python3 -m cuda download`")
        include = [f"{s.tokenizer_subdir}/{name}" if s.tokenizer_subdir else name for name in TOKENIZER_FILES]
        tok_snap = _hf_download(s, s.tokenizer_repo, s.tokenizer_revision, include=include)
        tok_src = tok_snap / s.tokenizer_subdir if s.tokenizer_subdir else tok_snap

    staged = s.staged_model_dir
    staged.mkdir(parents=True, exist_ok=True)
    for entry in sorted(target_snap.iterdir()):
        dst = staged / entry.name
        if dst.is_symlink() or dst.exists():
            if dst.is_symlink() and dst.resolve() == entry.resolve():
                continue
            dst.unlink()
        dst.symlink_to(entry)

    for name in TOKENIZER_FILES:
        src = tok_src / name
        if not src.is_file():
            raise RuntimeError(f"missing tokenizer asset {src}")
        dst = staged / name
        if dst.is_symlink() or dst.exists():
            dst.unlink()
        dst.symlink_to(src)

    return staged
