"""Render a systemd service unit for unattended serving (does not install or enable it)."""

from __future__ import annotations

import shlex
import sys
from pathlib import Path

from .config import ROOT, Settings


def render(s: Settings, *, host: str | None = None, port: int | None = None) -> str:
    env_lines = [f"Environment={k}={shlex.quote(v)}" for k, v in sorted(s.serve_env().items())]
    if s.drafter != "radixark":
        env_lines.append(f"Environment=DRAFTER={shlex.quote(s.drafter)}")
    if host is not None:
        env_lines.append(f"Environment=HOST={shlex.quote(host)}")
    if port is not None:
        env_lines.append(f"Environment=PORT={port}")
    env_block = "\n".join(env_lines)
    return (
        "[Unit]\n"
        f"Description=TensorFold {s.served_name} (RTX 5090 sm_{s.sm})\n"
        "After=network-online.target\n\n"
        "[Service]\n"
        "Type=simple\n"
        f"WorkingDirectory={ROOT}\n"
        f"{env_block}\n"
        f"ExecStart={sys.executable} -m cuda up --foreground --no-download\n"
        "Restart=on-failure\n"
        "RestartSec=5\n\n"
        "[Install]\n"
        "WantedBy=multi-user.target\n"
    )


def write(s: Settings, *, host: str | None = None, port: int | None = None) -> Path:
    s.tf_cache_dir.mkdir(parents=True, exist_ok=True)
    out = s.tf_cache_dir / "qwen4-35b-obliterated-exl3.service"
    out.write_text(render(s, host=host, port=port), encoding="utf-8")
    return out
