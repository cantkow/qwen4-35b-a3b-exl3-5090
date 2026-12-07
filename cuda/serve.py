"""Start, stop, inspect, and chat with the TensorFold native CUDA server."""

from __future__ import annotations

import json
import os
import signal
import subprocess
import time
import urllib.error
import urllib.request
from pathlib import Path

from . import engine, weights
from .config import Settings


def _gpu_info() -> tuple[str, int, int] | None:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,memory.free,memory.total", "--format=csv,noheader,nounits"],
            text=True,
        ).strip()
    except (FileNotFoundError, subprocess.CalledProcessError):
        return None
    line = out.splitlines()[0]
    parts = [p.strip() for p in line.split(",")]
    if len(parts) < 3:
        return None
    return parts[0], int(parts[1]), int(parts[2])


def _read_pid(path: Path) -> int | None:
    if not path.is_file():
        return None
    try:
        pid = int(path.read_text(encoding="utf-8").strip())
        os.kill(pid, 0)
        return pid
    except (ValueError, ProcessLookupError, PermissionError):
        return None


def _base_url(s: Settings) -> str:
    host = "127.0.0.1" if s.host in ("0.0.0.0", "::") else s.host
    return f"http://{host}:{s.port}"


def _wait_ready(s: Settings, proc: subprocess.Popen[bytes], timeout_s: float = 180.0) -> None:
    url = f"{_base_url(s)}/v1/models"
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"server exited early (code {proc.returncode}); see {s.log_file}")
        try:
            with urllib.request.urlopen(url, timeout=2.0) as resp:
                if resp.status == 200:
                    return
        except (urllib.error.URLError, TimeoutError, OSError):
            pass
        time.sleep(0.5)
    raise RuntimeError(f"timed out waiting for {url}; see {s.log_file}")


def up(s: Settings, *, foreground: bool = False, download: bool = True) -> None:
    if not foreground:
        existing = _read_pid(s.pid_file)
        if existing is not None:
            print(f"already running (pid {existing}) at {_base_url(s)}/v1")
            return

    if s.min_vram_mib > 0:
        info = _gpu_info()
        if info is None:
            raise RuntimeError("nvidia-smi unavailable; set min_vram_mib = 0 to skip check")
        name, free_mib, total_mib = info
        if free_mib < s.min_vram_mib:
            raise RuntimeError(
                f"{name} has {free_mib} MiB free of {total_mib} MiB (need >= {s.min_vram_mib} MiB); "
                "stop other GPU workloads or lower min_vram_mib / context"
            )

    weights.ensure_staged(s, download=download)
    engine.ensure_binary(s)

    env = os.environ.copy()
    env.update(s.serve_env())
    args = s.serve_args()

    if foreground:
        os.execvpe(args[0], args, env)

    s.tf_cache_dir.mkdir(parents=True, exist_ok=True)
    log = s.log_file.open("ab")
    proc = subprocess.Popen(args, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    s.pid_file.write_text(f"{proc.pid}\n", encoding="utf-8")
    try:
        _wait_ready(s, proc)
    except Exception:
        if proc.poll() is None:
            proc.terminate()
        raise
    print(f"ready (pid {proc.pid}) at {_base_url(s)}/v1  log={s.log_file}")


def down(s: Settings) -> None:
    pid = _read_pid(s.pid_file)
    if pid is None:
        s.pid_file.unlink(missing_ok=True)
        print("not running")
        return
    os.kill(pid, signal.SIGTERM)
    for _ in range(40):
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            break
        time.sleep(0.25)
    s.pid_file.unlink(missing_ok=True)
    print(f"stopped pid {pid}")


def status(s: Settings) -> str:
    lines: list[str] = []
    pid = _read_pid(s.pid_file)
    lines.append(f"pid:    {pid if pid is not None else 'not managed / stopped'}")
    info = _gpu_info()
    if info:
        lines.append(f"gpu:    {info[0]} ({info[2] - info[1]} / {info[2]} MiB used, {info[1]} MiB free)")
    url = f"{_base_url(s)}/v1/models"
    try:
        with urllib.request.urlopen(url, timeout=2.0) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            models = [f"{m['id']} (ctx={m.get('context_length')})" for m in data.get("data", [])]
            lines.append(f"health: 200 OK — {', '.join(models)}")
    except Exception as exc:
        lines.append(f"health: unreachable ({exc})")
    return "\n".join(lines)


def tail(s: Settings, n: int = 40) -> str:
    if not s.log_file.is_file():
        return f"(no log file at {s.log_file})"
    lines = s.log_file.read_text(encoding="utf-8", errors="replace").splitlines()
    return "\n".join(lines[-n:])


def chat(s: Settings, prompt: str, *, max_tokens: int = 256, thinking: bool | None = None) -> str:
    body: dict[str, object] = {
        "model": s.served_name,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0.0,
    }
    if thinking is not None:
        body["chat_template_kwargs"] = {"enable_thinking": thinking}
    headers = {"Content-Type": "application/json"}
    if s.api_key:
        headers["Authorization"] = f"Bearer {s.api_key}"
    req = urllib.request.Request(
        f"{_base_url(s)}/v1/chat/completions",
        data=json.dumps(body).encode("utf-8"),
        headers=headers,
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=300.0) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    dt = time.perf_counter() - t0
    msg = data["choices"][0]["message"]
    usage = data.get("usage", {})
    ct = usage.get("completion_tokens", 0)
    out: list[str] = []
    if msg.get("reasoning_content"):
        out.append(f"<think>\n{msg['reasoning_content']}\n</think>\n")
    out.append(msg.get("content") or "")
    out.append(f"\n[{usage.get('prompt_tokens', 0)} prompt, {ct} completion in {dt:.2f}s ({ct / max(dt, 1e-6):.1f} tok/s)]")
    return "".join(out)
