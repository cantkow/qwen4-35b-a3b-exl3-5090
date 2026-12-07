"""python3 -m cuda up|down|status|logs|build|download|command|chat|validate|systemd"""

from __future__ import annotations

import argparse
import shlex
import sys

from . import config, engine, serve, systemd, weights


def _fmt_command(s: config.Settings) -> str:
    env_parts = [f"{k}={shlex.quote(v)}" for k, v in sorted(s.serve_env().items())]
    cmd = shlex.join(s.serve_args())
    return (" ".join(env_parts) + " " if env_parts else "") + cmd


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="python3 -m cuda", description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)

    up = sub.add_parser("up", help="download/stage (if needed), build (if needed), and start the server")
    up.add_argument("--foreground", action="store_true", help="exec in the foreground (for systemd)")
    up.add_argument("--no-download", action="store_true", help="refuse to download missing snapshots")

    sub.add_parser("down", help="stop the server `up` started")
    sub.add_parser("status", help="pid, GPU memory, and /v1/models health")

    logs = sub.add_parser("logs", help="show the last lines of the server log")
    logs.add_argument("-n", type=int, default=40)

    b = sub.add_parser("build", help="build the pinned TensorFold sm_120 binary under tf_cache")
    b.add_argument("--rebuild", action="store_true", help="force zig build even if the binary exists")

    sub.add_parser("download", help="download and stage the pinned Qwen4-35B-A3B EXL3 4bpw + tokenizer + optional drafter")
    sub.add_parser("command", help="print the exact serve command and environment")

    c = sub.add_parser("chat", help="send one greedy prompt to the running server")
    c.add_argument("prompt")
    c.add_argument("--max-tokens", type=int, default=256)
    c.add_argument("--thinking", action=argparse.BooleanOptionalAction, default=None, help="override thinking mode")

    sub.add_parser("validate", help="validate settings and print the resolved command without touching disk or network")

    sd = sub.add_parser("systemd", help="write a systemd unit file under tf_cache (not enabled)")
    sd.add_argument("--port", type=int, default=None)
    sd.add_argument("--host", default=None)

    a = p.parse_args(argv)
    try:
        s = config.load()
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    if a.cmd == "validate":
        problems = config.validate(s)
        if problems:
            print("\n".join(problems), file=sys.stderr)
            return 1
        print(s.summary())
        print(_fmt_command(s))
        return 0

    problems = config.validate(s)
    if problems and a.cmd in ("up", "build", "download", "command"):
        print("\n".join(problems), file=sys.stderr)
        return 1

    try:
        if a.cmd == "up":
            serve.up(s, foreground=a.foreground, download=not a.no_download)
        elif a.cmd == "down":
            serve.down(s)
        elif a.cmd == "status":
            print(serve.status(s))
        elif a.cmd == "logs":
            print(serve.tail(s, a.n))
        elif a.cmd == "build":
            print(engine.ensure_binary(s, rebuild=a.rebuild))
        elif a.cmd == "download":
            print(weights.ensure_staged(s, download=True))
        elif a.cmd == "command":
            print(_fmt_command(s))
        elif a.cmd == "chat":
            print(serve.chat(s, a.prompt, max_tokens=a.max_tokens, thinking=a.thinking))
        elif a.cmd == "systemd":
            print(systemd.write(s, host=a.host, port=a.port))
    except Exception as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
