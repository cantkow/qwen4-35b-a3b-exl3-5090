"""Settings: recipe.toml defaults, local.toml overrides for this host, then upper-case environment variables."""

from __future__ import annotations

import os
import re
import shlex
import tomllib
from dataclasses import dataclass, fields
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RECIPE_TOML = ROOT / "recipe.toml"
LOCAL_TOML = ROOT / "local.toml"

VALID_PROFILES = ("chat", "reference")
DFLASH2_DRAFTERS = ("radixark", "dflash2", "blackfrost", "cyber")
VALID_DRAFTERS = (*DFLASH2_DRAFTERS, "mtp", "none")
HEX40 = re.compile(r"^[0-9a-f]{40}$")


def _parse_bool(raw: str) -> bool:
    v = raw.strip().lower()
    if v in ("1", "true", "yes", "on"):
        return True
    if v in ("0", "false", "no", "off"):
        return False
    raise ValueError(f"invalid boolean value: {raw!r}")


@dataclass
class Settings:
    # [model]
    repo: str = ""
    revision: str = ""
    served_name: str = ""
    model_dir: str = ""
    tokenizer_repo: str = ""
    tokenizer_revision: str = ""
    tokenizer_subdir: str = "tokenizer-compat"
    radixark_drafter_repo: str = ""
    radixark_drafter_revision: str = ""
    blackfrost_drafter_repo: str = ""
    blackfrost_drafter_revision: str = ""
    drafter_repo: str = ""
    drafter_revision: str = ""
    drafter_dir: str = ""

    # [engine]
    tensorfold_repo: str = ""
    tensorfold_branch: str = ""
    tensorfold_sha: str = ""
    tensorfold_src: str = ""
    zig: str = ""
    nvcc: str = "/usr/local/cuda/bin/nvcc"
    sm: int = 120
    binary: str = ""
    lib_dir: str = ""
    build_codecs: bool = True

    # [local]
    host: str = "127.0.0.1"
    port: int = 30000
    hf_cache: str = "~/.cache/huggingface"
    tf_cache: str = "~/.cache/tensorfold-qwen4-35b-a3b-exl3"

    # [serve]
    profile: str = "chat"
    vision: bool = True
    context: int = 262144
    parallel: int = 1
    drafts: bool = True
    drafter: str = "radixark"
    chunk: int = 512
    thinking: bool = False
    max_tokens: int = 32768
    temperature: str = ""
    prompt_cache_gib: float = 0.0
    loop_guard: bool = False
    dashboard: bool = False
    api_key: str = ""
    extra_args: str = ""
    extra_env: str = ""
    min_vram_mib: int = 30000

    @staticmethod
    def path(raw: str) -> Path:
        return Path(raw).expanduser()

    @property
    def hf_cache_dir(self) -> Path:
        return self.path(self.hf_cache)

    @property
    def tf_cache_dir(self) -> Path:
        return self.path(self.tf_cache)

    @property
    def staged_model_dir(self) -> Path:
        if self.model_dir:
            return self.path(self.model_dir)
        return self.tf_cache_dir / "staged" / f"{self.repo.replace('/', '--')}@{self.revision[:12]}"

    @property
    def effective_drafter_preset(self) -> str:
        if self.drafter in ("blackfrost", "cyber"):
            return "blackfrost"
        if self.drafter in ("radixark", "dflash2"):
            return "radixark"
        return self.drafter

    @property
    def effective_drafter_repo(self) -> str:
        if self.drafter_repo:
            return self.drafter_repo
        if self.effective_drafter_preset == "blackfrost":
            return self.blackfrost_drafter_repo
        if self.effective_drafter_preset == "radixark":
            return self.radixark_drafter_repo
        return ""

    @property
    def effective_drafter_revision(self) -> str:
        if self.drafter_revision:
            return self.drafter_revision
        if self.effective_drafter_preset == "blackfrost":
            return self.blackfrost_drafter_revision
        if self.effective_drafter_preset == "radixark":
            return self.radixark_drafter_revision
        return ""

    @property
    def staged_drafter_dir(self) -> Path:
        if self.drafter_dir:
            return self.path(self.drafter_dir)
        return self.hf_cache_dir / "hub" / f"models--{self.effective_drafter_repo.replace('/', '--')}" / "snapshots" / self.effective_drafter_revision

    @property
    def binary_path(self) -> Path:
        if self.binary:
            return self.path(self.binary)
        return self.tf_cache_dir / "builds" / f"{self.tensorfold_sha[:12]}-sm{self.sm}" / "zig-out" / "native" / "bin" / "tensorfold-native"

    @property
    def pid_file(self) -> Path:
        return self.tf_cache_dir / "server.pid"

    @property
    def log_file(self) -> Path:
        return self.tf_cache_dir / "server.log"

    @property
    def effective_drafts(self) -> bool:
        return self.drafts and self.profile != "reference" and self.drafter != "none"

    @property
    def effective_dflash2(self) -> bool:
        return self.effective_drafts and self.drafter in DFLASH2_DRAFTERS

    def serve_env(self) -> dict[str, str]:
        env: dict[str, str] = {}
        if self.chunk > 0:
            env["TF_FLASHNEXT_CHUNK"] = str(self.chunk)
            env["TF_FLASHNEXT_CHUNK_SOLO"] = str(self.chunk)
        if self.vision and self.lib_dir:
            ld = self.path(self.lib_dir)
            if (ld / "libturbojpeg.so.0").is_file():
                env["TENSORFOLD_LIBTURBOJPEG"] = str(ld / "libturbojpeg.so.0")
            if (ld / "libwebpdecoder.so.3").is_file():
                env["TENSORFOLD_LIBWEBP"] = str(ld / "libwebpdecoder.so.3")
        if self.extra_env.strip():
            for token in shlex.split(self.extra_env):
                if "=" not in token:
                    raise ValueError(f"extra_env token must be KEY=VAL: {token!r}")
                k, v = token.split("=", 1)
                env[k] = v
        return env

    def serve_args(self) -> list[str]:
        args = [
            str(self.binary_path),
            "serve",
            str(self.staged_model_dir),
            "--name",
            self.served_name,
            "--host",
            self.host,
            "--port",
            str(self.port),
            "--context",
            str(self.context),
            "--parallel",
            str(self.parallel),
            "--max-tokens",
            str(self.max_tokens),
            "--prompt-cache-gib",
            f"{self.prompt_cache_gib:g}",
        ]
        if self.vision:
            args.append("--vision")
        if not self.effective_drafts:
            args.append("--no-drafts")
        elif self.effective_dflash2:
            args.extend(["--drafter", str(self.staged_drafter_dir)])
        args.append("--thinking" if self.thinking else "--no-thinking")
        if self.temperature.strip():
            args.extend(["--temperature", self.temperature.strip()])
        if self.loop_guard:
            args.append("--loop-guard")
        if self.dashboard:
            args.append("--dashboard")
        if self.api_key:
            args.extend(["--api-key", self.api_key])
        if self.extra_args.strip():
            args.extend(shlex.split(self.extra_args))
        return args

    def summary(self) -> str:
        if not self.effective_drafts:
            draft_label = "off (--no-drafts)"
        elif self.effective_dflash2:
            repo = self.effective_drafter_repo
            rev = self.effective_drafter_revision
            preset = self.effective_drafter_preset
            if self.drafter_dir:
                draft_label = f"DFlash2 ({preset}: {self.drafter_dir})"
            else:
                draft_label = f"DFlash2 ({preset}: {repo}@{rev[:12]})"
        else:
            draft_label = "embedded NVFP4-packed MTP"
        vision_label = "on (--vision)" if self.vision else "off"
        return "\n".join([
            f"model:   {self.repo}@{self.revision[:12]} ({self.served_name})",
            f"engine:  {self.tensorfold_branch}@{self.tensorfold_sha[:12]} (sm_{self.sm})",
            f"serve:   http://{self.host}:{self.port}/v1  context={self.context}  parallel={self.parallel}  chunk={self.chunk}  vision={vision_label}  drafts={draft_label}",
        ])


def _apply_toml(target: dict[str, object], path: Path) -> None:
    if not path.is_file():
        return
    data = tomllib.loads(path.read_text(encoding="utf-8"))
    for section, values in data.items():
        if not isinstance(values, dict):
            raise ValueError(f"{path}: expected table for [{section}]")
        for key, val in values.items():
            target[key] = val


def load(
    recipe_path: Path = RECIPE_TOML,
    local_path: Path = LOCAL_TOML,
    environ: dict[str, str] | None = None,
) -> Settings:
    raw: dict[str, object] = {}
    _apply_toml(raw, recipe_path)
    _apply_toml(raw, local_path)
    env = os.environ if environ is None else environ

    field_map = {f.name: f for f in fields(Settings)}
    unknown = sorted(set(raw) - set(field_map))
    if unknown:
        raise ValueError(f"unknown recipe keys: {', '.join(unknown)}")

    kwargs: dict[str, object] = {}
    for name, f in field_map.items():
        env_key = name.upper()
        if env_key in env:
            val_str = env[env_key]
            if f.type == "bool":
                kwargs[name] = _parse_bool(val_str)
            elif f.type == "int":
                kwargs[name] = int(val_str)
            elif f.type == "float":
                kwargs[name] = float(val_str)
            else:
                kwargs[name] = val_str
        elif name in raw:
            val = raw[name]
            if f.type == "float" and isinstance(val, int) and not isinstance(val, bool):
                val = float(val)
            kwargs[name] = val

    return Settings(**kwargs)


def validate(s: Settings) -> list[str]:
    problems: list[str] = []
    if not s.repo:
        problems.append("model.repo must be set")
    if not HEX40.match(s.revision):
        problems.append(f"model.revision must be a 40-char git SHA (got {s.revision!r})")
    if not s.served_name:
        problems.append("model.served_name must be set")
    if not s.model_dir:
        if not s.tokenizer_repo:
            problems.append("model.tokenizer_repo must be set when model_dir is empty")
        if not HEX40.match(s.tokenizer_revision):
            problems.append(f"model.tokenizer_revision must be a 40-char git SHA (got {s.tokenizer_revision!r})")
    if not s.binary and not HEX40.match(s.tensorfold_sha):
        problems.append(f"engine.tensorfold_sha must be a 40-char git SHA (got {s.tensorfold_sha!r})")
    if s.sm not in (80, 86, 89, 120, 121):
        problems.append(f"engine.sm must be a supported CUDA arch (80, 86, 89, 120, 121; got {s.sm})")
    if s.profile not in VALID_PROFILES:
        problems.append(f"serve.profile must be one of {VALID_PROFILES} (got {s.profile!r})")
    if s.drafter not in VALID_DRAFTERS:
        problems.append(f"serve.drafter must be one of {VALID_DRAFTERS} (got {s.drafter!r})")
    if s.effective_dflash2 and not s.drafter_dir:
        if not s.effective_drafter_repo:
            problems.append(f"drafter repo must be set for serve.drafter={s.drafter!r} when drafter_dir is empty")
        if not HEX40.match(s.effective_drafter_revision):
            problems.append(
                f"drafter revision must be a 40-char git SHA for serve.drafter={s.drafter!r} (got {s.effective_drafter_revision!r})"
            )
    if not (1 <= s.context <= 262144):
        problems.append(f"serve.context must be between 1 and 262144 (got {s.context})")
    if not (1 <= s.parallel <= 16):
        problems.append(f"serve.parallel must be between 1 and 16 (got {s.parallel})")
    if not (64 <= s.chunk <= 16384):
        problems.append(f"serve.chunk must be between 64 and 16384 (got {s.chunk})")
    if not (1 <= s.port <= 65535):
        problems.append(f"local.port must be between 1 and 65535 (got {s.port})")
    if s.prompt_cache_gib < 0:
        problems.append(f"serve.prompt_cache_gib must be >= 0 (got {s.prompt_cache_gib})")
    try:
        _ = s.serve_env()
    except ValueError as exc:
        problems.append(str(exc))
    return problems
