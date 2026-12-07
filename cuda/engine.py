"""Build the pinned TensorFold CUDA native binary and vision codecs under tf_cache."""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

from .config import Settings

JPEG_REPO = "https://github.com/libjpeg-turbo/libjpeg-turbo.git"
JPEG_TAG = "3.1.4.1"
WEBP_REPO = "https://github.com/webmproject/libwebp.git"
WEBP_TAG = "v1.6.0"


def _run(cmd: list[str], *, cwd: Path | None = None) -> None:
    subprocess.run(cmd, cwd=cwd, check=True)


def _jobs() -> str:
    return str(max(1, os.cpu_count() or 4))


def _ensure_checkout(s: Settings) -> Path:
    work = s.tf_cache_dir / "builds" / f"{s.tensorfold_sha[:12]}-sm{s.sm}"
    if (work / "build.zig").is_file():
        head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=work, text=True).strip()
        if head == s.tensorfold_sha:
            return work
        raise RuntimeError(f"existing build dir {work} is at {head}, expected {s.tensorfold_sha}")

    work.parent.mkdir(parents=True, exist_ok=True)
    local_src = s.path(s.tensorfold_src) if s.tensorfold_src else None
    if local_src and (local_src / ".git").exists():
        # Fetch if needed, then add a detached worktree at the pinned SHA.
        check = subprocess.run(["git", "cat-file", "-e", f"{s.tensorfold_sha}^{{commit}}"], cwd=local_src)
        if check.returncode != 0:
            _run(["git", "fetch", s.tensorfold_repo, s.tensorfold_branch], cwd=local_src)
        _run(["git", "worktree", "add", "--detach", str(work), s.tensorfold_sha], cwd=local_src)
        return work

    _run(["git", "clone", "--branch", s.tensorfold_branch, "--single-branch", s.tensorfold_repo, str(work)])
    _run(["git", "checkout", "--detach", s.tensorfold_sha], cwd=work)
    return work


def _build_libturbojpeg(codecs_dir: Path, lib_dir: Path) -> Path:
    src = codecs_dir / f"libjpeg-turbo-{JPEG_TAG}"
    if not (src / "CMakeLists.txt").is_file():
        src.parent.mkdir(parents=True, exist_ok=True)
        _run(["git", "clone", "--depth", "1", "--branch", JPEG_TAG, JPEG_REPO, str(src)])
    bld = src / "build"
    _run([
        "cmake", "-S", str(src), "-B", str(bld),
        "-DCMAKE_BUILD_TYPE=Release",
        "-DENABLE_SHARED=ON", "-DENABLE_STATIC=OFF", "-DWITH_TURBOJPEG=ON",
    ])
    _run(["cmake", "--build", str(bld), "--target", "turbojpeg", "-j", _jobs()])
    built = bld / "libturbojpeg.so.0"
    if not built.exists():
        raise RuntimeError(f"libjpeg-turbo build did not produce {built}")
    dst = lib_dir / "libturbojpeg.so.0"
    shutil.copy2(built.resolve(), dst)
    return dst


def _build_libwebp(codecs_dir: Path, lib_dir: Path) -> Path:
    src = codecs_dir / f"libwebp-{WEBP_TAG}"
    if not (src / "CMakeLists.txt").is_file():
        src.parent.mkdir(parents=True, exist_ok=True)
        _run(["git", "clone", "--depth", "1", "--branch", WEBP_TAG, WEBP_REPO, str(src)])
    bld = src / "build"
    _run([
        "cmake", "-S", str(src), "-B", str(bld),
        "-DCMAKE_BUILD_TYPE=Release",
        "-DBUILD_SHARED_LIBS=ON",
        "-DWEBP_BUILD_ANIM_UTILS=OFF", "-DWEBP_BUILD_CWEBP=OFF", "-DWEBP_BUILD_DWEBP=OFF",
        "-DWEBP_BUILD_GIF2WEBP=OFF", "-DWEBP_BUILD_IMG2WEBP=OFF", "-DWEBP_BUILD_VWEBP=OFF",
        "-DWEBP_BUILD_WEBPINFO=OFF", "-DWEBP_BUILD_WEBPMUX=OFF", "-DWEBP_BUILD_EXTRAS=OFF",
    ])
    _run(["cmake", "--build", str(bld), "--target", "webpdecoder", "-j", _jobs()])
    built = bld / "libwebpdecoder.so.3"
    if not built.exists():
        raise RuntimeError(f"libwebp build did not produce {built}")
    dst = lib_dir / "libwebpdecoder.so.3"
    shutil.copy2(built.resolve(), dst)
    return dst


def ensure_codecs(s: Settings, binary: Path, *, rebuild: bool = False) -> Path:
    """Ensure pinned libturbojpeg.so.0 (3.1.4.1) and libwebpdecoder.so.3 (1.6.0) exist in ../lib next to binary."""
    lib_dir = binary.parent.parent / "lib"
    lib_dir.mkdir(parents=True, exist_ok=True)

    if s.lib_dir:
        src_dir = s.path(s.lib_dir)
        for name in ("libturbojpeg.so.0", "libwebpdecoder.so.3", "libtfgrammar.so"):
            src = src_dir / name
            dst = lib_dir / name
            if src.is_file() and (rebuild or not dst.is_file()):
                shutil.copy2(src.resolve(), dst)
        return lib_dir

    if not (s.vision and s.build_codecs):
        return lib_dir

    need_jpeg = rebuild or not (lib_dir / "libturbojpeg.so.0").is_file()
    need_webp = rebuild or not (lib_dir / "libwebpdecoder.so.3").is_file()
    if not (need_jpeg or need_webp):
        return lib_dir

    if not shutil.which("cmake"):
        raise RuntimeError(
            "cmake is required to build pinned JPEG/WebP codecs (libjpeg-turbo 3.1.4.1 & libwebp 1.6.0); "
            "install cmake, set [engine].lib_dir to prebuilt libraries, or set build_codecs = false (PNG only)"
        )

    codecs_dir = s.tf_cache_dir / "codecs"
    if need_jpeg:
        _build_libturbojpeg(codecs_dir, lib_dir)
    if need_webp:
        _build_libwebp(codecs_dir, lib_dir)
    return lib_dir


def ensure_binary(s: Settings, *, rebuild: bool = False) -> Path:
    if s.binary:
        p = s.path(s.binary)
        if not p.is_file():
            raise RuntimeError(f"configured binary does not exist: {p}")
        if s.vision:
            ensure_codecs(s, p, rebuild=rebuild)
        return p

    binary = s.binary_path
    if binary.is_file() and not rebuild:
        if s.vision:
            ensure_codecs(s, binary, rebuild=False)
        return binary

    zig = s.path(s.zig) if s.zig else Path(shutil.which("zig") or "")
    if not zig.is_file():
        raise RuntimeError(f"Zig 0.17.0 binary not found at {s.zig!r}; set [engine].zig in local.toml")
    nvcc = s.path(s.nvcc) if s.nvcc else Path(shutil.which("nvcc") or "")
    if not nvcc.is_file():
        raise RuntimeError(f"nvcc not found at {s.nvcc!r}; set [engine].nvcc in local.toml")

    work = _ensure_checkout(s)
    _run(
        [str(zig), "build", "native", f"-Dnvcc={nvcc}", f"-Dsm={s.sm}"],
        cwd=work,
    )
    if not binary.is_file():
        raise RuntimeError(f"zig build succeeded but expected binary not found at {binary}")
    if s.vision:
        ensure_codecs(s, binary, rebuild=rebuild)
    return binary
