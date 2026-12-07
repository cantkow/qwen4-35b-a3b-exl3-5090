"""Unit tests for recipe configuration, validation, and command rendering."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from cuda import config, systemd


class TestConfig(unittest.TestCase):
    def test_defaults_validate_cleanly(self) -> None:
        s = config.load(local_path=Path("/nonexistent/local.toml"), environ={})
        self.assertEqual(config.validate(s), [])
        self.assertEqual(s.repo, "BobClawblaw/Qwen4-35B-A3B-EXL3-4bpw")
        self.assertTrue(s.vision)
        self.assertEqual(s.context, 262144)
        self.assertEqual(s.chunk, 512)
        self.assertEqual(s.sm, 120)
        self.assertTrue(s.effective_drafts)
        self.assertTrue(s.effective_dflash2)
        self.assertEqual(s.drafter, "radixark")
        self.assertEqual(s.effective_drafter_preset, "radixark")
        self.assertEqual(s.effective_drafter_repo, "RadixArk/Qwen4-35B-A3B-Dflash2")
        self.assertEqual(s.effective_drafter_revision, "cb9d9b21871526620506c9a6fb4d3f5ffff1bdc7")
        self.assertIn("models--RadixArk--Qwen4-35B-A3B-Dflash2", str(s.staged_drafter_dir))
        env = s.serve_env()
        self.assertEqual(env["TF_FLASHNEXT_CHUNK"], "512")
        self.assertEqual(env["TF_FLASHNEXT_CHUNK_SOLO"], "512")
        args = s.serve_args()
        self.assertIn("--vision", args)
        self.assertIn("--context", args)
        self.assertIn("262144", args)
        self.assertNotIn("--no-drafts", args)
        self.assertIn("--drafter", args)
        self.assertIn(str(s.staged_drafter_dir), args)
        self.assertIn("--no-thinking", args)

    def test_drafter_modes(self) -> None:
        s_alias = config.load(local_path=Path("/nonexistent/local.toml"), environ={"DRAFTER": "dflash2"})
        self.assertEqual(config.validate(s_alias), [])
        self.assertTrue(s_alias.effective_dflash2)
        self.assertEqual(s_alias.effective_drafter_preset, "radixark")
        self.assertEqual(s_alias.effective_drafter_repo, "RadixArk/Qwen4-35B-A3B-Dflash2")

        for cyber_name in ("blackfrost", "cyber"):
            s_bf = config.load(local_path=Path("/nonexistent/local.toml"), environ={"DRAFTER": cyber_name})
            self.assertEqual(config.validate(s_bf), [])
            self.assertTrue(s_bf.effective_drafts)
            self.assertTrue(s_bf.effective_dflash2)
            self.assertEqual(s_bf.effective_drafter_preset, "blackfrost")
            self.assertEqual(s_bf.effective_drafter_repo, "Blackfrost-AI/Cyber-Frost-35B-DFlash2")
            self.assertEqual(s_bf.effective_drafter_revision, "964e316ea4fdbb78079a37c7d0b998917edbba9d")
            self.assertIn("models--Blackfrost-AI--Cyber-Frost-35B-DFlash2", str(s_bf.staged_drafter_dir))
            self.assertIn("--drafter", s_bf.serve_args())

        s_mtp = config.load(local_path=Path("/nonexistent/local.toml"), environ={"DRAFTER": "mtp"})
        self.assertEqual(config.validate(s_mtp), [])
        self.assertTrue(s_mtp.effective_drafts)
        self.assertFalse(s_mtp.effective_dflash2)
        self.assertNotIn("--no-drafts", s_mtp.serve_args())
        self.assertNotIn("--drafter", s_mtp.serve_args())

        s_none = config.load(local_path=Path("/nonexistent/local.toml"), environ={"DRAFTER": "none"})
        self.assertEqual(config.validate(s_none), [])
        self.assertFalse(s_none.effective_drafts)
        self.assertIn("--no-drafts", s_none.serve_args())
        self.assertNotIn("--drafter", s_none.serve_args())

        s_bad = config.load(local_path=Path("/nonexistent/local.toml"), environ={"DRAFTER": "bogus"})
        self.assertTrue(any("serve.drafter" in p for p in config.validate(s_bad)))

    def test_custom_drafter_repo_override(self) -> None:
        s = config.load(
            local_path=Path("/nonexistent/local.toml"),
            environ={
                "DRAFTER": "radixark",
                "DRAFTER_REPO": "example/custom-dflash2",
                "DRAFTER_REVISION": "a" * 40,
            },
        )
        self.assertEqual(config.validate(s), [])
        self.assertEqual(s.effective_drafter_repo, "example/custom-dflash2")
        self.assertEqual(s.effective_drafter_revision, "a" * 40)

    def test_text_only_196k_override(self) -> None:
        s = config.load(
            local_path=Path("/nonexistent/local.toml"),
            environ={"VISION": "false", "CONTEXT": "196608"},
        )
        self.assertEqual(config.validate(s), [])
        self.assertFalse(s.vision)
        self.assertEqual(s.context, 196608)
        args = s.serve_args()
        self.assertNotIn("--vision", args)
        self.assertIn("196608", args)

    def test_lib_dir_wires_jpeg_and_webp_env(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            ld = Path(td)
            (ld / "libturbojpeg.so.0").write_bytes(b"")
            (ld / "libwebpdecoder.so.3").write_bytes(b"")
            s = config.load(
                local_path=Path("/nonexistent/local.toml"),
                environ={"LIB_DIR": str(ld)},
            )
            self.assertEqual(config.validate(s), [])
            env = s.serve_env()
            self.assertEqual(env["TENSORFOLD_LIBTURBOJPEG"], str(ld / "libturbojpeg.so.0"))
            self.assertEqual(env["TENSORFOLD_LIBWEBP"], str(ld / "libwebpdecoder.so.3"))

    def test_reference_profile_disables_drafts(self) -> None:
        s = config.load(local_path=Path("/nonexistent/local.toml"), environ={"PROFILE": "reference"})
        self.assertEqual(config.validate(s), [])
        self.assertFalse(s.effective_drafts)
        self.assertIn("--no-drafts", s.serve_args())

    def test_validation_rejects_bad_values(self) -> None:
        s = config.load(
            local_path=Path("/nonexistent/local.toml"),
            environ={"SM": "75", "CONTEXT": "500000", "PROFILE": "invalid"},
        )
        problems = config.validate(s)
        self.assertTrue(any("engine.sm" in p for p in problems))
        self.assertTrue(any("serve.context" in p for p in problems))
        self.assertTrue(any("serve.profile" in p for p in problems))

    def test_systemd_unit_renders(self) -> None:
        s = config.load(local_path=Path("/nonexistent/local.toml"), environ={})
        unit = systemd.render(s, host="0.0.0.0", port=30000)
        self.assertIn("TF_FLASHNEXT_CHUNK=512", unit)
        self.assertIn("Environment=HOST=0.0.0.0", unit)
        self.assertIn("Environment=PORT=30000", unit)
        self.assertNotIn("Environment=DRAFTER=", unit)
        self.assertIn("-m cuda up --foreground --no-download", unit)

        s_bf = config.load(local_path=Path("/nonexistent/local.toml"), environ={"DRAFTER": "blackfrost"})
        unit_bf = systemd.render(s_bf, host="0.0.0.0", port=30000)
        self.assertIn("Environment=DRAFTER=blackfrost", unit_bf)


if __name__ == "__main__":
    unittest.main()
