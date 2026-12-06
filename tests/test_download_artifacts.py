import importlib.util
import io
import os
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest.mock import Mock, patch
import zipfile


SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "download_artifacts.py"
spec = importlib.util.spec_from_file_location("download_artifacts", SCRIPT)
artifacts = importlib.util.module_from_spec(spec)
spec.loader.exec_module(artifacts)

EXPECTED_REPOS = {
    "glvsks/HEGM-KuaiRec-K3": "kuairec_k3",
    "glvsks/HEGM-KuaiRec-K6": "kuairec_k6",
    "glvsks/HEGM-KuaiRec-K9": "kuairec_k9",
    "glvsks/HEGM-KuaiRec-K12": "kuairec_k12",
    "glvsks/HEGM-VK-LSVD-K3": "vklsvd_k3",
    "glvsks/HEGM-VK-LSVD-K6": "vklsvd_k6",
    "glvsks/HEGM-VK-LSVD-K9": "vklsvd_k9",
    "glvsks/HEGM-VK-LSVD-K12": "vklsvd_k12",
}


class DownloadArtifactsTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        previous_dir = os.getcwd()
        os.chdir(tmp.name)
        self.addCleanup(os.chdir, previous_dir)
        self.output = io.StringIO()
        stdout = patch("sys.stdout", self.output)
        stdout.start()
        self.addCleanup(stdout.stop)

    def hub_download(self, *, repo_id, filename, local_dir):
        self.assertEqual(filename, "last.ckpt")
        self.assertEqual(Path(local_dir), Path("checkpoints") / EXPECTED_REPOS[repo_id])
        target = Path(local_dir) / filename
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(repo_id.encode())
        return str(target)

    def test_hub_downloads_all_eight_to_evaluation_paths_without_drive(self):
        hub = types.SimpleNamespace(hf_hub_download=Mock(side_effect=self.hub_download))
        with patch.dict(sys.modules, {"huggingface_hub": hub}), patch.object(
            artifacts, "download_and_extract"
        ) as drive:
            self.assertTrue(artifacts.download_checkpoints())
        drive.assert_not_called()
        self.assertEqual(hub.hf_hub_download.call_count, 8)
        for repo_id, name in EXPECTED_REPOS.items():
            self.assertEqual(Path("checkpoints", name, "last.ckpt").read_bytes(), repo_id.encode())

    def test_partial_hub_failure_falls_back_to_drive_archive(self):
        def fail_after_first(**kwargs):
            if kwargs["repo_id"] == "glvsks/HEGM-KuaiRec-K3":
                return self.hub_download(**kwargs)
            raise OSError("Hub unavailable")

        def drive_download(url, output, quiet):
            self.assertIn(artifacts.CHECKPOINTS_FILE_ID, url)
            with zipfile.ZipFile(output, "w") as archive:
                for name in EXPECTED_REPOS.values():
                    archive.writestr(f"{name}/last.ckpt", b"drive checkpoint")
            return output

        hub = types.SimpleNamespace(hf_hub_download=fail_after_first)
        gdown = types.SimpleNamespace(download=Mock(side_effect=drive_download))
        with patch.dict(sys.modules, {"huggingface_hub": hub, "gdown": gdown}):
            self.assertTrue(artifacts.download_checkpoints())
        gdown.download.assert_called_once()
        for name in EXPECTED_REPOS.values():
            self.assertEqual(Path("checkpoints", name, "last.ckpt").read_bytes(), b"drive checkpoint")

    def test_both_sources_failing_returns_nonzero_status(self):
        hub = types.SimpleNamespace(hf_hub_download=Mock(side_effect=OSError("Hub unavailable")))
        with patch.dict(sys.modules, {"huggingface_hub": hub}), patch.object(
            artifacts, "download_and_extract", return_value=(False, [])
        ), patch.object(sys, "argv", [str(SCRIPT), "--checkpoints"]):
            self.assertEqual(artifacts.main(), 1)
        self.assertNotIn("Done.", self.output.getvalue())

    def test_splits_only_does_not_require_hub(self):
        with patch.dict(sys.modules, {"huggingface_hub": None}), patch.object(
            artifacts, "download_and_extract", return_value=(True, ["KuaiRec/test.parquet"])
        ) as drive, patch.object(sys, "argv", [str(SCRIPT), "--splits"]):
            self.assertEqual(artifacts.main(), 0)
        drive.assert_called_once_with(artifacts.SPLITS_FILE_ID, "data/processed", "splits.zip")

    def test_all_still_downloads_checkpoints_when_splits_fail(self):
        with patch.object(artifacts, "download_splits", return_value=False), patch.object(
            artifacts, "download_checkpoints", return_value=True
        ) as checkpoints, patch.object(sys, "argv", [str(SCRIPT), "--all"]):
            self.assertEqual(artifacts.main(), 1)
        checkpoints.assert_called_once()


if __name__ == "__main__":
    unittest.main()
