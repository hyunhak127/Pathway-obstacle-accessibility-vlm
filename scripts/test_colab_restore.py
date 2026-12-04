"""실제 복원 파일의 누락 환경 재구성과 기존 파일 보존을 GPU 없이 검증합니다."""
from pathlib import Path
import hashlib
import json
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from colab_restore import restore_bundle


class RestoreTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = (ROOT / "outputs/pathway_4b_restore.zip").read_bytes()
        cls.digest = hashlib.sha256(cls.data).hexdigest()

    def test_restore_missing_environment_inputs_and_reuse(self):
        with tempfile.TemporaryDirectory() as folder:
            destination = Path(folder)
            manifest = restore_bundle(self.data, destination, self.digest)
            meta = json.loads((destination / "restored_run/run_metadata.json").read_text("utf-8"))
            images = list((destination / "data/selected").glob("*.jpg"))
            self.assertEqual(len(images), 3)
            self.assertFalse(manifest["training_performed_by_restore"])
            for image in images:
                self.assertEqual(hashlib.sha256(image.read_bytes()).hexdigest(), meta["images_sha256"][image.name])
            self.assertTrue((destination / "scripts/compare_baselines_restored.py").is_file())
            # 같은 복원 셀을 다시 실행해도 기존 입력을 손상하지 않습니다.
            self.assertEqual(restore_bundle(self.data, destination, self.digest), manifest)

    def test_wrong_upload_and_existing_changes_are_preserved(self):
        with tempfile.TemporaryDirectory() as folder:
            destination = Path(folder)
            with self.assertRaises(ValueError):
                restore_bundle(self.data, destination, "0"*64)
            target = destination / "data/selected/MP_SEL_B027453.jpg"
            target.parent.mkdir(parents=True)
            target.write_bytes(b"existing-user-data")
            with self.assertRaises(FileExistsError):
                restore_bundle(self.data, destination, self.digest)
            self.assertEqual(target.read_bytes(), b"existing-user-data")
            self.assertFalse((destination / "restored_run").exists())

    def test_full_50_image_training_bundle_restores(self):
        data = (ROOT / "outputs/pathway_colab_50_qwen3_4b.zip").read_bytes()
        digest = hashlib.sha256(data).hexdigest()
        with tempfile.TemporaryDirectory() as folder:
            destination = Path(folder)
            manifest = restore_bundle(data, destination, digest, manifest_name="bundle_manifest.json",
                                      expected_count=50, bundle_label="pathway_colab_50_qwen3_4b.zip")
            self.assertEqual(len(list((destination / "data/selected").glob("*.jpg"))), 50)
            self.assertEqual((destination / "보행불편_라벨링.csv").read_bytes(), (ROOT / "보행불편_라벨링.csv").read_bytes())
            self.assertIn("scripts/compare_baselines.py", manifest["files"])
            self.assertIn("scripts/train_vlm.py", manifest["files"])


if __name__ == "__main__":
    unittest.main()
