"""비공개 사진과 GPU 없이 실패 원인이 출력과 로그에 보존되는지 검증합니다."""
from __future__ import annotations

import contextlib
import io
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from colab_runner import run_logged


class RunnerTests(unittest.TestCase):
    def test_failure_exposes_original_stderr_and_exit_code(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "failed.log"
            captured = io.StringIO()
            with contextlib.redirect_stdout(captured):
                with self.assertRaises(RuntimeError) as caught:
                    run_logged([sys.executable, "-u", "-c",
                                "import sys; print('progress'); "
                                "print('REAL_CAUSE', file=sys.stderr); sys.exit(3)"], path)
            self.assertIn("REAL_CAUSE", str(caught.exception))
            self.assertIn("종료 코드: 3", str(caught.exception))
            self.assertIn("REAL_CAUSE", captured.getvalue())
            self.assertIn("REAL_CAUSE", path.read_text(encoding="utf-8"))
            self.assertIn("progress", path.read_text(encoding="utf-8"))

    def test_success_keeps_output(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "success.log"
            with contextlib.redirect_stdout(io.StringIO()):
                run_logged([sys.executable, "-c", "print('SUCCESS')"], path)
            self.assertIn("SUCCESS", path.read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
