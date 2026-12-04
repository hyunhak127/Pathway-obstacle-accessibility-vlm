"""Colab 셀에서 하위 프로세스의 출력과 실제 실패 원인을 표시합니다."""
from __future__ import annotations

from collections import deque
from pathlib import Path
import subprocess
from typing import Sequence


def run_logged(command: Sequence[str], log_path: Path) -> None:
    """stdout/stderr를 셀과 파일에 함께 기록하고 실패 시 마지막 로그를 노출합니다."""
    log_path = Path(log_path)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    tail: deque[str] = deque(maxlen=40)
    with log_path.open("w", encoding="utf-8") as log:
        with subprocess.Popen(
            command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, encoding="utf-8", errors="replace", bufsize=1,
        ) as process:
            assert process.stdout is not None
            for line in process.stdout:
                print(line, end="", flush=True)
                log.write(line)
                log.flush()
                tail.append(line)
            returncode = process.wait()
    if returncode != 0:
        details = "".join(tail).strip() or "출력 없이 종료되었습니다. GPU/런타임 상태를 확인하세요."
        raise RuntimeError(
            f"학습 프로세스 종료 코드: {returncode}\n"
            f"전체 로그: {log_path.name}\n아래가 실제 원인 로그입니다.\n{details}"
        )
