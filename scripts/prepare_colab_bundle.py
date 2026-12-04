"""선정 사진과 라벨, 실행 코드만 Colab 업로드용 ZIP으로 묶습니다."""
from __future__ import annotations

import csv
import argparse
import hashlib
import json
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--qwen3-4b", action="store_true", help="4B 학습용 ZIP 생성")
    args = parser.parse_args()
    table = ROOT / "보행불편_라벨링.csv"
    with table.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if len(rows) != 50:
        raise ValueError(f"50장 파일을 기대했으나 CSV는 {len(rows)}행입니다.")
    names = [row["image_name"] for row in rows]
    if len(set(names)) != len(names):
        raise ValueError("CSV에 중복 파일명이 있습니다.")
    files = []
    for name in names:
        if Path(name).name != name or "/" in name or "\\" in name:
            raise ValueError("이미지명에는 경로를 넣을 수 없습니다.")
        path = ROOT / "data" / "selected" / name
        files.append((path, f"data/selected/{name}"))
    files += [(table, table.name),
              (ROOT / "scripts/train_vlm.py", "scripts/train_vlm.py"),
              (ROOT / "scripts/compare_baselines.py", "scripts/compare_baselines.py"),
              (ROOT / "src/colab_runner.py", "src/colab_runner.py"),
              (ROOT / "requirements-training.txt", "requirements-training.txt"),
              (ROOT / "requirements.txt", "requirements.txt")]
    manifest = {"purpose": "50장 전체 학습 파일; 독립 평가 세트 아님",
                "image_count": len(rows), "files": {}}
    for path, member in files:
        manifest["files"][member] = hashlib.sha256(path.read_bytes()).hexdigest()
    hashes = [manifest["files"][f"data/selected/{name}"] for name in names]
    if len(set(hashes)) != len(hashes):
        raise ValueError("내용이 동일한 이미지가 있습니다.")
    output = ROOT / ("outputs/pathway_colab_50_qwen3_4b.zip" if args.qwen3_4b else "outputs/pathway_colab_50.zip")
    output.parent.mkdir(exist_ok=True)
    with zipfile.ZipFile(output, "w", zipfile.ZIP_DEFLATED) as archive:
        for path, member in files:
            archive.write(path, member)
        archive.writestr("bundle_manifest.json", json.dumps(manifest, ensure_ascii=False, indent=2))
    print(f"완료: outputs/{output.name} ({output.stat().st_size / 1024**2:.1f} MiB), 사진 {len(rows)}장")


if __name__ == "__main__":
    main()
