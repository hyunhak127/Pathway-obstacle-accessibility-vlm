"""별도 코드 ZIP 없이 실행하는 3항목 Colab 노트북을 생성합니다."""
import argparse
from pathlib import Path

from build_submission_notebook import build_notebook


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project-dir', type=Path, default=Path(__file__).resolve().parents[1])
    args = parser.parse_args()
    print(build_notebook(args.project_dir))


if __name__ == '__main__':
    main()
