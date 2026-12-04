"""런타임 초기화 후 4B 사전 확인에 필요한 세 장·기록·코드만 묶습니다."""
from pathlib import Path
import hashlib
import json
import zipfile

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "checkpoints/runs/20261127_053813"


def main() -> None:
    meta = json.loads((RUN / "run_metadata.json").read_text("utf-8"))
    names = ["MP_SEL_B027453.jpg", "MP_SEL_B027484.jpg", "MP_SEL_B027514.jpg"]
    entries = {}
    for name in names:
        content = (ROOT / "data/selected" / name).read_bytes()
        if hashlib.sha256(content).hexdigest() != meta["images_sha256"][name]:
            raise ValueError(f"학습 당시와 사진이 다릅니다: {name}")
        entries[f"data/selected/{name}"] = content
    entries["restored_run/run_metadata.json"] = (RUN / "run_metadata.json").read_bytes()
    entries["scripts/compare_baselines_restored.py"] = (ROOT / "scripts/compare_baselines.py").read_bytes()
    manifest = {"purpose": "기존 학습을 재실행하지 않고 4B 후보의 사전 추론만 실행", "image_count": 3,
                "training_performed_by_restore": False,
                "files": {name: hashlib.sha256(content).hexdigest() for name, content in entries.items()}}
    archive_path = ROOT / "outputs/pathway_4b_restore.zip"
    with zipfile.ZipFile(archive_path, "w", zipfile.ZIP_DEFLATED) as archive:
        for name, content in entries.items():
            archive.writestr(name, content)
        archive.writestr("restore_manifest.json", json.dumps(manifest, ensure_ascii=False, indent=2))
    digest = hashlib.sha256(archive_path.read_bytes()).hexdigest()
    helper = (ROOT / "src/colab_restore.py").read_text("utf-8")
    bootstrap = '''# 기존 Colab의 새 코드 셀에 전체를 복사해 실행하세요.
# GPU 런타임에서 환경·사진 3장·학습 기록을 복원하고 4B 추론만 실행합니다.
import sys
import subprocess
import shutil
import os
from collections import deque
from datetime import datetime, timezone
from pathlib import Path
from google.colab import files

'''+helper+'''

PROJECT = Path("/content/pathway-project")
RUN = PROJECT / "restored_run"
ENV = Path("/content/pathway-4b-env")
PYTHON = str(ENV / "bin/python")
RESTORE_ID = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f")
RESULT_ROOT = Path("/content/pathway-restored-probes") / RESTORE_ID
RESULT_ROOT.mkdir(parents=True)

def run_live(command, log):
    tail = deque(maxlen=30)
    with subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                          text=True, encoding="utf-8", errors="replace", bufsize=1) as process:
        for line in process.stdout:
            print(line, end="", flush=True)
            log.write(line)
            log.flush()
            tail.append(line)
        code = process.wait()
    if code != 0:
        raise RuntimeError(f"종료 코드: {code}\\n" + "".join(tail))

if shutil.which("nvidia-smi") is None:
    raise RuntimeError("Colab에서 런타임 → 런타임 유형 변경 → GPU를 선택한 뒤 이 셀을 실행하세요.")
print("파일 선택 창에서 pathway_4b_restore.zip 한 개를 선택하세요.")
uploaded = files.upload()
if len(uploaded) != 1:
    raise ValueError("복원 ZIP 한 개만 선택하세요.")
restore_bundle(next(iter(uploaded.values())), PROJECT, EXPECTED_RESTORE_SHA256)
del uploaded
print("사진 3장·기존 학습 기록·실행 코드 복원 완료")

try:
    with (RESULT_ROOT / "console.log").open("w", encoding="utf-8") as log:
        run_live(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"], log)
        os.environ["UV_PYTHON_INSTALL_DIR"] = "/content/pathway-python"
        os.environ["UV_CACHE_DIR"] = "/content/pathway-uv-cache"
        os.environ["PIP_CACHE_DIR"] = "/content/pathway-pip-cache"
        run_live([sys.executable, "-m", "pip", "install", "uv>=0.9,<1"], log)
        uv = [sys.executable, "-m", "uv"]
        if not Path(PYTHON).is_file():
            run_live(uv + ["venv", "--python", "3.14", str(ENV)], log)
        run_live([PYTHON, "-c", "import sys; assert sys.version_info[:2] == (3,14); print(sys.version)"], log)
        run_live(uv + ["pip", "install", "--python", PYTHON,
                       "torch==2.10.0", "torchvision==0.25.0",
                       "--index-url", "https://download.pytorch.org/whl/cu128"], log)
        run_live(uv + ["pip", "install", "--python", PYTHON,
                       "transformers==4.57.6", "accelerate==1.16.0", "Pillow>=11,<13"], log)
        run_live([PYTHON, "-c", "import torch,torchvision,transformers; "
                  "print('torch',torch.__version__,'torchvision',torchvision.__version__); "
                  "assert torch.cuda.is_available(), 'CUDA GPU가 없습니다'; "
                  "print(torch.cuda.get_device_name(0)); "
                  "assert torch.cuda.get_device_properties(0).total_memory/1024**3 >= 14, '14GiB 이상 GPU가 필요합니다'"], log)
        print("4B 후보의 사진 3장 × 질문 2개 추론을 실행합니다. 학습은 하지 않습니다.")
        run_live([PYTHON, "-u", str(PROJECT / "scripts/compare_baselines_restored.py"),
                  "--project-dir", str(PROJECT), "--run-dir", str(RUN),
                  "--output-dir", str(RESULT_ROOT / "results"), "--candidate-4b"], log)
        result = json.loads((RESULT_ROOT / "results/baseline_comparison.json").read_text("utf-8"))
        if result["status"] != "complete" or len(result["records"]) != 6 or result["training_performed"]:
            raise RuntimeError("6개 출력의 정상 완료를 확인하지 못했습니다.")
finally:
    result_zip = shutil.make_archive("/content/pathway_4b_probe_" + RESTORE_ID, "zip", RESULT_ROOT)
    print("결과/로그 다운로드:", Path(result_zip).name)
    files.download(result_zip)
print("완료: 내려받은 pathway_4b_probe_*.zip을 채팅에 보내주세요.")
'''
    bootstrap = bootstrap.replace("PROJECT = Path(\"/content/pathway-project\")",
                                  f"EXPECTED_RESTORE_SHA256 = {digest!r}\nPROJECT = Path(\"/content/pathway-project\")", 1)
    compile(bootstrap, "<restore-and-probe-cell>", "exec")
    cell_path = ROOT / "outputs/Colab_복원후_4B실행셀.txt"
    cell_path.write_text(bootstrap, "utf-8")
    print(f"복원 ZIP: outputs/{archive_path.name}, {archive_path.stat().st_size/1024**2:.2f} MiB")
    print(f"실행 셀: outputs/{cell_path.name}")


if __name__ == "__main__":
    main()
