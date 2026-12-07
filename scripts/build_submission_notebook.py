"""별도 소스 파일 없이 Colab에서 실행하는 제출용 노트북을 만듭니다."""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import nbformat

NOTEBOOK = '보행불편_VLM_3항목학습.ipynb'
SOURCES = [
    ('scripts/compare_baselines.py', '고정된 4B 모델과 생성 설정'),
    ('scripts/three_field_task.py', '3항목 질문과 평가 분리'),
    ('scripts/prepare_three_field_images.py', '샘플에서 학습 50장과 평가 10장 선정'),
    ('scripts/train_vlm.py', '기존 프로젝트의 모델 로딩, LoRA 학습과 추론 구현'),
]


def code(source, tag):
    return nbformat.v4.new_code_cell(source, metadata={'tags': [tag]})


def source_literal(text):
    if "'''" not in text:
        return "r'''" + text + "'''"
    return repr(text)


def make_notebook(root: Path):
    root = Path(root)
    cells = [nbformat.v4.new_markdown_cell(
        '# 보행 불편요소 설명 VLM\n\n'
        '**Colab에서 이 노트북 하나를 열고 위에서부터 실행합니다.** '
        '모델 코드, 한국어 라벨과 평가 명세가 이 파일 안에 포함되어 있습니다.\n\n'
        '1. 런타임 유형에서 **GPU(T4 또는 14 GiB 이상)**를 선택합니다.\n'
        '2. 셀을 실행하다 파일 선택 창이 뜨면 AI Hub 원본 샘플 '
        '`2019-01-004.인도보행영상_sample.zip`을 업로드합니다.\n'
        '3. Qwen3-VL-4B의 3항목 LoRA 학습과 학습 전후 평가를 수행하고 사진과 출력 결과를 표시합니다.\n\n'
        '데이터 출처: https://aihub.or.kr/aihubdata/data/view.do?dataSetSn=189\n\n'
        '학습 50장 / 별도 원본 그룹 평가 10장, 3 epoch입니다. '
        '실행할 때 새 어댑터를 학습하며 기반 모델은 Hugging Face에서 다운로드합니다. '
        '원본 사진과 기존 학습 가중치는 파일에 포함하지 않았습니다.'
    )]
    runner = (root/'src/colab_runner.py').read_text(encoding='utf-8-sig')
    setup = runner + '''
from datetime import datetime, timezone
import os
import shutil
import sys

RUN_ID = datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S_%f')
RUN_ROOT = Path('/content/pathway-submission') / RUN_ID
PROJECT = RUN_ROOT / 'project'
RESULT = RUN_ROOT / 'results'
PROJECT.mkdir(parents=True, exist_ok=False)
PYTHON = '/content/pathway-submission-env/bin/python'

if shutil.which('nvidia-smi') is None:
    raise RuntimeError('Colab의 런타임 유형을 GPU로 바꾸고 다시 실행하세요.')
run_logged(['nvidia-smi', '--query-gpu=name,memory.total', '--format=csv,noheader'], RUN_ROOT/'gpu.log')
run_logged([sys.executable, '-m', 'pip', 'install', 'uv>=0.9,<1'], RUN_ROOT/'install_uv.log')
UV = [sys.executable, '-m', 'uv']
if not Path(PYTHON).is_file():
    run_logged(UV + ['venv', '--python', '3.14', '/content/pathway-submission-env'], RUN_ROOT/'create_env.log')
run_logged(UV + ['pip', 'install', '--python', PYTHON,
                 'torch==2.10.0', 'torchvision==0.25.0',
                 '--index-url', 'https://download.pytorch.org/whl/cu128'], RUN_ROOT/'install_torch.log')
run_logged(UV + ['pip', 'install', '--python', PYTHON,
                 'transformers==4.57.6', 'peft==0.18.1', 'accelerate==1.16.0',
                 'Pillow>=11,<13'], RUN_ROOT/'install_model.log')
run_logged([PYTHON, '-c',
            "import sys,torch,torchvision,transformers,peft; "
            "assert sys.version_info[:2]==(3,14), 'Python 3.14가 필요합니다'; "
            "assert torch.cuda.is_available(), 'CUDA GPU가 필요합니다'; "
            "assert torch.cuda.get_device_properties(0).total_memory/1024**3>=14, '14 GiB 이상 GPU가 필요합니다'; "
            "print(sys.version); print('GPU:',torch.cuda.get_device_name(0))"], RUN_ROOT/'verify_env.log')
print('환경 준비 완료:', PROJECT)
'''
    cells += [nbformat.v4.new_markdown_cell('## 1. Python 3.14와 GPU 환경 준비'), code(setup, 'runtime_setup')]
    cells.append(nbformat.v4.new_markdown_cell(
        '## 2. 프로젝트 구현 코드와 라벨 준비\n\n'
        '다음 셀들에는 실제 프로젝트 코드가 포함되어 있습니다. '
        'Colab의 Python 3.14 환경에서 실행할 수 있도록 내부 작업 폴더에 자동으로 저장합니다. '
        '사용자가 별도 `.py` 파일을 준비할 필요는 없습니다.'
    ))
    hashes = {}
    for name, title in SOURCES:
        raw = (root/name).read_text(encoding='utf-8-sig')
        hashes[name] = hashlib.sha256(raw.encode('utf-8')).hexdigest()
        cell = (
            f'# {title}\n'
            f'_source = {source_literal(raw)}\n'
            f'_path = PROJECT / {name!r}\n'
            '_path.parent.mkdir(parents=True, exist_ok=True)\n'
            "_path.write_text(_source, encoding='utf-8', newline='\\n')\n"
            f'print({name!r}, "준비 완료")'
        )
        cells.append(code(cell, 'embed_source'))
    labels = (root/'보행불편_라벨링.csv').read_bytes().decode('utf-8')
    evaluation = (root/'보행불편_3항목_평가명세.json').read_bytes().decode('utf-8')
    data_cell = (
        'import csv, hashlib, json, zipfile\n'
        f'LABELS_CSV = {labels!r}\n'
        f'EVALUATION_JSON = {evaluation!r}\n'
        "(PROJECT/'보행불편_라벨링.csv').write_bytes(LABELS_CSV.encode('utf-8'))\n"
        "(PROJECT/'보행불편_3항목_평가명세.json').write_bytes(EVALUATION_JSON.encode('utf-8'))\n"
        f'SOURCE_HASHES = {hashes!r}\n'
        'for name, expected in SOURCE_HASHES.items():\n'
        '    assert hashlib.sha256((PROJECT/name).read_bytes()).hexdigest() == expected, name\n'
        "print('코드 무결성과 라벨 준비 완료')"
    )
    cells.append(code(data_cell, 'embed_data'))
    upload = '''def prepare_sample_archive(sample_path):
    import csv, json, zipfile
    sample_path = Path(sample_path).resolve()
    with (PROJECT/'보행불편_라벨링.csv').open(encoding='utf-8-sig', newline='') as stream:
        rows = list(csv.DictReader(stream))
    evaluation = json.loads((PROJECT/'보행불편_3항목_평가명세.json').read_text(encoding='utf-8'))
    required = {'bbox/'+row['image_name'] for row in rows}
    required.update(row['source_member'] for row in evaluation['records'])
    with zipfile.ZipFile(sample_path) as archive:
        if not required.issubset(set(archive.namelist())):
            raise ValueError('AI Hub 인도보행 영상의 원본 sample.zip을 선택하세요. 소스코드 ZIP은 입력 데이터가 아닙니다.')
    run_logged([PYTHON, str(PROJECT/'scripts/prepare_three_field_images.py'),
                '--project-dir', str(PROJECT), '--sample-zip', str(sample_path)], RUN_ROOT/'prepare_data.log')
    print('학습 사진 50장과 평가 사진 10장 구성 완료')

from google.colab import files
print('AI Hub 원본 2019-01-004.인도보행영상_sample.zip 한 개를 선택하세요.')
uploaded = files.upload()
if len(uploaded) != 1:
    raise ValueError('AI Hub 원본 샘플 ZIP 한 개만 선택하세요.')
sample_name = next(iter(uploaded))
if Path(sample_name).name != sample_name or not sample_name.lower().endswith('.zip'):
    raise ValueError('ZIP 파일 이름을 확인하세요.')
sample_path = RUN_ROOT / 'uploaded_sample.zip'
sample_path.write_bytes(uploaded[sample_name])
del uploaded
prepare_sample_archive(sample_path)
'''
    cells += [nbformat.v4.new_markdown_cell('## 3. AI Hub 원본 샘플 ZIP 업로드'), code(upload, 'upload_sample')]
    train = '''# 기존 실험과 같은 4B / 3항목 / 50장 / 3 epoch 설정입니다.
COMMAND = [PYTHON, '-u', str(PROJECT/'scripts/train_vlm.py'),
           '--project-dir', str(PROJECT), '--output-dir', str(RESULT),
           '--cache-dir', '/content/pathway-submission-cache/huggingface',
           '--model-family', 'qwen3-4b', '--task', 'three-fields',
           '--evaluation-manifest', str(PROJECT/'보행불편_3항목_평가명세.json'),
           '--epochs', '3', '--accumulation', '5', '--learning-rate', '0.00005',
           '--max-new-tokens', '256']
os.environ['HF_HUB_DISABLE_TELEMETRY'] = '1'
run_logged(COMMAND, RUN_ROOT/'console.log')
metadata = json.loads((RESULT/'run_metadata.json').read_text(encoding='utf-8'))
assert metadata['status'] == 'complete' and metadata['task'] == 'three-fields'
assert metadata['training_images'] == 50 and metadata['held_out_images'] == 10
print((RESULT/'학습결과.md').read_text(encoding='utf-8'))
'''
    cells += [nbformat.v4.new_markdown_cell(
        '## 4. LoRA 학습과 학습 전후 설명 생성\n\n'
        '처음에는 공개 기반 모델을 다운로드합니다. 같은 사진과 질문에서 학습 전후 출력을 비교합니다. '
        '이 셀은 새 LoRA를 학습하며 기존 제출 기록을 그대로 재생하는 셀이 아닙니다.'
    ), code(train, 'train')]
    demo = '''from IPython.display import display, Image as DisplayImage

# 다른 평가 사진을 보려면 파일명만 바꿔서 이 셀을 다시 실행합니다.
IMAGE_NAME = 'MP_SEL_PN000644.jpg'
before = json.loads((RESULT/'before_predictions.json').read_text(encoding='utf-8'))
after = json.loads((RESULT/'after_predictions.json').read_text(encoding='utf-8'))
before_case = next(row for row in before if row['image_name']==IMAGE_NAME and row['split']=='held_out_source_group')
after_case = next(row for row in after if row['image_name']==IMAGE_NAME and row['split']=='held_out_source_group')
print('학습에 사용하지 않은 평가 사진:', IMAGE_NAME)
display(DisplayImage(filename=str(PROJECT/'data/evaluation'/IMAGE_NAME), width=720))
print('학습 전 설명:\\n'+before_case['prediction'])
print('\\n학습 후 설명:\\n'+after_case['prediction'])
print('\\n사진의 실제 관찰과 가능한 영향, 근거 없는 단정을 구분해 검토하세요. NLL은 설명 정확도가 아닙니다.')
'''
    cells += [nbformat.v4.new_markdown_cell('## 5. 사진과 실제 모델 출력 비교'), code(demo, 'demo')]
    download = '''RESULT_ZIP = RUN_ROOT / ('pathway_three_fields_'+RUN_ID+'.zip')
with zipfile.ZipFile(RESULT_ZIP, 'w', zipfile.ZIP_DEFLATED) as archive:
    for path in RESULT.rglob('*'):
        if path.is_file():
            archive.write(path, path.relative_to(RESULT))
    archive.write(RUN_ROOT/'console.log', 'console.log')
print('결과 ZIP:', RESULT_ZIP.name)
files.download(str(RESULT_ZIP))
'''
    cells += [nbformat.v4.new_markdown_cell(
        '## 6. 결과와 학습된 어댑터 다운로드\n\n'
        '결과 ZIP에 LoRA 어댑터, 학습 로그, 학습 전후 출력과 실험 조건을 보관합니다. '
        'AI Hub 사진과 공개 기반 모델 가중치는 결과 ZIP에 포함하지 않습니다.'
    ), code(download, 'download')]
    nb = nbformat.v4.new_notebook(cells=cells)
    nb.metadata = {
        'kernelspec': {'display_name':'Python 3', 'language':'python', 'name':'python3'},
        'language_info': {'name':'python'},
        'accelerator': 'GPU',
        'colab': {'name': NOTEBOOK, 'provenance': [], 'gpuType':'T4'},
    }
    nbformat.validate(nb)
    return nb


def build_notebook(root: Path):
    path = Path(root)/NOTEBOOK
    nbformat.write(make_notebook(root), path)
    return path


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project-dir', type=Path, default=Path(__file__).resolve().parents[1])
    args = parser.parse_args()
    print(build_notebook(args.project_dir))
