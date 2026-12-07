"""3항목 Colab 실행 자료를 만듭니다. 사진/가중치는 Git에 추가하지 않습니다."""
import argparse
import hashlib
import json
from pathlib import Path
import zipfile
import nbformat

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--project-dir',type=Path,default=Path(__file__).resolve().parents[1])
    a=p.parse_args()
    root=a.project_dir.resolve()
    output=root/'outputs'
    output.mkdir(exist_ok=True)
    payload={name:(root/name).read_bytes() for name in [
        'scripts/train_vlm.py','scripts/compare_baselines.py','scripts/three_field_task.py',
        '보행불편_3항목_평가명세.json']}
    code_bundle=output/'pathway_three_field_code.zip'
    with zipfile.ZipFile(code_bundle,'w',zipfile.ZIP_DEFLATED) as z:
        for name,raw in payload.items(): z.writestr(name,raw)
        z.writestr('manifest.json',json.dumps({'files':{n:hashlib.sha256(v).hexdigest() for n,v in payload.items()}}))
    image_bundle=output/'pathway_three_field_images.zip'
    images_sha=hashlib.sha256(image_bundle.read_bytes()).hexdigest()
    code_sha=hashlib.sha256(code_bundle.read_bytes()).hexdigest()
    cell='''# 관찰·가능한 불편·판단 한계: 학습 50장 / 별도 원본 그룹 평가 10장
from pathlib import Path
from datetime import datetime, timezone
import hashlib, json, zipfile, subprocess, os
THREE_ID=datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S_%f')
THREE_PROJECT=Path('/content/pathway-three-fields')/THREE_ID/'project'
THREE_RESULT=THREE_PROJECT.parent/'results'
THREE_PROJECT.mkdir(parents=True)
def restore_verified(filename, expected_sha):
    raw=(Path('/content')/filename).read_bytes()
    assert hashlib.sha256(raw).hexdigest()==expected_sha, 'ZIP 전송 완료/무결성을 확인하세요.'
    with zipfile.ZipFile(Path('/content')/filename) as archive:
        manifest=json.loads(archive.read('manifest.json'))
        assert len(archive.namelist())==len(set(archive.namelist()))
        assert set(archive.namelist())==set(manifest['files'])|{'manifest.json'}
        for name,digest in manifest['files'].items():
            target=(THREE_PROJECT/name).resolve()
            assert target.is_relative_to(THREE_PROJECT.resolve())
            assert archive.getinfo(name).file_size<30*1024**2
            data=archive.read(name)
            assert hashlib.sha256(data).hexdigest()==digest
            target.parent.mkdir(parents=True,exist_ok=True)
            target.write_bytes(data)
restore_verified('pathway_three_field_images.zip','IMAGES_SHA')
restore_verified('pathway_three_field_code.zip','CODE_SHA')
PYTHON='/content/pathway-4b-env/bin/python'
assert Path(PYTHON).is_file(), 'Python 3.14 GPU 환경을 먼저 준비하세요.'
THREE_PROJECT.parent.joinpath('console.log').touch()
command=[PYTHON,'-u',str(THREE_PROJECT/'scripts/train_vlm.py'),
         '--project-dir',str(THREE_PROJECT),'--output-dir',str(THREE_RESULT),
         '--cache-dir','/content/pathway-project/work/huggingface',
         '--model-family','qwen3-4b','--task','three-fields',
         '--evaluation-manifest',str(THREE_PROJECT/'보행불편_3항목_평가명세.json'),
         '--epochs','3','--accumulation','5','--learning-rate','0.00005','--max-new-tokens','256']
os.environ['HF_HUB_DISABLE_TELEMETRY']='1'
print('기존 어댑터를 이어 학습하지 않고, 같은 4B 기반 모델에서 3항목 LoRA를 새로 학습합니다.',flush=True)
with (THREE_PROJECT.parent/'console.log').open('w',encoding='utf-8') as log:
    with subprocess.Popen(command,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,
                          text=True,encoding='utf-8',errors='replace',bufsize=1) as process:
        for line in process.stdout:
            print(line,end='',flush=True)
            log.write(line)
            log.flush()
        THREE_EXIT=process.wait()
print('종료 코드:',THREE_EXIT,flush=True)
THREE_ZIP=Path('/content')/('pathway_three_fields_'+THREE_ID+'.zip')
with zipfile.ZipFile(THREE_ZIP,'w',zipfile.ZIP_DEFLATED) as archive:
    for path in THREE_RESULT.rglob('*'):
        if path.is_file(): archive.write(path,path.relative_to(THREE_RESULT))
    archive.write(THREE_PROJECT.parent/'console.log','console.log')
assert THREE_EXIT==0, 'console.log를 확인하세요.'
print('결과 ZIP:',THREE_ZIP.name,flush=True)
print((THREE_RESULT/'학습결과.md').read_text(encoding='utf-8'))
'''.replace('IMAGES_SHA',images_sha).replace('CODE_SHA',code_sha)
    compile(cell,'<three-fields-colab>','exec')
    (output/'Colab_3항목_학습실행셀.txt').write_text(cell,encoding='utf-8')
    nb=nbformat.v4.new_notebook(cells=[nbformat.v4.new_markdown_cell(
        '# 보행 불편 설명 VLM 3개 항목 실험\n\n'
        '**이번 발표의 현재 실험을 실행하는 시작 노트북입니다.** '
        '아래 코드는 `scripts/train_vlm.py`를 4B/3항목 옵션으로 호출해 '
        'LoRA 학습과 학습 전후 사진 설명 생성을 실행합니다. '
        '제출본의 준비 순서는 `00_먼저읽어주세요.txt`에 정리했습니다.\n\n'
        'Qwen3-VL-4B-Instruct를 고정하고 관찰·가능한 불편·판단 한계를 학습합니다. '
        '학습 50장과 별도 원본 그룹 평가 10장을 사용합니다. '
        '이 노트북은 기존 Colab의 Python 3.14 GPU 환경을 재사용합니다.\n\n'
        '왼쪽 파일 창에 `pathway_three_field_images.zip`과 `pathway_three_field_code.zip`을 '
        '업로드한 뒤 실행하세요. 사진과 모델 가중치는 비공개 런타임에만 둡니다.'),
        nbformat.v4.new_code_cell(cell),
        nbformat.v4.new_code_cell("# 결과만 다운로드합니다.\nfrom google.colab import files\nfiles.download(str(THREE_ZIP))")])
    nb.metadata={'kernelspec':{'display_name':'Python 3.14','language':'python','name':'python3'},
                 'language_info':{'name':'python','version':'3.14.0'}}
    nbformat.write(nb,root/'보행불편_VLM_3항목학습.ipynb')
    print(json.dumps({'code_bytes':code_bundle.stat().st_size,'code_sha256':code_sha,'images_sha256':images_sha}))

if __name__=='__main__': main()
