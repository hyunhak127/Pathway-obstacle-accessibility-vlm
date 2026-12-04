"""AI Hub 샘플과 기존 CSV에서 학습 50장/평가 10장 전용 업로드 ZIP을 만듭니다."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import zipfile

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--project-dir',type=Path,default=Path(__file__).resolve().parents[1])
    p.add_argument('--sample-zip',type=Path)
    a=p.parse_args()
    root=a.project_dir.resolve()
    source=a.sample_zip
    if source is None:
        candidates=list((root/'data/sample').glob('*.zip'))
        if len(candidates)!=1:
            raise ValueError('AI Hub 샘플 ZIP 하나를 data/sample에 두거나 --sample-zip으로 지정하세요.')
        source=candidates[0]
    with (root/'보행불편_라벨링.csv').open(encoding='utf-8-sig',newline='') as stream:
        rows=list(csv.DictReader(stream))
    evaluation=json.loads((root/'보행불편_3항목_평가명세.json').read_text(encoding='utf-8'))
    if len(rows)!=50 or len({r['image_name'] for r in rows})!=50:
        raise ValueError('중복 없는 학습 라벨 50개가 필요합니다.')
    requests=[('bbox/'+r['image_name'],'data/selected/'+r['image_name'],None) for r in rows]
    requests += [(r['source_member'],'data/evaluation/'+r['image_name'],r['sha256']) for r in evaluation['records']]
    payload={}
    with zipfile.ZipFile(source) as archive:
        for member,destination,expected in requests:
            target=(root/destination).resolve()
            if not target.is_relative_to(root) or not member.lower().endswith('.jpg'):
                raise ValueError('잘못된 이미지 경로입니다.')
            if archive.getinfo(member).file_size>10*1024**2:
                raise ValueError('예상보다 큰 이미지입니다.')
            raw=archive.read(member)
            if expected and hashlib.sha256(raw).hexdigest()!=expected:
                raise ValueError('평가 명세와 다른 원본 사진입니다.')
            if target.exists() and target.read_bytes()!=raw:
                raise FileExistsError('수정된 로컬 이미지는 덮어쓰지 않습니다.')
            payload[destination]=raw
    for name,raw in payload.items():
        target=root/name
        target.parent.mkdir(parents=True,exist_ok=True)
        if not target.exists(): target.write_bytes(raw)
    payload['보행불편_라벨링.csv']=(root/'보행불편_라벨링.csv').read_bytes()
    manifest={'training_images':50,'evaluation_images':len(evaluation['records']),
              'files':{n:hashlib.sha256(v).hexdigest() for n,v in payload.items()}}
    output=root/'outputs/pathway_three_field_images.zip'
    output.parent.mkdir(parents=True,exist_ok=True)
    with zipfile.ZipFile(output,'w',zipfile.ZIP_DEFLATED) as archive:
        for name,raw in payload.items(): archive.writestr(name,raw)
        archive.writestr('manifest.json',json.dumps(manifest,ensure_ascii=False))
    print(json.dumps({'file':output.name,'bytes':output.stat().st_size,
                      'sha256':hashlib.sha256(output.read_bytes()).hexdigest()}))

if __name__=='__main__': main()
