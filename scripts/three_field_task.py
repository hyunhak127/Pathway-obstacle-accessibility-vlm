"""원본 6항목 라벨을 보존하고 3항목 학습과 미학습 사진 평가를 구성합니다."""
import hashlib
import json
from pathlib import Path

FIELDS = {'observation': '관찰', 'possible_impact': '가능한 불편', 'limitation': '판단 한계'}
PROMPT = (
    '사진을 보고 한국어로 다음 세 줄만 짧게 작성하세요.\n'
    '관찰: 실제로 보이는 주요 물체와 위치를 한 문장으로 설명하세요.\n'
    '가능한 불편: 관찰한 내용에 근거한 통행 영향을 한 문장으로 쓰세요. '
    '뚜렷한 방해가 보이지 않으면 그렇게 쓰세요.\n'
    '판단 한계: 이 사진만으로 확인할 수 없는 사항을 한 문장으로 쓰세요.\n'
    '없는 물건을 추가하거나 물체의 용도, 차량의 움직임, 실제 폭, 안전, '
    '법적 적합성, 휠체어 통과 여부를 단정하지 마세요.'
)

def convert_training_row(row):
    return {**row, 'observation': row['visual_evidence'].strip()}

def load_evaluation(root: Path, path: Path, training_rows):
    document = json.loads(path.read_text(encoding='utf-8'))
    if not document.get('scene_review_completed'):
        raise ValueError('학습/평가 장면 대조가 필요합니다.')
    training_groups = set(document['training_source_groups'])
    if training_groups & set(document['evaluation_source_groups']):
        raise ValueError('학습과 평가의 원본 시퀀스 그룹이 겹칩니다.')
    train_names = {r['image_name'] for r in training_rows}
    train_hashes = {hashlib.sha256((root/'data/selected'/n).read_bytes()).hexdigest() for n in train_names}
    rows, names, hashes = [], set(), set()
    for row in document['records']:
        name = row['image_name']
        if Path(name).name != name or '/' in name or '\\' in name or name in train_names or name in names:
            raise ValueError('중복 또는 잘못된 평가 사진 이름입니다.')
        if row['source_group'] not in document['evaluation_source_groups']:
            raise ValueError('평가 원본 그룹이 명세와 다릅니다.')
        raw = (root/'data/evaluation'/name).read_bytes()
        digest = hashlib.sha256(raw).hexdigest()
        if digest != row['sha256'] or digest in train_hashes or digest in hashes:
            raise ValueError('평가 사진 무결성 오류 또는 학습 사진 중복입니다.')
        if any(not str(row.get(k,'')).strip() for k in FIELDS):
            raise ValueError('빈 평가 정답이 있습니다.')
        names.add(name)
        hashes.add(digest)
        rows.append(row)
    if len(rows) != document['evaluation_images'] or not rows:
        raise ValueError('평가 사진 수가 명세와 다릅니다.')
    return rows, document
