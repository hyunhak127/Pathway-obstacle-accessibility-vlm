"""3항목 실험의 형식 통계와 육안 검토용 자료를 만듭니다. 의미 정확도를 자동 채점하지 않습니다."""
import argparse
import json
from pathlib import Path
import re

HEADINGS=['관찰','가능한 불편','판단 한계']
def format_complete(text):
    lines=[line.strip().replace('**','') for line in text.splitlines() if line.strip()]
    if len(lines)!=3:
        return False
    return all(re.fullmatch(re.escape(heading)+r'\s*:\s*\S.*',line) is not None
               for heading,line in zip(HEADINGS,lines))

def summarize(run):
    meta=json.loads((run/'run_metadata.json').read_text(encoding='utf-8'))
    if meta['status']!='complete' or meta.get('task')!='three-fields':
        raise ValueError('완료된 3항목 실험 결과가 필요합니다.')
    stages={stage:json.loads((run/f'{stage}_predictions.json').read_text(encoding='utf-8'))
            for stage in ['before','after']}
    held={stage:[r for r in rows if r['split']=='held_out_source_group'] for stage,rows in stages.items()}
    expected={r['image_name'] for r in meta['evaluation_protocol']['records']}
    for stage,rows in held.items():
        if len(rows)!=len(expected) or {r['image_name'] for r in rows}!=expected:
            raise ValueError(f'{stage}: 평가 사진이 누락 또는 중복됐습니다.')
    stats={stage:{'evaluated_images':len(rows),'three_line_format':sum(format_complete(r['prediction']) for r in rows),
                  'at_token_limit':sum(r['generated_tokens']>=r['effective_generation']['max_new_tokens'] for r in rows)}
           for stage,rows in held.items()}
    review=[]
    for before,after in zip(held['before'],held['after']):
        if before['image_name']!=after['image_name']:
            raise ValueError('평가 순서가 다릅니다.')
        review.append({'image_name':before['image_name'],'reference':before['reference'],
                       'before':before['prediction'],'after':after['prediction'],
                       'observation_before':None,'observation_after':None,
                       'impact_before':None,'impact_after':None,
                       'unsupported_before':None,'unsupported_after':None,'notes':''})
    (run/'format_summary.json').write_text(json.dumps(stats,ensure_ascii=False,indent=2),encoding='utf-8')
    review_path=run/'manual_review.json'
    if not review_path.exists():
        review_path.write_text(json.dumps({'review_status':'pending','reviewer':None,'records':review},ensure_ascii=False,indent=2),encoding='utf-8')
    return stats

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('run_dir',type=Path)
    a=p.parse_args()
    print(json.dumps(summarize(a.run_dir),ensure_ascii=False,indent=2))
