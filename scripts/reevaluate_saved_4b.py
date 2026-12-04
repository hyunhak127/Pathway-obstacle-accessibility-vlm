"""학습은 하지 않고 저장된 4B 어댑터를 정답과 양립하는 생성 설정으로 다시 확인합니다."""
import argparse
from contextlib import nullcontext
import hashlib
import json
import os
from pathlib import Path
import sys


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--project-dir', type=Path, required=True)
    p.add_argument('--run-dir', type=Path, required=True)
    p.add_argument('--cache-dir', type=Path, required=True)
    p.add_argument('--output-dir', type=Path, required=True)
    a = p.parse_args()
    if sys.version_info[:2] != (3, 14):
        raise RuntimeError('학습과 같은 Python 3.14 환경이 필요합니다.')
    a.output_dir.mkdir(parents=True, exist_ok=False)
    meta = json.loads((a.run_dir/'run_metadata.json').read_text('utf-8'))
    assert meta['model'] == 'Qwen/Qwen3-VL-4B-Instruct' and meta['status'] == 'complete'
    os.environ.update(HF_HOME=str(a.cache_dir), HF_HUB_OFFLINE='1', HF_HUB_DISABLE_TELEMETRY='1')
    import torch
    from PIL import Image
    from peft import PeftModel
    from transformers import AutoProcessor, GenerationConfig, Qwen3VLForConditionalGeneration
    if not torch.cuda.is_available():
        raise RuntimeError('GPU 런타임이 필요합니다.')
    torch.set_num_threads(2)
    adapter = a.run_dir/'adapter'
    digest = hashlib.sha256((adapter/'adapter_model.safetensors').read_bytes()).hexdigest()
    processor = AutoProcessor.from_pretrained(str(adapter), local_files_only=True, use_fast=True,
                                             min_pixels=262144, max_pixels=262144)
    processor.image_processor.size = {'shortest_edge':262144, 'longest_edge':262144}
    base = Qwen3VLForConditionalGeneration.from_pretrained(
        meta['model'], revision=meta['revision'], cache_dir=str(a.cache_dir/'hub'),
        local_files_only=True, dtype=torch.float16, device_map={'':'cuda'}, attn_implementation='sdpa')
    model = PeftModel.from_pretrained(base, str(adapter), is_trainable=False).eval()
    prior = {stage:json.loads((a.run_dir/f'{stage}_predictions.json').read_text('utf-8')) for stage in ['before','after']}
    result = {'status':'running', 'training_performed':False, 'held_out_images':0,
              'model':meta['model'], 'revision':meta['revision'], 'adapter_sha256':digest,
              'generation_protocol':'fixed-greedy-v3-reference-compatible', 'records':[],
              'scope':'학습 사진 3장의 생성 제약 수정 전후 진단; 독립 성능 평가 아님'}
    def save():
        (a.output_dir/'reference_compatible_decode.json').write_text(json.dumps(result, ensure_ascii=False, indent=2), 'utf-8')
    save()
    with torch.inference_mode():
        for stage in ['before','after']:
            with (model.disable_adapter() if stage == 'before' else nullcontext()):
                for previous in prior[stage]:
                    name = previous['image_name']
                    path = a.project_dir/'data/selected'/name
                    if hashlib.sha256(path.read_bytes()).hexdigest() != meta['images_sha256'][name]:
                        raise ValueError(f'학습 당시와 다른 사진입니다: {name}')
                    text = processor.apply_chat_template([{'role':'user','content':[
                        {'type':'image'},{'type':'text','text':meta['prompt']}]}], tokenize=False, add_generation_prompt=True)
                    with Image.open(path) as opened:
                        inputs = processor(text=[text], images=[opened.convert('RGB')], return_tensors='pt')
                    inputs = {k:v.to('cuda', dtype=torch.float16 if k=='pixel_values' else v.dtype) for k,v in inputs.items()}
                    cfg = GenerationConfig(do_sample=False, num_beams=1, max_new_tokens=512, use_cache=True,
                                           repetition_penalty=1.0, no_repeat_ngram_size=0,
                                           eos_token_id=base.generation_config.eos_token_id, pad_token_id=processor.tokenizer.pad_token_id)
                    effective, _ = model._prepare_generation_config(cfg, use_model_defaults=False, do_sample=False, num_beams=1)
                    assert not effective.do_sample and effective.no_repeat_ngram_size==0 and effective.repetition_penalty==1.0
                    base.model.rope_deltas = None
                    generated = model.generate(**inputs, generation_config=effective, use_model_defaults=False,
                                               do_sample=False, num_beams=1)
                    ids = generated[0,inputs['input_ids'].shape[1]:].tolist()
                    record = {'stage':stage, 'image_name':name, 'prediction':processor.tokenizer.decode(ids,skip_special_tokens=True),
                              'prior_constrained_prediction':previous['prediction'], 'reference':previous['reference'],
                              'generated_tokens':len(ids), 'effective_generation':{
                                  'do_sample':effective.do_sample,'use_model_defaults':False,'num_beams':effective.num_beams,
                                  'no_repeat_ngram_size':effective.no_repeat_ngram_size,'repetition_penalty':effective.repetition_penalty}}
                    result['records'].append(record)
                    save()
                    print(f"\n[{stage}] {name}\n{record['prediction']}",flush=True)
    assert hashlib.sha256((adapter/'adapter_model.safetensors').read_bytes()).hexdigest()==digest
    result['status']='complete'
    save()
    print('완료: 기존 가중치 변경 없음, 재학습 없음',flush=True)


if __name__=='__main__':
    main()
