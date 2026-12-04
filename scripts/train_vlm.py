"""Qwen-VL의 언어 attention에 LoRA를 적용하는 50장 파일럿 학습.

학습 데이터를 전부 사용하므로 여기서 산출하는 NLL은 일반화 성능이 아닙니다.
원본 사진/라벨을 외부 추론 API, 실험 추적 서비스, 모델 허브에 전송하지 않습니다.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import random
import sys
import time

MODEL_ID = "Qwen/Qwen2-VL-2B-Instruct"
MODEL_REVISION = "1860c46f12b7449d0f5b426a7474ab715342bc65"
FIELDS = {
    "obstacle": "장애 요소", "surface_condition": "노면 상태", "location": "위치",
    "visual_evidence": "시각적 근거", "possible_impact": "가능한 영향", "limitation": "판단 한계",
}
PROMPT = (
    "보행로 사진을 보고 다음 항목을 한국어로 작성하세요.\n"
    "장애 요소, 노면 상태, 위치, 시각적 근거, 가능한 영향, 판단 한계.\n"
    "눈에 보이는 관찰과 가능한 영향을 구분하세요. 명확한 문제가 없거나 판단이 어려우면 "
    "그대로 설명하세요. 사진만으로 실제 폭, 법적 적합성, 안전 여부, 휠체어 통과 가능성을 단정하지 마세요."
)


def write_json(path: Path, value: object) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def read_rows(root: Path, expected: int) -> list[dict[str, str]]:
    with (root / "보행불편_라벨링.csv").open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != ["image_name", *FIELDS]:
            raise ValueError("CSV 열 또는 순서를 확인하세요.")
        rows = list(reader)
    if len(rows) != expected or len({r["image_name"] for r in rows}) != expected:
        raise ValueError(f"중복 없는 {expected}개 라벨이 필요합니다.")
    for row in rows:
        name = row["image_name"]
        if Path(name).name != name or "/" in name or "\\" in name:
            raise ValueError("이미지 파일명에 경로가 포함되어 있습니다.")
        if any(not row.get(key, "").strip() for key in FIELDS):
            raise ValueError(f"빈 라벨: {name}")
        if not (root / "data/selected" / name).is_file():
            raise FileNotFoundError(f"선정 사진이 없습니다: {name}")
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-dir", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/colab_run"))
    parser.add_argument("--cache-dir", type=Path, default=None, help="기존 Colab 모델 캐시 재사용 경로")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--accumulation", type=int, default=5)
    parser.add_argument("--learning-rate", type=float, default=None)
    parser.add_argument("--model-family", choices=["qwen2-2b", "qwen3-4b"], default="qwen2-2b")
    parser.add_argument("--task", choices=["six-fields", "three-fields"], default="six-fields")
    parser.add_argument("--evaluation-manifest", type=Path, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--expected-count", type=int, default=50)
    parser.add_argument("--smoke", action="store_true", help="2장·1회 업데이트만 검증; 본 학습 결과가 아님")
    parser.add_argument("--max-new-tokens", type=int, default=512)
    args = parser.parse_args()
    from compare_baselines import CANDIDATE_4B, SHORT_PROMPT, generate_fixed_greedy
    is_4b = args.model_family == "qwen3-4b"
    model_id, revision, class_name = CANDIDATE_4B if is_4b else (
        MODEL_ID, MODEL_REVISION, "Qwen2VLForConditionalGeneration")
    prompt_text = SHORT_PROMPT if is_4b else PROMPT
    output_fields = FIELDS
    if args.task == 'three-fields':
        from three_field_task import FIELDS as output_fields, PROMPT as prompt_text
        if not is_4b:
            raise ValueError('3항목 실험은 고정된 qwen3-4b 모델을 사용합니다.')
    elif args.evaluation_manifest:
        raise ValueError('별도 평가 명세는 3항목 실험에서 사용합니다.')
    max_image_pixels = 256 * (32 if is_4b else 28)**2
    if args.learning_rate is None:
        args.learning_rate = 5e-5 if is_4b else 2e-4
    if sys.version_info[:2] != (3, 14):
        raise RuntimeError("프로젝트 기준인 Python 3.14 환경에서 실행하세요.")
    if args.epochs < 1 or args.accumulation < 1:
        raise ValueError("epochs와 accumulation은 양수여야 합니다.")
    root = args.project_dir.resolve()
    out = args.output_dir.resolve()
    if out.exists() and any(out.iterdir()):
        raise FileExistsError("결과 폴더가 비어 있지 않습니다. 새 이름을 지정하세요.")
    out.mkdir(parents=True, exist_ok=True)
    cache = (args.cache_dir or root / "work/huggingface").resolve()
    os.environ["HF_HOME"] = str(cache)
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    import torch
    from PIL import Image
    from peft import LoraConfig, get_peft_model
    import transformers
    from transformers import AutoProcessor, GenerationConfig, set_seed

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU가 없습니다. Colab에서 런타임 유형을 GPU로 변경하세요.")
    memory_gb = torch.cuda.get_device_properties(0).total_memory / 1024**3
    if memory_gb < 14:
        raise RuntimeError(f"이 기본 설정은 14GiB 이상 GPU 메모리가 필요합니다. 현재 {memory_gb:.1f}GiB")
    set_seed(args.seed)
    torch.set_num_threads(2)
    all_rows = read_rows(root, args.expected_count)
    evaluation_rows, evaluation_document = [], None
    if args.task == 'three-fields':
        from three_field_task import convert_training_row, load_evaluation
        all_rows = [convert_training_row(row) for row in all_rows]
        if args.evaluation_manifest and not args.smoke:
            evaluation_rows, evaluation_document = load_evaluation(root, args.evaluation_manifest, all_rows)
    rows = all_rows[:2] if args.smoke else all_rows
    started = time.monotonic()
    processor = AutoProcessor.from_pretrained(
        model_id, revision=revision, cache_dir=str(cache / "hub"),
        use_fast=is_4b,
        min_pixels=max_image_pixels, max_pixels=max_image_pixels,
    )
    if is_4b:
        processor.image_processor.size = {"shortest_edge": max_image_pixels, "longest_edge": max_image_pixels}
    model = getattr(transformers, class_name).from_pretrained(
        model_id, revision=revision, cache_dir=str(cache / "hub"),
        dtype=torch.float16, attn_implementation="sdpa", low_cpu_mem_usage=True,
        device_map={"": "cuda"},
    )
    model.config.use_cache = False
    # 시각 인코더는 고정하고 언어부의 q_proj/v_proj만 LoRA로 업데이트합니다.
    targets = [name for name, _ in model.named_modules()
               if "visual" not in name and name.endswith(("q_proj", "v_proj"))]
    if not targets:
        raise RuntimeError("언어 attention의 학습 대상 모듈이 없습니다.")
    model = get_peft_model(model, LoraConfig(
        r=8, lora_alpha=16, lora_dropout=0.05, bias="none",
        task_type="CAUSAL_LM", target_modules=targets, revision=revision,
    ))
    if any(p.requires_grad for name, p in model.named_parameters() if "visual" in name):
        raise RuntimeError("시각 인코더가 고정되지 않았습니다.")
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    trainable, total = model.get_nb_trainable_parameters()
    print(f"GPU: {torch.cuda.get_device_name(0)}, {memory_gb:.1f}GiB", flush=True)
    print(f"사진 {len(rows)}장, 학습 파라미터 {trainable:,}/{total:,}", flush=True)

    def encode(row: dict[str, str], with_answer: bool, folder: str = 'selected') -> dict:
        messages = [{"role": "user", "content": [
            {"type": "image"}, {"type": "text", "text": prompt_text}]}]
        prompt = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        answer = "\n".join(f"{title}: {row[key]}" for key, title in output_fields.items())
        with Image.open(root / 'data' / folder / row["image_name"]) as opened:
            image = opened.convert("RGB")
            prefix = processor(text=[prompt], images=[image], return_tensors="pt")
            if not with_answer:
                return dict(prefix)
            messages.append({"role": "assistant", "content": [{"type": "text", "text": answer}]})
            full = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
            batch = processor(text=[full], images=[image], return_tensors="pt")
        prefix_len = prefix["input_ids"].shape[1]
        if not torch.equal(prefix["input_ids"], batch["input_ids"][:, :prefix_len]):
            raise RuntimeError("대화 접두부 토큰이 일치하지 않습니다. 정답 마스킹을 확인하세요.")
        if batch["input_ids"].shape[1] > 2048:
            raise ValueError("문장이 2048토큰을 초과했습니다. 정답을 자르지 않고 중단합니다.")
        labels = batch["input_ids"].clone()
        labels[:, :prefix_len] = -100
        if not (labels[:, 1:] != -100).any():
            raise RuntimeError("학습할 정답 토큰이 없습니다.")
        batch["labels"] = labels
        return dict(batch)

    # 전처리 결과는 CPU에 유지하고, 매번 한 장만 GPU에 올립니다.
    batches = [encode(row, True) for row in rows]
    def to_gpu(batch: dict) -> dict:
        return {key: value.to("cuda", dtype=torch.float16 if key == "pixel_values" else value.dtype)
                for key, value in batch.items()}

    @torch.inference_mode()
    def teacher_forced_nll() -> dict:
        model.eval()
        weighted_loss, tokens = 0.0, 0
        for batch in batches:
            count = int((batch["labels"][:, 1:] != -100).sum())
            loss = float(model(**to_gpu(batch)).loss)
            if not math.isfinite(loss):
                raise RuntimeError("NLL에 유한하지 않은 값이 있습니다.")
            weighted_loss += loss * count
            tokens += count
        return {"answer_token_nll": weighted_loss / tokens, "answer_tokens": tokens,
                "images": len(batches), "scope": "training_images_teacher_forced_not_test"}

    @torch.inference_mode()
    def generations() -> list[dict]:
        model.eval()
        result = []
        indices = [0] if args.smoke else [0, 8, 14]
        cases = [(rows[i], 'selected', 'training_example') for i in indices]
        cases += [(row, 'evaluation', 'held_out_source_group') for row in evaluation_rows]
        for row, folder, split in cases:
            inputs = to_gpu(encode(row, False, folder))
            config = GenerationConfig(
                do_sample=False, num_beams=1, max_new_tokens=args.max_new_tokens, use_cache=True,
                repetition_penalty=1.0, no_repeat_ngram_size=0,
                eos_token_id=model.generation_config.eos_token_id, pad_token_id=processor.tokenizer.pad_token_id,
            )
            if is_4b:
                model.get_base_model().model.rope_deltas = None
            generated, effective = generate_fixed_greedy(model, inputs, config)
            text = processor.batch_decode(generated[:, inputs["input_ids"].shape[1]:],
                                          skip_special_tokens=True)[0]
            result.append({"image_name": row["image_name"], "prediction": text,
                           "effective_generation": effective,
                           "reference": {key: row[key] for key in output_fields},
                           "split": split,
                           "scope": "학습 예시" if split == 'training_example' else '학습에 사용하지 않은 별도 원본 그룹',
                           "generated_tokens": int(generated.shape[1] - inputs['input_ids'].shape[1])})
            print(f"[{split}] {row['image_name']}\n{text}\n", flush=True)
        return result

    metadata = {
        "status": "running", "model": model_id, "revision": revision,
        "python": sys.version.split()[0],
        "packages": {name: importlib.metadata.version(name) for name in
                     ["torch", "torchvision", "transformers", "peft", "accelerate", "Pillow"]},
        "gpu": torch.cuda.get_device_name(0), "gpu_memory_gib": memory_gb,
        "training_images": len(rows), "held_out_images": len(evaluation_rows), "smoke_test": args.smoke,
        "seed": args.seed, "epochs": 1 if args.smoke else args.epochs,
        "batch_size": 1, "gradient_accumulation": 2 if args.smoke else args.accumulation,
        "learning_rate": args.learning_rate, "lora_rank": 8, "lora_alpha": 16,
        "trainable_parameters": trainable, "total_parameters": total,
        "prompt_version": ('ko-three-fields-v1' if args.task == 'three-fields' else
                           'ko-six-fields-v2' if is_4b else 'ko-six-fields-v1'), "prompt": prompt_text,
        "task": args.task,
        "generation_protocol": "fixed-greedy-v3-reference-compatible",
        "processor": type(processor.image_processor).__name__,
        "max_image_pixels": max_image_pixels, "max_sequence_tokens": 2048,
        "sequence_lengths": [int(batch["input_ids"].shape[1]) for batch in batches],
        "csv_sha256": hashlib.sha256((root / "보행불편_라벨링.csv").read_bytes()).hexdigest(),
        "images_sha256": {r["image_name"]: hashlib.sha256(
            (root / "data/selected" / r["image_name"]).read_bytes()).hexdigest() for r in rows},
        "limitations": ["50장 전체를 학습에 사용: 정확도/일반화 성능을 산출하지 않음",
                        "장면 그룹 미검수; 독립 평가 전에 장면/원본 시퀀스 단위 분리 필요",
                        "일부 라벨은 AI 초안이며 추가 검수 필요", "실측 폭/법적 적합성/안전 단정 불가"],
    }
    if evaluation_document:
        metadata['evaluation_protocol'] = evaluation_document
        metadata['evaluation_manifest_sha256'] = hashlib.sha256(args.evaluation_manifest.read_bytes()).hexdigest()
        metadata['limitations'] = [
            '학습 NLL은 학습 50장의 정답 토큰 손실이며 설명 정확도가 아님',
            '평가 사진은 별도 원본 그룹의 소규모 표본으로 전체 도로 환경을 대표하지 않음',
            '평가 정답은 에이전트 육안 검토 초안이며 사용자 최종 검수 필요',
            '평가 출력은 프롬프트/epoch 선택에 사용하지 않고 고정 조건으로 한 번 비교',
        ]
    if args.task == 'three-fields':
        write_json(out/'training_targets.json', [
            {'image_name': row['image_name'], **{k: row[k] for k in output_fields}} for row in rows])
    write_json(out / "run_metadata.json", metadata)
    before = teacher_forced_nll()
    write_json(out / "before_nll.json", before)
    print('학습 전 생성 시작', flush=True)
    write_json(out / "before_predictions.json", generations())
    print(f"학습 전 정답 토큰 NLL: {before['answer_token_nll']:.4f}", flush=True)
    epochs = metadata["epochs"]
    accum = metadata["gradient_accumulation"]
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                                  lr=args.learning_rate, weight_decay=0.01)
    scaler = torch.amp.GradScaler("cuda", init_scale=128.0)
    steps_per_epoch = math.ceil(len(batches) / accum)
    total_steps = steps_per_epoch * epochs
    optimizer_step = 0
    log_path = out / "training_log.csv"
    with log_path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["epoch", "optimizer_step", "sample_count",
                                                    "mean_training_loss", "learning_rate", "elapsed_seconds"])
        writer.writeheader()
        for epoch in range(1, epochs + 1):
            model.train()
            order = list(range(len(batches)))
            random.Random(args.seed + epoch).shuffle(order)
            for offset in range(0, len(order), accum):
                indices = order[offset:offset + accum]
                optimizer.zero_grad(set_to_none=True)
                losses = []
                # 마지막 묶음이 짧아도 실제 사진 수로 나눕니다.
                for index in indices:
                    with torch.autocast("cuda", dtype=torch.float16):
                        loss = model(**to_gpu(batches[index])).loss
                    if not torch.isfinite(loss):
                        raise RuntimeError("학습 손실이 유한하지 않아 중단합니다.")
                    losses.append(float(loss.detach()))
                    scaler.scale(loss / len(indices)).backward()
                scaler.unscale_(optimizer)
                norm = torch.nn.utils.clip_grad_norm_(
                    [p for p in model.parameters() if p.requires_grad], 1.0)
                if not torch.isfinite(norm):
                    raise RuntimeError("기울기 overflow: 체크포인트를 완료로 표시하지 않습니다.")
                optimizer_step += 1
                warmup = max(1, math.ceil(total_steps * 0.1))
                factor = min(optimizer_step / warmup,
                             (total_steps - optimizer_step + 1) / max(1, total_steps - warmup))
                for group in optimizer.param_groups:
                    group["lr"] = args.learning_rate * factor
                scaler.step(optimizer)
                scaler.update()
                record = {"epoch": epoch, "optimizer_step": optimizer_step,
                          "sample_count": len(indices), "mean_training_loss": sum(losses) / len(losses),
                          "learning_rate": optimizer.param_groups[0]["lr"],
                          "elapsed_seconds": round(time.monotonic() - started, 1)}
                writer.writerow(record)
                stream.flush()
                print(json.dumps(record, ensure_ascii=False), flush=True)
            model.save_pretrained(out / f"adapter_epoch_{epoch}")
    model.save_pretrained(out / "adapter")
    processor.save_pretrained(out / "adapter")
    after = teacher_forced_nll()
    write_json(out / "after_nll.json", after)
    print('학습 후 생성 시작', flush=True)
    write_json(out / "after_predictions.json", generations())
    metadata.update(status="complete", optimizer_steps=optimizer_step,
                    elapsed_seconds=round(time.monotonic() - started, 1),
                    peak_gpu_allocated_gib=torch.cuda.max_memory_allocated() / 1024**3,
                    before_nll=before["answer_token_nll"], after_nll=after["answer_token_nll"])
    write_json(out / "run_metadata.json", metadata)
    report = ("# 50장 VLM 파일럿 학습 결과\n\n"
              f"- 모델: {model_id}\n- 사진: {len(rows)}장, epoch: {epochs}\n"
              f"- 학습 전 정답 토큰 NLL: {metadata['before_nll']:.4f}\n"
              f"- 학습 후 정답 토큰 NLL: {metadata['after_nll']:.4f}\n"
              f"- 소요 시간: {metadata['elapsed_seconds']:.1f}초\n\n"
              "NLL은 학습에 사용한 사진과 정답을 입력해 측정한 값입니다. 낮아져도 처음 보는 사진의 "
              "성능이 검증된 것은 아닙니다. before/after_predictions.json 역시 학습 사진의 예시입니다. "
              "시각적 근거의 정확성·영향 설명의 타당성·근거 없는 단정은 사람이 별도로 검토해야 합니다.\n")
    if args.task == 'three-fields':
        report = report.replace('# 50장 VLM 파일럿 학습 결과', '# 3개 항목 VLM 파일럿 학습 결과')
        report += (f"\n별도 원본 그룹 평가 사진: {len(evaluation_rows)}장. 출력 JSON의 split으로 "
                   '학습 예시와 평가 예시를 구분합니다. 정량적 설명 정확도는 별도 육안 검토가 필요합니다.\n')
    if args.smoke:
        report = "# 2장 실행 점검 결과 — 50장 학습 아님\n\n" + report.split("\n\n", 1)[1]
    (out / "학습결과.md").write_text(report, encoding="utf-8")
    print(report, flush=True)


if __name__ == "__main__":
    main()
