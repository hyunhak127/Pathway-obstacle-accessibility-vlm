"""기존 어댑터로 이미지 입력·질문·반복 억제 조건을 진단합니다. 학습하지 않습니다."""
from __future__ import annotations

import argparse
from collections import Counter
from contextlib import nullcontext
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import sys
import time

IMAGES = ["MP_SEL_B027453.jpg", "MP_SEL_B027484.jpg", "MP_SEL_B027514.jpg"]


def generation_options(mode: str, limit: int) -> dict:
    """동일 질문에서 생성 조건 하나만 바꿔 비교할 수 있도록 명시합니다."""
    options = {"do_sample": False, "num_beams": 1, "max_new_tokens": limit, "use_cache": True}
    if mode == "repeat_control":
        options.update(repetition_penalty=1.1, no_repeat_ngram_size=6)
    elif mode != "original":
        raise ValueError(f"알 수 없는 생성 모드: {mode}")
    return options


def check_visual_batch(batch: dict, image_token_id: int, merge_size: int) -> dict:
    import torch
    for key in ("pixel_values", "image_grid_thw", "input_ids"):
        if key not in batch:
            raise ValueError(f"이미지 입력 누락: {key}")
    count = int((batch["input_ids"] == image_token_id).sum())
    expected = int(batch["image_grid_thw"].prod(-1).sum()) // merge_size**2
    if count <= 0 or count != expected:
        raise ValueError("이미지 토큰과 픽셀 패치 수가 일치하지 않습니다.")
    pixels = batch["pixel_values"]
    if not bool(torch.isfinite(pixels).all()) or float(pixels.float().std()) == 0:
        raise ValueError("이미지 픽셀 값이 유한하지 않거나 일정합니다.")
    return {"image_tokens": count, "grid": batch["image_grid_thw"].tolist(),
            "pixel_shape": list(pixels.shape), "pixel_mean": float(pixels.float().mean()),
            "pixel_std": float(pixels.float().std())}


def token_repetition(ids: list[int], n: int = 8) -> dict:
    grams = [tuple(ids[i:i+n]) for i in range(max(0, len(ids)-n+1))]
    counts = Counter(grams)
    return {"ngram_size": n, "max_ngram_count": max(counts.values(), default=0),
            "duplicate_ngram_fraction": 1-len(counts)/len(grams) if grams else 0.0}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-dir", required=True, type=Path)
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()
    if sys.version_info[:2] != (3, 14):
        raise RuntimeError("학습과 같은 Python 3.14에서 실행하세요.")
    project, run, output = args.project_dir.resolve(), args.run_dir.resolve(), args.output_dir.resolve()
    if output.exists() and any(output.iterdir()):
        raise FileExistsError("기존 진단을 덮어쓰지 않습니다. 새 폴더를 지정하세요.")
    output.mkdir(parents=True, exist_ok=True)
    meta = json.loads((run / "run_metadata.json").read_text("utf-8"))
    if meta["status"] != "complete" or meta["training_images"] != 50:
        raise ValueError("완료된 50장 학습 결과가 필요합니다.")
    if hashlib.sha256((project / "보행불편_라벨링.csv").read_bytes()).hexdigest() != meta["csv_sha256"]:
        raise ValueError("학습 당시 CSV와 다릅니다. 파일을 확인하세요.")
    for name in IMAGES:
        if hashlib.sha256((project / "data/selected" / name).read_bytes()).hexdigest() != meta["images_sha256"][name]:
            raise ValueError(f"학습 때와 이미지가 다릅니다: {name}")
    cache = project / "work/huggingface"
    os.environ.update(HF_HOME=str(cache), HF_HUB_DISABLE_TELEMETRY="1", TOKENIZERS_PARALLELISM="false",
                      HF_HUB_OFFLINE="1")
    import torch
    from PIL import Image
    from peft import PeftModel
    from transformers import AutoProcessor, GenerationConfig, Qwen2VLForConditionalGeneration

    if not torch.cuda.is_available():
        raise RuntimeError("Colab GPU 런타임을 사용하세요.")
    torch.set_num_threads(2)
    torch.manual_seed(meta["seed"])
    saved_processor = json.loads((run / "adapter/preprocessor_config.json").read_text("utf-8"))
    # 학습 때 사용한 실제 fast/slow 처리기를 유지합니다. 조건을 몰래 바꾸지 않습니다.
    use_fast = saved_processor["image_processor_type"].endswith("Fast")
    processor = AutoProcessor.from_pretrained(
        str(run / "adapter"), local_files_only=True, use_fast=use_fast,
        min_pixels=meta["max_image_pixels"], max_pixels=meta["max_image_pixels"],
    )
    try:
        base, loading_info = Qwen2VLForConditionalGeneration.from_pretrained(
            meta["model"], revision=meta["revision"], cache_dir=str(cache / "hub"),
            local_files_only=True, dtype=torch.float16, attn_implementation="sdpa", output_loading_info=True,
        )
        base = base.to("cuda").eval()
    except OSError as exc:
        raise RuntimeError("현재 런타임에서 학습한 기본 모델 캐시가 없습니다. 기존 학습 런타임에서 실행하세요.") from exc
    calls = []

    def visual_hook(_module, _inputs, result):
        features = result[0] if isinstance(result, tuple) else result
        calls.append({"shape": list(features.shape), "finite": bool(torch.isfinite(features).all()),
                      "std": float(features.float().std())})

    handle = base.model.visual.register_forward_hook(visual_hook)

    def prepare(name: str, question: str) -> tuple[dict, dict]:
        messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": question}]}]
        text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        with Image.open(project / "data/selected" / name) as image:
            batch = processor(text=[text], images=[image.convert("RGB")], return_tensors="pt")
        info = check_visual_batch(batch, base.config.image_token_id, processor.image_processor.merge_size)
        return {key: value.to("cuda", dtype=torch.float16 if key == "pixel_values" else value.dtype)
                for key, value in batch.items()}, info

    @torch.inference_mode()
    def prefill_logits(model, inputs):
        base.model.rope_deltas = None
        return model(**inputs, use_cache=False).logits[:, -1].float().cpu()

    @torch.inference_mode()
    def generate(model, name: str, question: str, mode: str, limit: int):
        inputs, info = prepare(name, question)
        config = GenerationConfig(
            **generation_options(mode, limit), eos_token_id=base.generation_config.eos_token_id,
            pad_token_id=processor.tokenizer.pad_token_id,
        )
        base.model.rope_deltas = None
        calls.clear()
        started = time.monotonic()
        sequence = model.generate(**inputs, generation_config=config)
        ids = sequence[0, inputs["input_ids"].shape[1]:].tolist()
        eos = config.eos_token_id if isinstance(config.eos_token_id, list) else [config.eos_token_id]
        ended = bool(ids and ids[-1] in eos)
        return {"image_name": name, "question": question, "generation": generation_options(mode, limit),
                "prediction": processor.tokenizer.decode(ids, skip_special_tokens=True),
                "generated_tokens": len(ids), "ended_on_eos": ended,
                "hit_length_limit": len(ids) >= limit and not ended,
                "visual_encoder_calls": len(calls), "visual_encoder_outputs": list(calls),
                "input_check": info, "repetition": token_repetition(ids),
                "elapsed_seconds": round(time.monotonic()-started, 2)}

    cases = [
        ("full_original", meta["prompt"], "original", 512),
        # 동일 질문·동일 길이에서 반복 제어의 효과만 비교합니다.
        ("full_repeat_control", meta["prompt"], "repeat_control", 512),
        ("ko_short", "사진에 실제로 보이는 주요 물체와 위치를 한국어 한두 문장으로 설명하세요. 추측하지 마세요.",
         "repeat_control", 128),
        ("en_short", "Describe the main visible objects and their positions in this image in one or two sentences. Do not speculate.",
         "repeat_control", 128),
    ]
    result = {"status": "running", "training_performed": False, "held_out_images": 0,
              "scope": "학습 사진 3장에 대한 추론 진단; 독립 성능 평가 아님",
              "model": meta["model"], "revision": meta["revision"], "processor_fast": use_fast,
              "base_loading_info": {key: [str(item) for item in value] for key, value in loading_info.items()},
              "adapter_sha256_before": hashlib.sha256((run / "adapter/adapter_model.safetensors").read_bytes()).hexdigest(),
              "python": sys.version.split()[0], "gpu": torch.cuda.get_device_name(0),
              "packages": {key: importlib.metadata.version(key) for key in
                           ["torch", "torchvision", "transformers", "peft"]},
              "records": [], "visual_ablation": {}}

    def save():
        (output / "diagnosis.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), "utf-8")

    save()
    # 직접 기본 모델과 PEFT 래퍼의 어댑터 비활성화 상태를 수치로 대조합니다.
    sample_inputs, _ = prepare(IMAGES[0], cases[-1][1])
    direct_logits = prefill_logits(base, sample_inputs)
    model = PeftModel.from_pretrained(base, str(run / "adapter"), is_trainable=False).eval()
    with model.disable_adapter():
        wrapped_logits = prefill_logits(model, sample_inputs)
    result["disabled_adapter_vs_direct_base_max_abs_logit_delta"] = float((direct_logits-wrapped_logits).abs().max())
    for stage in ("base", "adapter"):
        with (model.disable_adapter() if stage == "base" else nullcontext()):
            real = prefill_logits(model, sample_inputs)
            ablated = dict(sample_inputs)
            # 사진을 편집해 저장하지 않고 모델 입력 텐서만 0으로 치환하는 대조 조건입니다.
            ablated["pixel_values"] = torch.zeros_like(ablated["pixel_values"])
            flat = prefill_logits(model, ablated)
            result["visual_ablation"][stage] = {
                "image_name": IMAGES[0], "control": "normalized_pixel_tensor_zeroed",
                "max_abs_next_token_logit_delta": float((real-flat).abs().max()),
                "mean_abs_next_token_logit_delta": float((real-flat).abs().mean()),
                "interpretation": "차이가 있으면 픽셀 입력이 수치 계산에 영향을 줌; 올바른 이해를 보장하지 않음",
            }
            for case, question, mode, limit in cases:
                for name in IMAGES:
                    record = generate(model, name, question, mode, limit)
                    record.update(model_stage=stage, case=case)
                    result["records"].append(record)
                    save()
                    print(f"\n[{stage}/{case}] {name} | vision calls={record['visual_encoder_calls']} "
                          f"| tokens={record['generated_tokens']} | limit={record['hit_length_limit']}", flush=True)
                    print(record["prediction"], flush=True)
    handle.remove()
    result["status"] = "complete"
    result["adapter_sha256_after"] = hashlib.sha256((run / "adapter/adapter_model.safetensors").read_bytes()).hexdigest()
    if result["adapter_sha256_after"] != result["adapter_sha256_before"]:
        raise RuntimeError("진단 중 저장 어댑터가 변경되었습니다.")
    save()
    lines = ["# 재학습 없는 추론 진단", "", "학습 사진 3장만 사용한 진단이며 독립 평가가 아닙니다.", "",
             "| 모델 | 조건 | 사진 | 시각 인코더 호출 | 길이 제한 도달 | 최대 8-token 구절 반복 |",
             "|---|---|---|---:|---|---:|"]
    for r in result["records"]:
        lines.append(f"| {r['model_stage']} | {r['case']} | {r['image_name']} | {r['visual_encoder_calls']} | "
                     f"{r['hit_length_limit']} | {r['repetition']['max_ngram_count']} |")
    lines += ["", "출력 전문과 픽셀 대조 결과는 diagnosis.json에 있습니다.",
              "반복 횟수 감소는 장애물 설명의 정확도 개선을 뜻하지 않습니다. 사진과 사람이 대조해야 합니다."]
    (output / "진단요약.md").write_text("\n".join(lines)+"\n", "utf-8")
    print("\n진단 완료: 재학습 0회, 기존 어댑터 변경 없음", flush=True)


if __name__ == "__main__":
    main()
