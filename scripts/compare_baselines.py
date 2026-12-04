"""기존 Qwen2-VL과 후보 Qwen3-VL을 같은 개발 사진/질문으로 학습 전 비교합니다."""
from __future__ import annotations

import argparse
import gc
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import sys
import time

MODELS = [
    ("Qwen/Qwen2-VL-2B-Instruct", "1860c46f12b7449d0f5b426a7474ab715342bc65", "Qwen2VLForConditionalGeneration"),
    ("Qwen/Qwen3-VL-2B-Instruct", "89644892e4d85e24eaac8bacfd4f463576704203", "Qwen3VLForConditionalGeneration"),
]
CANDIDATE_4B = (
    "Qwen/Qwen3-VL-4B-Instruct", "ebb281ec70b05090aa6165b016eac8ec08e71b17", "Qwen3VLForConditionalGeneration",
)
IMAGES = ["MP_SEL_B027453.jpg", "MP_SEL_B027484.jpg", "MP_SEL_B027514.jpg"]
SHORT_PROMPT = (
    "보행로 사진을 보고 한국어로 다음 6줄을 작성하세요. 각 항목은 한 문장으로 짧게 쓰세요.\n"
    "장애 요소: / 노면 상태: / 위치: / 시각적 근거: / 가능한 영향: / 판단 한계:\n"
    "사진에 보이는 관찰을 근거로 쓰고, 명확하지 않으면 확인하기 어렵다고 쓰세요. "
    "실제 폭, 법적 적합성, 안전 여부, 휠체어 통과 여부는 단정하지 마세요."
)


def generate_fixed_greedy(model, inputs: dict, requested):
    """Transformers 4.57의 모델 기본값 병합이 do_sample=False를 덮어쓰지 못하게 합니다."""
    effective, _ = model._prepare_generation_config(
        requested, use_model_defaults=False, do_sample=False, num_beams=1,
    )
    if effective.do_sample or effective.num_beams != 1:
        raise RuntimeError("요청한 greedy 생성 설정이 적용되지 않았습니다.")
    generated = model.generate(
        **inputs, generation_config=effective, use_model_defaults=False,
        do_sample=False, num_beams=1,
    )
    actual = {"do_sample": effective.do_sample, "num_beams": effective.num_beams,
              "use_model_defaults": False, "generation_mode": effective.get_generation_mode().value,
              "max_new_tokens": effective.max_new_tokens,
              "repetition_penalty": effective.repetition_penalty,
              "no_repeat_ngram_size": effective.no_repeat_ngram_size,
              "bos_token_id": effective.bos_token_id, "eos_token_id": effective.eos_token_id,
              "pad_token_id": effective.pad_token_id}
    actual.update(temperature=effective.temperature, top_k=effective.top_k, top_p=effective.top_p)
    return generated, actual


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-dir", required=True, type=Path)
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--candidate-4b", action="store_true", help="4B 후보만 짧은 두 질문으로 점검 (출력 6개)")
    parser.add_argument("--local-files-only", action="store_true", help="현재 런타임의 모델 캐시만 사용")
    args = parser.parse_args()
    if sys.version_info[:2] != (3, 14):
        raise RuntimeError("Python 3.14 학습 환경에서 실행하세요.")
    project, run, output = args.project_dir.resolve(), args.run_dir.resolve(), args.output_dir.resolve()
    if output.exists() and any(output.iterdir()):
        raise FileExistsError("새 결과 폴더를 사용하세요.")
    output.mkdir(parents=True, exist_ok=True)
    meta = json.loads((run / "run_metadata.json").read_text("utf-8"))
    for name in IMAGES:
        if hashlib.sha256((project / "data/selected" / name).read_bytes()).hexdigest() != meta["images_sha256"][name]:
            raise ValueError(f"이전과 다른 사진입니다: {name}")
    os.environ.update(HF_HOME=str(project / "work/huggingface"), HF_HUB_DISABLE_TELEMETRY="1",
                      TOKENIZERS_PARALLELISM="false")
    if args.local_files_only:
        os.environ["HF_HUB_OFFLINE"] = "1"
    else:
        os.environ.pop("HF_HUB_OFFLINE", None)
    import torch
    import transformers
    from PIL import Image
    from transformers import AutoProcessor, GenerationConfig

    if not torch.cuda.is_available():
        raise RuntimeError("Colab GPU 런타임을 사용하세요.")
    torch.set_num_threads(2)
    torch.manual_seed(meta["seed"])
    tasks = [("original_six_fields", meta["prompt"], 512),
             ("short_six_fields", SHORT_PROMPT, 512),
             ("ko_caption", "사진에 실제로 보이는 주요 물체와 위치를 한국어 한두 문장으로 설명하세요. 추측하지 마세요.", 128)]
    selected_models = [CANDIDATE_4B] if args.candidate_4b else MODELS
    if args.candidate_4b:
        tasks = tasks[1:]
    result = {"status": "running", "training_performed": False, "held_out_images": 0,
              "generation_protocol": "fixed-greedy-v3-reference-compatible",
              "seed": meta["seed"],
              "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              "scope": "기존 학습 사진 3장을 재사용하는 모델/질문 선택용 개발 점검; 일반화 평가 아님",
              "python": sys.version.split()[0], "gpu": torch.cuda.get_device_name(0),
              "packages": {key: importlib.metadata.version(key) for key in ["torch", "torchvision", "transformers"]},
              "note": "같은 사진/질문/생성 설정과 256개 목표 이미지 토큰으로 개발 점검; 모델마다 구조·해상도는 다를 수 있음",
              "records": [], "models": []}

    def save():
        (output / "baseline_comparison.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), "utf-8")

    save()
    for model_id, revision, class_name in selected_models:
        # 두 모델을 동시에 GPU에 올리지 않습니다. 새 후보의 가중치만 첫 실행 때 다운로드됩니다.
        print(f"\n모델 준비: {model_id}", flush=True)
        model_class = getattr(transformers, class_name)
        model, info = model_class.from_pretrained(
            model_id, revision=revision, cache_dir=str(project / "work/huggingface/hub"),
            dtype=torch.float16, attn_implementation="sdpa", low_cpu_mem_usage=True,
            output_loading_info=True, device_map={"": "cuda"}, local_files_only=args.local_files_only,
        )
        if any(info[key] for key in ["missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs"]):
            raise RuntimeError(f"기본 모델 로딩이 완전하지 않습니다: {info}")
        model = model.eval()
        config = model.config.vision_config
        factor = config.patch_size * config.spatial_merge_size
        pixels = 256 * factor**2
        processor = AutoProcessor.from_pretrained(
            model_id, revision=revision, cache_dir=str(project / "work/huggingface/hub"),
            use_fast=True, min_pixels=pixels, max_pixels=pixels,
            local_files_only=args.local_files_only,
        )
        # fast 처리기의 버전별 기본 size 차이를 없애도록 실제 크기 한계도 맞춥니다.
        processor.image_processor.size = {"shortest_edge": pixels, "longest_edge": pixels}
        result["models"].append({"id": model_id, "revision": revision,
                                 "processor": type(processor.image_processor).__name__,
                                 "patch_size": config.patch_size, "max_pixels": pixels})
        save()
        with torch.inference_mode():
            for task, question, limit in tasks:
                for name in IMAGES:
                    text = processor.apply_chat_template([
                        {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": question}]}],
                        tokenize=False, add_generation_prompt=True,
                    )
                    with Image.open(project / "data/selected" / name) as opened:
                        inputs = processor(text=[text], images=[opened.convert("RGB")], return_tensors="pt")
                    image_tokens = int((inputs["input_ids"] == model.config.image_token_id).sum())
                    expected = int(inputs["image_grid_thw"].prod(-1).sum()) // config.spatial_merge_size**2
                    if image_tokens != expected or image_tokens <= 0 or image_tokens > 320:
                        raise RuntimeError(f"이미지 토큰 수를 확인하세요: {image_tokens}/{expected}")
                    inputs = {key: value.to("cuda", dtype=torch.float16 if key == "pixel_values" else value.dtype)
                              for key, value in inputs.items()}
                    if hasattr(model.model, "rope_deltas"):
                        model.model.rope_deltas = None
                    generation = GenerationConfig(
                        do_sample=False, num_beams=1, max_new_tokens=limit, use_cache=True,
                        repetition_penalty=1.0, no_repeat_ngram_size=0,
                        eos_token_id=model.generation_config.eos_token_id,
                        pad_token_id=processor.tokenizer.pad_token_id,
                    )
                    started = time.monotonic()
                    generated, actual_generation = generate_fixed_greedy(model, inputs, generation)
                    ids = generated[0, inputs["input_ids"].shape[1]:].tolist()
                    eos = generation.eos_token_id if isinstance(generation.eos_token_id, list) else [generation.eos_token_id]
                    record = {"model": model_id, "image_name": name, "task": task, "question": question,
                              "prediction": processor.tokenizer.decode(ids, skip_special_tokens=True),
                              "image_tokens": image_tokens, "generated_tokens": len(ids),
                              "ended_on_eos": bool(ids and ids[-1] in eos),
                              "effective_generation": actual_generation,
                              "max_new_tokens": limit, "repetition_penalty": 1.0, "no_repeat_ngram_size": 0,
                              "elapsed_seconds": round(time.monotonic()-started, 2)}
                    result["records"].append(record)
                    save()
                    print(f"\n[{model_id}/{task}] {name}", flush=True)
                    print(record["prediction"], flush=True)
                    del inputs, generated
        del model, processor
        gc.collect()
        torch.cuda.empty_cache()
    result["status"] = "complete"
    save()
    print("\n학습 전 비교 완료: 어댑터를 사용하거나 학습하지 않았습니다.", flush=True)


if __name__ == "__main__":
    main()
