"""실제 정답이 NoRepeatNGramLogitsProcessor에 의해 차단되는지 검사합니다."""
from pathlib import Path
import csv
import json
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from compare_baselines import SHORT_PROMPT
from train_vlm import FIELDS


def main() -> None:
    import torch
    from transformers import AutoTokenizer, NoRepeatNGramLogitsProcessor
    torch.set_num_threads(2)
    adapter = ROOT / "checkpoints/runs/qwen3_4b_20261201_134918_603006/adapter"
    tokenizer = AutoTokenizer.from_pretrained(str(adapter), local_files_only=True)
    with (ROOT / "보행불편_라벨링.csv").open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    output = []
    for row in rows:
        messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": SHORT_PROMPT}]}]
        prefix = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True)
        answer = "\n".join(f"{title}: {row[key]}" for key, title in FIELDS.items())
        messages.append({"role": "assistant", "content": [{"type": "text", "text": answer}]})
        full = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=False)
        assert full[:len(prefix)] == prefix
        seen = set()
        blocked = []
        for position in range(5, len(full)):
            gram = tuple(full[position-5:position+1])
            if position >= len(prefix) and gram in seen:
                blocked.append((position, gram))
            seen.add(gram)
        if blocked:
            pos, gram = blocked[0]
            scores = torch.zeros((1, len(tokenizer)))
            masked = NoRepeatNGramLogitsProcessor(6)(torch.tensor([full[:pos]]), scores)
            assert torch.isneginf(masked[0, full[pos]])
            output.append({"image_name": row["image_name"], "blocked_6gram_count": len(blocked),
                           "first_blocked_phrase": tokenizer.decode(list(gram)),
                           "verified_by_transformers_logits_processor": True})
    report = {"images": len(rows), "images_with_blocked_reference": len(output),
              "prompt_and_answer_checked": True, "no_repeat_ngram_size": 6,
              "note": "실제 저장된 chat template·토크나이저 사용. 텍스트 제약 검사이며 모델 추론 성능 검사가 아님",
              "details": output}
    (ROOT / "outputs/decoding_reference_audit.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), "utf-8")
    print(json.dumps({k:v for k,v in report.items() if k!='details'}, ensure_ascii=False))
    print(json.dumps(output[:3], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
