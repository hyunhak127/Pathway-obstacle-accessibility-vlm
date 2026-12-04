"""실제 Transformers의 모델 기본값 병합과 생성 단계에서 회귀 오류를 검증합니다."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from compare_baselines import generate_fixed_greedy


class GenerationDefaultsTests(unittest.TestCase):
    def test_model_sampling_default_does_not_override_greedy(self):
        import torch
        from transformers import GenerationConfig, GPT2Config, GPT2LMHeadModel

        torch.set_num_threads(1)
        torch.manual_seed(42)
        model = GPT2LMHeadModel(GPT2Config(
            vocab_size=32, n_embd=16, n_layer=1, n_head=2,
            bos_token_id=0, pad_token_id=0, eos_token_id=31,
        )).eval()
        # Qwen3의 저장된 생성 기본값과 같은 조건을 만든 작은 무작위 모델입니다.
        model.generation_config = GenerationConfig(
            do_sample=True, temperature=0.7, top_k=20, top_p=0.8,
            bos_token_id=0, eos_token_id=31, pad_token_id=0,
            repetition_penalty=1.1, no_repeat_ngram_size=6,
            transformers_version="4.57.0",
        )
        requested = GenerationConfig(do_sample=False, num_beams=1, max_new_tokens=3,
                                     eos_token_id=31, pad_token_id=0)
        previous_effective, _ = model._prepare_generation_config(requested)
        self.assertTrue(previous_effective.do_sample, "이전 코드 경로의 덮어쓰기를 재현해야 합니다.")
        seen = []
        original_sample = type(model)._sample

        def inspect_actual_sample(instance, *args, **kwargs):
            seen.append(kwargs["generation_config"].do_sample)
            return original_sample(instance, *args, **kwargs)

        inputs = {"input_ids": torch.tensor([[1, 2, 3]]), "attention_mask": torch.ones(1, 3, dtype=torch.long)}
        with torch.inference_mode(), patch.object(type(model), "_sample", inspect_actual_sample):
            first, actual = generate_fixed_greedy(model, inputs, requested)
            torch.manual_seed(999)
            second, _ = generate_fixed_greedy(model, inputs, requested)
        self.assertEqual(seen, [False, False])
        self.assertFalse(actual["do_sample"])
        self.assertFalse(actual["use_model_defaults"])
        self.assertEqual(actual["no_repeat_ngram_size"], 0)
        self.assertEqual(actual["repetition_penalty"], 1.0)
        self.assertEqual(actual["generation_mode"], "greedy_search")
        self.assertTrue(torch.equal(first, second))
        self.assertTrue(model.generation_config.do_sample, "모델 원본 기본값은 변경하지 않습니다.")


if __name__ == "__main__":
    unittest.main()
