"""초소형 무작위 Qwen2-VL로 PEFT 이미지 전달을 검증합니다. 모델 품질 평가는 아닙니다.

requirements-training.txt가 설치된 환경에서 실행합니다. 모델/사진 다운로드는 없습니다.
"""
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from diagnose_vlm import check_visual_batch


class MultimodalRouteTest(unittest.TestCase):
    def test_peft_generation_uses_image_and_disabled_adapter_preserves_base(self):
        import torch
        from peft import LoraConfig, get_peft_model
        from transformers import Qwen2VLConfig, Qwen2VLForConditionalGeneration

        torch.set_num_threads(1)
        torch.manual_seed(42)
        config = Qwen2VLConfig(
            text_config={"vocab_size": 128, "hidden_size": 32, "intermediate_size": 64,
                         "num_hidden_layers": 2, "num_attention_heads": 4, "num_key_value_heads": 2,
                         "rope_scaling": {"type": "mrope", "mrope_section": [1, 1, 2]}},
            vision_config={"depth": 1, "embed_dim": 32, "hidden_size": 32, "num_heads": 4,
                           "mlp_ratio": 2, "patch_size": 14, "spatial_merge_size": 2,
                           "temporal_patch_size": 2},
            image_token_id=100, video_token_id=101, vision_start_token_id=102, vision_end_token_id=103,
        )
        config._attn_implementation = "sdpa"
        base = Qwen2VLForConditionalGeneration(config).eval()
        batch = {"input_ids": torch.tensor([[102, 100, 103, 9]]),
                 "attention_mask": torch.ones(1, 4, dtype=torch.long),
                 "pixel_values": torch.randn(4, 3*2*14*14),
                 "image_grid_thw": torch.tensor([[1, 2, 2]])}
        info = check_visual_batch(batch, 100, 2)
        self.assertEqual(info["image_tokens"], 1)
        with torch.inference_mode():
            original = base(**batch, use_cache=False).logits[:, -1].clone()
        wrapped = get_peft_model(base, LoraConfig(
            r=2, lora_alpha=4, target_modules=["q_proj", "v_proj"], task_type="CAUSAL_LM",
        )).eval()
        # 저장된 실제 어댑터가 아닌 테스트용 작은 모델의 LoRA만 변경합니다.
        with torch.no_grad():
            for name, value in wrapped.named_parameters():
                if "lora_B" in name:
                    value.normal_(std=0.02)
        with torch.inference_mode(), wrapped.disable_adapter():
            disabled = wrapped(**batch, use_cache=False).logits[:, -1]
        torch.testing.assert_close(original, disabled)
        calls = []
        handle = base.model.visual.register_forward_hook(lambda *_: calls.append(1))
        with torch.inference_mode():
            generated = wrapped.generate(**batch, max_new_tokens=2, do_sample=False, use_cache=True,
                                         eos_token_id=None, pad_token_id=0,
                                         bad_words_ids=[[100], [101], [102], [103]])
        handle.remove()
        self.assertEqual(len(calls), 1, "이미지 인코더는 첫 생성 단계에서 호출되어야 합니다.")
        self.assertEqual(generated.shape[1], 6)
        with torch.inference_mode():
            real = wrapped(**batch, use_cache=False).logits[:, -1]
            flat = dict(batch, pixel_values=torch.zeros_like(batch["pixel_values"]))
            ablated = wrapped(**flat, use_cache=False).logits[:, -1]
        self.assertTrue(bool(torch.isfinite(real).all()))
        self.assertGreater(float((real-ablated).abs().max()), 1e-6)

    def test_missing_image_input_fails(self):
        with self.assertRaisesRegex(ValueError, "이미지 입력 누락"):
            check_visual_batch({}, 100, 2)


if __name__ == "__main__":
    unittest.main()
