"""작은 무작위 Qwen3-VL로 시각 인코더 고정·LoRA 역전파·생성 옵션을 검사합니다."""
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from compare_baselines import generate_fixed_greedy


class Qwen3TrainingRouteTest(unittest.TestCase):
    def test_multimodal_lora_backward_and_greedy(self):
        import torch
        from peft import LoraConfig, get_peft_model
        from transformers import GenerationConfig, Qwen3VLConfig, Qwen3VLForConditionalGeneration

        torch.set_num_threads(1)
        torch.manual_seed(42)
        config = Qwen3VLConfig(
            text_config={"vocab_size": 128, "hidden_size": 32, "intermediate_size": 64,
                         "num_hidden_layers": 2, "num_attention_heads": 4, "num_key_value_heads": 2,
                         "head_dim": 8, "rope_scaling": {"rope_type": "default", "mrope_section": [1, 1, 2],
                                                         "mrope_interleaved": True}},
            vision_config={"depth": 1, "hidden_size": 32, "out_hidden_size": 32,
                           "intermediate_size": 64, "num_heads": 4, "patch_size": 16,
                           "spatial_merge_size": 2, "temporal_patch_size": 2,
                           "num_position_embeddings": 16, "deepstack_visual_indexes": [0]},
            image_token_id=100, video_token_id=101, vision_start_token_id=102, vision_end_token_id=103,
        )
        config._attn_implementation = "sdpa"
        base = Qwen3VLForConditionalGeneration(config)
        targets = [n for n, _ in base.named_modules() if 'visual' not in n and n.endswith(('q_proj', 'v_proj'))]
        model = get_peft_model(base, LoraConfig(r=2, lora_alpha=4, lora_dropout=0.05,
                                               target_modules=targets, task_type="CAUSAL_LM"))
        model.config.use_cache = False
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        batch = {"input_ids": torch.tensor([[102, 100, 103, 9, 10, 11]]),
                 "attention_mask": torch.ones(1, 6, dtype=torch.long),
                 "pixel_values": torch.randn(4, 3*2*16*16),
                 "image_grid_thw": torch.tensor([[1, 2, 2]]),
                 "labels": torch.tensor([[-100, -100, -100, -100, 10, 11]])}
        optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=5e-5)
        model.train()
        loss = model(**batch).loss
        self.assertTrue(bool(torch.isfinite(loss)))
        loss.backward()
        active = [p for n, p in model.named_parameters() if 'lora_B' in n]
        self.assertTrue(any(p.grad is not None and bool(torch.any(p.grad != 0)) for p in active))
        self.assertTrue(all(p.grad is None and not p.requires_grad for n, p in model.named_parameters() if 'visual' in n))
        optimizer.step()
        self.assertTrue(any(bool(torch.any(p != 0)) for p in active))
        model.eval()
        model.generation_config.do_sample = True
        model.generation_config.transformers_version = "4.57.0"
        inputs = {k: v for k, v in batch.items() if k != 'labels'}
        requested = GenerationConfig(do_sample=False, num_beams=1, max_new_tokens=1,
                                     use_cache=True, eos_token_id=127, pad_token_id=0)
        with torch.inference_mode():
            generated, effective = generate_fixed_greedy(model, inputs, requested)
        self.assertEqual(generated.shape[1], 7)
        self.assertFalse(effective['do_sample'])
        self.assertEqual(effective['generation_mode'], 'greedy_search')


if __name__ == "__main__":
    unittest.main()
