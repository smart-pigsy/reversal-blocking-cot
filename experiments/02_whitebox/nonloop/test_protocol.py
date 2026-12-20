import unittest
from unittest.mock import patch
import torch
from transformers import Gemma4Config, Gemma4ForConditionalGeneration

from gpu import Native, gate, transplant
from shared import buckets
from preflight import audit_pairs


class TestProtocol(unittest.TestCase):
    def test_buckets(self):
        rows = [dict(op="a", ids=[0] * i) for i in [4, 3, 4] + [3] * 16]
        self.assertEqual(buckets(rows), [[1, *range(3, 18)], [18], [0, 2]])

    def test_pair_rejection(self):
        lookup = {i: dict(id=i, op="a", ids=[0] * 3, gold_ids=[i]) for i in range(4)}
        with patch.dict("preflight.PAIRS", a=2):
            pairs = [dict(host=0, donor=1), dict(host=2, donor=3)]
            audit_pairs("a", pairs, lookup)
            with self.assertRaises(ValueError):
                audit_pairs("a", pairs[:1] * 2, lookup)
            lookup[3]["gold_ids"] = [2]
            with self.assertRaises(ValueError):
                audit_pairs("a", pairs, lookup)

    def test_spans(self):
        a = torch.zeros((1, 5, 2), dtype=torch.bfloat16)
        b = torch.ones_like(a)
        self.assertEqual(transplant(a, b, "swap_last2")[0, :, 0].tolist(), [0, 0, 0, 1, 1])
        self.assertEqual(transplant(a, b, "swap_prompt_only")[0, :, 0].tolist(), [1, 1, 1, 0, 0])
        self.assertEqual(a.sum().item(), 0)
        with self.assertRaises(ValueError):
            transplant(a, b[:, :4], "full")
        with self.assertRaises(ValueError):
            transplant(a.half(), b.half(), "full")

    @torch.inference_mode()
    def test_native_cpu(self):
        torch.manual_seed(17)
        cfg = Gemma4Config(
            text_config=dict(
                num_hidden_layers=30,
                hidden_size=32,
                vocab_size=128,
                head_dim=16,
                global_head_dim=16,
                num_attention_heads=2,
                num_key_value_heads=1,
                num_global_key_value_heads=1,
                intermediate_size=48,
                hidden_size_per_layer_input=0,
                num_kv_shared_layers=0,
                enable_moe_block=True,
                num_experts=4,
                top_k_experts=2,
                moe_intermediate_size=16,
                layer_types=(["sliding_attention"] * 5 + ["full_attention"]) * 5,
            ),
            vision_config=None,
            audio_config=None,
        )
        cfg._attn_implementation = "sdpa"
        net = Native(Gemma4ForConditionalGeneration(cfg).bfloat16())
        a, b = dict(id="a", ids=[2, 10, 11, 12]), dict(id="b", ids=[2, 20, 11, 12])
        with self.assertRaises(ValueError):
            net.run([a["ids"], b["ids"][:-1]])
        self.assertTrue(gate(net, a, b)["passed"])
        self.assertEqual(net.run([a["ids"], b["ids"]], slots=True)[1].shape, (2, 30, 2, 32))
        self.assertFalse(any(l._forward_hooks or l._forward_pre_hooks for l in net.layers))
