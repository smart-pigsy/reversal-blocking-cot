from protocol import *
from tail import Runtime, LowRank, torch
import transformers
from transformers import Qwen3_5ForConditionalGeneration


def new(m, tiny):
    if m == D:
        cfg = models.DoryConfig.from_json(PATH[D] / "config.json")
        if tiny:
            cfg.hidden_size = 32
            cfg.intermediate_size = 64
            cfg.num_attention_heads = 2
            cfg.num_key_value_heads = 1
            cfg.head_dim = 16
            cfg.vocab_size = 128
        net = models.DoryForCausalLM(cfg)
        if tiny:
            for p in net.parameters():
                torch.nn.init.normal_(p, std=0.05)
    else:
        config = transformers.AutoConfig.from_pretrained(PATH[Q])
        if tiny:
            c = config.text_config
            c.hidden_size = 32
            c.intermediate_size = 64
            c.num_attention_heads = 2
            c.num_key_value_heads = 1
            c.head_dim = 16
            c.linear_num_key_heads = 1
            c.linear_num_value_heads = 2
            c.linear_key_head_dim = c.linear_value_head_dim = 16
            c.vocab_size = 128
            c.pad_token_id = 0
            c.rope_parameters.update(partial_rotary_factor=1.0, mrope_section=[2, 3, 3])
            v = config.vision_config
            v.depth = 1
            v.hidden_size = v.out_hidden_size = 32
            v.intermediate_size = 64
            v.num_heads = 2
        net = transformers.Qwen3_5ForConditionalGeneration(config)
    return net


def unit(m):
    with torch.device("meta"):
        rt = Runtime(m, new(m, False))
        rt.install()
    print(m, rt.base_params, rt.count)
    torch.manual_seed(SEED)
    rt = Runtime(m, new(m, True).bfloat16())
    test = torch.randint(1, 126, (2, 17))
    a = rt.parity([(test, None if m == Q else 2)], True)
    cut = rt.prefix(test, 2)
    rt.logits(rt.tail(cut)).square().mean().backward()
    a["grad_norm"] = rt.gradients().item()
    assert a["grad_norm"] > 0
    return a


if __name__ == "__main__":
    torch.set_num_threads(2)
    for m in (Q, D):
        print(unit(m))
