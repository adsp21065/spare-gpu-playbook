import torch, torch_musa, sys

def t(name, fn):
    try:
        o = fn()
        torch.musa.synchronize()
        print(f"[ock] {name}: {tuple(o.shape)} {o.dtype}")
    except Exception as e:
        print(f"[FAIL] {name}: {str(e)[:150]}")
    sys.stdout.flush()

# realistic conv shapes
for ch in (3, 16, 32, 64, 128, 256):
    t(f"fp16_conv_c{ch}_h64", lambda ch=ch: torch.nn.functional.conv2d(
        torch.randn(1, ch, 64, 64, device="musa").half(),
        torch.randn(ch, ch, 3, 3, device="musa").half(), padding=1))

t("fp16_conv_b1_c3_512", lambda: torch.nn.functional.conv2d(
    torch.randn(1, 3, 512, 512, device="musa").half(),
    torch.randn(64, 3, 7, 7, device="musa").half(), stride=2, padding=3))

# batch
t("fp16_conv_b4_c64", lambda: torch.nn.functional.conv2d(
    torch.randn(4, 64, 56, 56, device="musa").half(),
    torch.randn(64, 64, 3, 3, device="musa").half(), padding=1))

# sdpa variants
t("sdpa_fp16_causal", lambda: torch.nn.functional.scaled_dot_product_attention(
    torch.randn(1, 8, 256, 64, device="musa").half(),
    torch.randn(1, 8, 256, 64, device="musa").half(),
    torch.randn(1, 8, 256, 64, device="musa").half(), is_causal=True))
t("sdpa_fp32_causal", lambda: torch.nn.functional.scaled_dot_product_attention(
    torch.randn(1, 8, 256, 64, device="musa"),
    torch.randn(1, 8, 256, 64, device="musa"),
    torch.randn(1, 8, 256, 64, device="musa"), is_causal=True))

# embedding + rmsnorm + silu (LLM pieces)
t("embedding", lambda: torch.nn.Embedding(1000, 128).musa()(torch.randint(0, 1000, (2, 16), device="musa")))
t("silu_mul", lambda: torch.nn.functional.silu(torch.randn(4, 128, device="musa")))
t("rmsnorm", lambda: torch.nn.RMSNorm(128).musa()(torch.randn(4, 128, device="musa")))
t("rotary_ish", lambda: torch.randn(4, 128, device="musa").unsqueeze(1).transpose(1, 2).contiguous())
t("arange_cat", lambda: torch.cat([torch.arange(10, device="musa").float(), torch.arange(10, device="musa").float()]))
t("topk", lambda: torch.topk(torch.randn(1000, device="musa"), 5))
t("index_select", lambda: torch.randn(1000, 128, device="musa")[torch.arange(10, device="musa")])
t("fp16_addmm", lambda: torch.addmm(torch.randn(64, 64, device="musa").half(), torch.randn(64, 64, device="musa").half(), torch.randn(64, 64, device="musa").half()))
t("fp32_argmax", lambda: torch.argmax(torch.randn(4, 1000, device="musa"), dim=-1))
t("router_softmax_bmm", lambda: torch.softmax(torch.randn(4, 8, device="musa"), -1) @ torch.randn(8, 128, device="musa"))
t("cache_math", lambda: torch.cat([torch.randn(1, 4, 256, 64, device="musa"),
                                   torch.randn(1, 4, 1, 64, device="musa")], dim=2))
t("empty_like_repeat", lambda: torch.randn(1, 4, 256, 64, device="musa").repeat(1, 2, 1, 1))