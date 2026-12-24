import torch, torch_musa, sys
torch.manual_seed(0)
a = torch.randn(256, 256, device="musa")
b = torch.randn(256, 256, device="musa")
tests = {
    "fp32_matmul": lambda: a @ b,
    "fp16_matmul": lambda: a.half() @ b.half(),
    "bf16_matmul": lambda: a.bfloat16() @ b.bfloat16(),
    "ln": lambda: torch.nn.functional.layer_norm(a, (256,)),
    "bf16_ln": lambda: torch.nn.functional.layer_norm(a.bfloat16(), (256,)),
    "bf16_add": lambda: a.bfloat16() + 1.0,
    "bf16_cast": lambda: a.to(torch.bfloat16),
    "fp16_conv": lambda: torch.nn.functional.conv2d(
        torch.randn(1, 8, 32, 32, device="musa").half(),
        torch.randn(8, 8, 3, 3, device="musa").half(), padding=1),
    "fp32_conv": lambda: torch.nn.functional.conv2d(
        torch.randn(1, 8, 32, 32, device="musa"),
        torch.randn(8, 8, 3, 3, device="musa"), padding=1),
    "fp16_softmax": lambda: torch.softmax(a.half(), -1),
    "bf16_softmax": lambda: torch.softmax(a.bfloat16(), -1),
    "fp16_sdpa": lambda: torch.nn.functional.scaled_dot_product_attention(
        torch.randn(1, 4, 64, 64, device="musa").half(),
        torch.randn(1, 4, 64, 64, device="musa").half(),
        torch.randn(1, 4, 64, 64, device="musa").half()),
    "fp32_sdpa": lambda: torch.nn.functional.scaled_dot_product_attention(
        torch.randn(1, 4, 64, 64, device="musa"),
        torch.randn(1, 4, 64, 64, device="musa"),
        torch.randn(1, 4, 64, 64, device="musa")),
    "fp16_bmm": lambda: torch.randn(4, 64, 64, device="musa").half() @ torch.randn(4, 64, 64, device="musa").half(),
    "fp16_linear": lambda: torch.nn.Linear(256, 256).musa().half()(a.half()),
    "fp32_linear": lambda: torch.nn.Linear(256, 256).musa()(a),
    "fp16_gelu": lambda: torch.nn.functional.gelu(a.half()),
    "fp16_layernorm": lambda: torch.nn.LayerNorm(256).musa().half()(a.half()),
}
for name, fn in tests.items():
    try:
        out = fn()
        torch.musa.synchronize()
        print(f"[ock] {name}: {tuple(out.shape)} {out.dtype}")
    except Exception as e:
        print(f"[FAIL] {name}: {str(e)[:200]}")
    sys.stdout.flush()