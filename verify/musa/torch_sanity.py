import torch, torch_musa
print("torch", torch.__version__, "torch_musa", torch_musa.__version__)
print("device count:", torch.musa.device_count())
print("device name:", torch.musa.get_device_name(0))
print("capability:", torch.musa.get_device_capability(0))

a = torch.randn(1024, 1024, device="musa")
b = torch.randn(1024, 1024, device="musa")
c = a @ b
print("matmul ok, sum=%.4f" % c.float().sum().item())

# accuracy check vs CPU
a2 = a.cpu(); b2 = b.cpu()
diff = (c.cpu() - a2 @ b2).abs().max().item()
print("matmul max abs diff vs cpu: %.3e" % diff)

# fp16
ah = a.half(); bh = b.half()
ch = ah @ bh
print("fp16 matmul ok, dtype", ch.dtype, "sum=%.2f" % ch.float().sum().item())

# conv2d
x = torch.randn(1, 3, 64, 64, device="musa")
w = torch.randn(16, 3, 3, 3, device="musa")
y = torch.nn.functional.conv2d(x, w, padding=1)
print("conv2d ok, shape", tuple(y.shape))

# SDPA
q = torch.randn(1, 8, 128, 64, device="musa")
k = torch.randn(1, 8, 128, 64, device="musa")
v = torch.randn(1, 8, 128, 64, device="musa")
o = torch.nn.functional.scaled_dot_product_attention(q, k, v)
print("sdpa ok, shape", tuple(o.shape))

# softmax / layer_norm / gelu
print("softmax ok:", torch.softmax(a, dim=-1)[0, :3].tolist()[:2])
ln = torch.nn.LayerNorm(1024).musa()
print("layernorm ok:", ln(a).shape)

# bf16
try:
    ab = a.bfloat16(); bb = b.bfloat16()
    print("bf16 matmul ok, sum=%.2f" % (ab @ bb).float().sum().item())
except Exception as e:
    print("bf16 unsupported:", e)

import time
torch.musa.synchronize()
t0 = time.time()
for _ in range(20):
    _ = a @ b
torch.musa.synchronize()
dt = (time.time() - t0) / 20
print("matmul 1024^3 avg %.2f ms -> %.1f GFLOP/s" % (dt * 1000, 2 * 1024**3 / dt / 1e9))
print("SOK")