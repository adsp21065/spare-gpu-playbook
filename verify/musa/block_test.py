import torch, torch_musa, torch.nn as nn, time

torch.manual_seed(0)

class Block(nn.Module):
    def __init__(self, d=512, h=8, ff=2048):
        super().__init__()
        self.ln1 = nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.proj = nn.Linear(d, d, bias=False)
        self.ln2 = nn.LayerNorm(d)
        self.fc1 = nn.Linear(d, ff)
        self.fc2 = nn.Linear(ff, d)
        self.h, self.d = h, d

    def forward(self, x):
        B, T, D = x.shape
        y = self.ln1(x)
        qkv = self.qkv(y).reshape(B, T, 3, self.h, D // self.h).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        att = torch.nn.functional.scaled_dot_product_attention(q, k, v, is_causal=True)
        att = att.transpose(1, 2).reshape(B, T, D)
        x = x + self.proj(att)
        z = self.ln2(x)
        x = x + self.fc2(torch.nn.functional.gelu(self.fc1(z)))
        return x

blk = Block()
blk_cpu = Block()
blk_cpu.load_state_dict(blk.state_dict())
x = torch.randn(2, 256, 512)
with torch.no_grad():
    ref = blk_cpu(x)

for dtype, name in ((torch.float32, "fp32"), (torch.float16, "fp16")):
    m = blk.to(dtype).musa()
    xd = x.to(dtype).musa()
    with torch.no_grad():
        out = m(xd)
        torch.musa.synchronize()
    diff = (out.float().cpu() - ref.float()).abs()
    print(f"{name}: shape={tuple(out.shape)} max_abs={diff.max().item():.4e} mean_abs={diff.mean().item():.4e}")
    # perf
    torch.musa.synchronize()
    t0 = time.time()
    with torch.no_grad():
        for _ in range(20):
            out = m(xd)
        torch.musa.synchronize()
    dt = (time.time() - t0) / 20
    print(f"   {name} block fwd: {dt*1000:.2f} ms  (seq=256, batch=2, d=512)")

# memory allocator sanity
a = torch.empty(4 * 1024 * 1024 * 1024 // 4, device="musa")  # 4GB
a.fill_(1.0)
print("4GB alloc+fill ok:", a[0].item(), "| reserved:", torch.musa.memory_reserved() // 1024**2, "MB")
del a
print("peak allocated MB:", torch.musa.max_memory_allocated() // 1024**2)
print("SOK2")