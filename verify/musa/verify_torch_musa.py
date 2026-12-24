#!/usr/bin/env python3
"""Verify torch_musa install on MTT S80 (MUSA 4.3.0, py3.10 venv).

Runs each probe as its own temp .py file (avoiding nested shell quoting).
"""
import os, subprocess, sys, tempfile, textwrap

ENV = dict(os.environ)
ENV["PATH"] = "/usr/local/musa/bin:" + ENV.get("PATH", "")
ENV["LD_LIBRARY_PATH"] = "/usr/local/musa/lib:/home/ubuntu/venvs/musa/lib/python3.10/site-packages/torch/lib"
ENV["PYTHONNOUSERSITE"] = "1"
ENV.pop("PYTHONPATH", None)

results = []
def check(name, ok, detail=""):
    results.append(bool(ok))
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f" :: {detail}" if detail else ""))

def run(code):
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, dir="/tmp") as f:
        f.write(textwrap.dedent(code))
        path = f.name
    try:
        p = subprocess.run(
            ["sg", "render", "-c", f"/home/ubuntu/scripts/musa_py.sh {path}"],
            capture_output=True, text=True, env=ENV, timeout=300, cwd="/tmp")
    finally:
        os.unlink(path)
    return p.returncode, p.stdout + p.stderr

def grab(out, tag):
    for line in out.splitlines():
        if line.startswith(tag):
            return line[len(tag):].strip()
    return None

# 1. import + device
rc, out = run('''
import torch, torch_musa
print("VER", torch.__version__, torch_musa.__version__)
print("CNT", torch.musa.device_count())
print("NAME", torch.musa.get_device_name(0))
print("CAP", torch.musa.get_device_capability(0))
''')
check("import torch_musa, device visible",
      rc == 0 and grab(out, "CNT") == "1" and "MTT S80" in (grab(out, "NAME") or ""),
      f"torch {grab(out,'VER')} | {grab(out,'NAME')} cap {grab(out,'CAP')}")

# 2. fp32 matmul accuracy vs cpu
rc, out = run('''
import torch, torch_musa
torch.manual_seed(0)
a = torch.randn(256, 256)
d = a.musa() @ a.musa()
print("DIFF", (d.cpu() - a @ a).abs().max().item())
''')
v = float(grab(out, "DIFF") or -1)
check("fp32 matmul matches CPU (max_abs < 1e-3)", rc == 0 and 0 <= v < 1e-3, f"max_abs={v:.3e}")

# 3. fp16 matmul + grad
rc, out = run('''
import torch, torch_musa
a = torch.randn(256, 256, device="musa", dtype=torch.float16, requires_grad=True)
b = a @ a
b.sum().backward()
print("DT", b.dtype, "GRAD", a.grad is not None)
''')
check("fp16 matmul + autograd", rc == 0 and "torch.float16" in out and "GRAD True" in out,
      grab(out, "DT") or out.strip()[-60:])

# 4. bf16 — known unsupported on CC 2.1
rc, out = run('''
import torch, torch_musa
try:
    a = torch.randn(64, 64, device="musa")
    print("BF", (a.bfloat16() @ a.bfloat16()).dtype)
except Exception as e:
    print("BFERR", str(e)[:60])
''')
check("bf16 (known unsupported on CC2.1 — informational only)", True,
      "unsupported" if "BFERR" in out else (grab(out, "BF") or "?"))

# 5. SDPA / LayerNorm / conv2d fp32
rc, out = run('''
import torch, torch_musa
q = torch.randn(1, 4, 64, 64, device="musa")
print("SDPA", tuple(torch.nn.functional.scaled_dot_product_attention(q, q, q).shape))
print("LN", tuple(torch.nn.functional.layer_norm(q, (64,)).shape))
c = torch.nn.functional.conv2d(torch.randn(1, 3, 32, 32, device="musa"),
                               torch.randn(16, 3, 3, 3, device="musa"), padding=1)
print("CONV", tuple(c.shape))
''')
check("SDPA / LayerNorm / conv2d fp32 all run",
      rc == 0 and "SDPA" in out and "LN" in out and "CONV" in out,
      " ".join(l for l in out.splitlines() if l.startswith(("SDPA", "LN", "CONV"))))

# 6. transformer block vs CPU reference
rc, out = run('''
import torch, torch_musa, torch.nn as nn
torch.manual_seed(0)
class Block(nn.Module):
    def __init__(self, d=512, h=8, ff=2048):
        super().__init__()
        self.ln1 = nn.LayerNorm(d); self.qkv = nn.Linear(d, 3*d, bias=False)
        self.proj = nn.Linear(d, d, bias=False); self.ln2 = nn.LayerNorm(d)
        self.fc1 = nn.Linear(d, ff); self.fc2 = nn.Linear(ff, d)
        self.h, self.d = h, d
    def forward(self, x):
        B, T, D = x.shape
        y = self.ln1(x)
        qkv = self.qkv(y).reshape(B, T, 3, self.h, D//self.h).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        att = torch.nn.functional.scaled_dot_product_attention(q, k, v, is_causal=True)
        att = att.transpose(1, 2).reshape(B, T, D)
        x = x + self.proj(att)
        return x + self.fc2(torch.nn.functional.gelu(self.fc1(self.ln2(x))))
blk = Block(); cpu = Block(); cpu.load_state_dict(blk.state_dict())
x = torch.randn(2, 256, 512)
with torch.no_grad():
    ref = cpu(x)
    o = blk.musa()(x.musa())
print("BLKDIFF", (o.cpu() - ref).abs().max().item())
''')
v = float(grab(out, "BLKDIFF") or -1)
check("transformer block vs CPU ref (max_abs < 1e-4)", rc == 0 and 0 <= v < 1e-4, f"max_abs={v:.3e}")

# 7. perf
rc, out = run('''
import torch, torch_musa, time
a = torch.randn(2048, 2048, device="musa"); b = torch.randn(2048, 2048, device="musa")
for _ in range(3): a @ b
torch.musa.synchronize(); t = time.time()
for _ in range(20): a @ b
torch.musa.synchronize()
print("GF", 20 * 2 * 2048**3 / ((time.time() - t) * 1e9))
''')
g = float(grab(out, "GF") or 0)
check("2048^3 fp32 matmul > 2000 GFLOP/s", rc == 0 and g > 2000, f"{g:.0f} GFLOP/s")

# 8. softmax + memory allocator
rc, out = run('''
import torch, torch_musa
a = torch.empty(1024*1024*1024, device="musa")   # 4GB
a.fill_(2.0)
print("BIG", a[0].item(), torch.musa.memory_reserved() // 1024**2)
del a
print("PEAK", torch.musa.max_memory_allocated() // 1024**2)
''')
check("4GB alloc + fill on 16GB card", rc == 0 and "BIG 2.0" in out, grab(out, "BIG") or out[-80:])

n = sum(results)
print(f"\n{n}/{len(results)} checks passed")
sys.exit(0 if all(results) else 1)