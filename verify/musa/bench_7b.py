"""Qwen2.5-7B-Instruct on MTT S80 — final benchmark.
gdm disabled => 14.3GB usable; 2 trailing layers on CPU (fp32), rest + lm_head on GPU (fp16).
Env: N_CPU_LAYERS (default 2), LM_ON_GPU (default 1), PYTORCH_MUSA_ALLOC_CONF=expandable_segments:True
"""
import time, glob, os, torch, torch_musa
from transformers import AutoModelForCausalLM, AutoTokenizer

snap = sorted(glob.glob(
    "/home/ubuntu/.cache/huggingface/hub/models--Qwen--Qwen2.5-7B-Instruct/snapshots/*"))[-1]
tok = AutoTokenizer.from_pretrained(snap, local_files_only=True)

t0 = time.time()
model = AutoModelForCausalLM.from_pretrained(
    snap, torch_dtype=torch.float16, local_files_only=True, low_cpu_mem_usage=True)
model.eval()
print(f"loaded in {time.time()-t0:.1f}s")

N_CPU = int(os.environ.get("N_CPU_LAYERS", "2"))
LM_ON_GPU = os.environ.get("LM_ON_GPU", "1") == "1"
KEEP_CPU = [f"model.layers.{i}" for i in range(28 - N_CPU, 28)]
for name, p in model.named_parameters():
    if (name.startswith("model.norm") or (not LM_ON_GPU and name.startswith("lm_head"))
            or any(name.startswith(k + ".") for k in KEEP_CPU)):
        p.data = p.data.float()

def _move(x, dev):
    if torch.is_tensor(x):
        return x.to(dev)
    if isinstance(x, (tuple, list)):
        return type(x)(_move(i, dev) for i in x)
    return x

def _in_cpu(mod, args, kwargs=None):          # with_kwargs=True -> must return both
    return (tuple(_move(x, "cpu") for x in args),
            {k: _move(v, "cpu") for k, v in (kwargs or {}).items()})

def _out_musa(mod, args, out):
    if isinstance(out, tuple):
        return (out[0].to("musa"),) + tuple(
            o.to("musa") if torch.is_tensor(o) else o for o in out[1:])
    return out.to("musa") if torch.is_tensor(out) else out

model.model.embed_tokens.to("musa")
for i, layer in enumerate(model.model.layers):
    if f"model.layers.{i}" in KEEP_CPU:
        layer.register_forward_pre_hook(_in_cpu, with_kwargs=True)
        layer.register_forward_hook(_out_musa)
    else:
        layer.to("musa")

model.model.rotary_emb.to("cpu")
_rot, _orig = model.model.rotary_emb, model.model.rotary_emb.forward
def _rot_f(h, p, *a, **kw):
    dev = h.device
    o = _orig(h.to("cpu"), p.to("cpu"), *a, **kw)
    return tuple(x.to(dev) if torch.is_tensor(x) else x for x in o)
_rot.forward = _rot_f

model.model.norm.register_forward_pre_hook(_in_cpu, with_kwargs=True)
model.model.norm.register_forward_hook(
    lambda m, a, o: o.to("musa").to(torch.float16) if LM_ON_GPU else o.to("musa"))
if LM_ON_GPU:
    model.lm_head.to("musa")
else:
    model.lm_head.register_forward_pre_hook(_in_cpu, with_kwargs=True)
torch.musa.synchronize()
print(f"KEEP_CPU={KEEP_CPU} lm_head={model.lm_head.weight.device} "
      f"VRAM={torch.musa.memory_allocated()/1e9:.2f}GB")

# --- decode-only timing (no generate() overhead) ---
ids = tok.apply_chat_template(
    [{"role": "user", "content": "hi"}], add_generation_prompt=True, return_tensors="pt").to("musa")
with torch.no_grad():
    o = model(ids, use_cache=True)
torch.musa.synchronize()
past, cur = o.past_key_values, o.logits[:, -1:].argmax(-1).to("musa")
N = 20
t0 = time.time()
with torch.no_grad():
    for _ in range(N):
        o = model(cur, past_key_values=past, use_cache=True)
        past, cur = o.past_key_values, o.logits[:, -1:].argmax(-1).to("musa")
torch.musa.synchronize()
print(f"decode: {N/(time.time()-t0):.2f} tok/s ({(time.time()-t0)/N*1000:.0f} ms/tok)")

# --- end-to-end generate ---
msgs = [{"role": "user", "content": "用一句话解释什么是 PCIe 的 LnkSta。"}]
inputs = tok(tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False),
             return_tensors="pt").to("musa")
t0 = time.time()
with torch.no_grad():
    out = model.generate(**inputs, max_new_tokens=64, do_sample=False,
                         pad_token_id=tok.eos_token_id)
torch.musa.synchronize()
dt = time.time() - t0
n = out.shape[1] - inputs["input_ids"].shape[1]
print(f"generate: {n} tok in {dt:.2f}s = {n/dt:.2f} tok/s")
print(tok.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True))
print(f"VRAM peak {torch.musa.max_memory_allocated()/1e9:.2f}GB")