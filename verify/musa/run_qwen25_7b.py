import time, glob, os, torch, torch_musa
from transformers import AutoModelForCausalLM, AutoTokenizer

snap = sorted(glob.glob(
    "/home/ubuntu/.cache/huggingface/hub/models--Qwen--Qwen2.5-7B-Instruct/snapshots/*"))[-1]
tok = AutoTokenizer.from_pretrained(snap, local_files_only=True)

t0 = time.time()
model = AutoModelForCausalLM.from_pretrained(
    snap, torch_dtype=torch.float16, local_files_only=True, low_cpu_mem_usage=True)
model.eval()
print(f"loaded to CPU in {time.time()-t0:.1f}s")

# number of trailing layers to keep on CPU (tunable: N_CPU_LAYERS=1)
N_CPU = int(os.environ.get("N_CPU_LAYERS", "1"))
LM_ON_GPU = os.environ.get("LM_ON_GPU", "1") == "1"
KEEP_CPU = [f"model.layers.{i}" for i in range(28 - N_CPU, 28)]
print("KEEP_CPU:", KEEP_CPU, "LM_ON_GPU:", LM_ON_GPU)

# CPU-bound weights -> fp32 (x86 fp16 GEMV is ~5x slower than fp32)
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

def _in_cpu(mod, args, kwargs=None):
    # registered with with_kwargs=True -> must ALWAYS return (args, kwargs)
    a = tuple(_move(x, "cpu") for x in args)
    kw = {k: _move(v, "cpu") for k, v in (kwargs or {}).items()}
    return a, kw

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

# rotary_emb is shared by GPU layers (need cos/sin on musa) and CPU layers
# (need them on cpu) -> wrap so the output lands on the same device as the
# hidden_states it was called with.
_rot = model.model.rotary_emb
_orig_rot_forward = _rot.forward

def _rot_forward(hidden_states, position_ids, *a, **kw):
    dev = hidden_states.device
    out = _orig_rot_forward(hidden_states.to("cpu"), position_ids.to("cpu"), *a, **kw)
    return tuple(o.to(dev) if torch.is_tensor(o) else o for o in out)

_rot.forward = _rot_forward
model.model.norm.register_forward_pre_hook(_in_cpu, with_kwargs=True)
model.model.norm.register_forward_hook(
    lambda m, a, o: o.to("musa").to(torch.float16) if LM_ON_GPU else o.to("musa"))
if LM_ON_GPU:
    model.lm_head.to("musa")
else:
    model.lm_head.register_forward_pre_hook(_in_cpu, with_kwargs=True)
torch.musa.synchronize()
print("lm_head:", model.lm_head.weight.device, model.lm_head.weight.dtype)
print("VRAM: %.2f GB" % (torch.musa.memory_allocated() / 1e9))

msgs = [{"role": "user", "content": "用一句话解释什么是 PCIe 的 LnkSta。"}]
inputs = tok(tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False),
             return_tensors="pt").to("musa")

t0 = time.time()
with torch.no_grad():
    out = model.generate(**inputs, max_new_tokens=48, do_sample=False,
                         pad_token_id=tok.eos_token_id)
torch.musa.synchronize()
dt = time.time() - t0
n = out.shape[1] - inputs["input_ids"].shape[1]
print(f"=== {n} tok in {dt:.2f}s = {n/dt:.1f} tok/s ===")
print(tok.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True))
print("VRAM peak: %.2f GB" % (torch.musa.max_memory_allocated() / 1e9))