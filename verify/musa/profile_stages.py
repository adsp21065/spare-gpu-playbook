import time, glob, torch, torch_musa
from transformers import AutoModelForCausalLM, AutoTokenizer

snap = sorted(glob.glob(
    "/home/ubuntu/.cache/huggingface/hub/models--Qwen--Qwen2.5-7B-Instruct/snapshots/*"))[-1]
tok = AutoTokenizer.from_pretrained(snap, local_files_only=True)
model = AutoModelForCausalLM.from_pretrained(
    snap, torch_dtype=torch.float16, local_files_only=True, low_cpu_mem_usage=True).eval()
KEEP_CPU = ["model.layers.26", "model.layers.27"]
for name, p in model.named_parameters():
    if (name.startswith("lm_head") or name.startswith("model.norm")
            or any(name.startswith(k + ".") for k in KEEP_CPU)):
        p.data = p.data.float()
def _move(x, dev):
    if torch.is_tensor(x): return x.to(dev)
    if isinstance(x, (tuple, list)): return type(x)(_move(i, dev) for i in x)
    return x
def _in_cpu(mod, args, kwargs=None):
    return tuple(_move(x, "cpu") for x in args), {k: _move(v, "cpu") for k, v in (kwargs or {}).items()}
def _out_musa(mod, args, out):
    if isinstance(out, tuple):
        return (out[0].to("musa"),) + tuple(o.to("musa") if torch.is_tensor(o) else o for o in out[1:])
    return out.to("musa") if torch.is_tensor(out) else out
model.model.embed_tokens.to("musa")
for i, layer in enumerate(model.model.layers):
    if f"model.layers.{i}" in KEEP_CPU:
        layer.register_forward_pre_hook(_in_cpu, with_kwargs=True)
        layer.register_forward_hook(_out_musa)
    else:
        layer.to("musa")
model.model.rotary_emb.to("cpu")
_rot = model.model.rotary_emb; _orig = _rot.forward
def _rot_f(h, p, *a, **kw):
    dev = h.device
    o = _orig(h.to("cpu"), p.to("cpu"), *a, **kw)
    return tuple(x.to(dev) if torch.is_tensor(x) else x for x in o)
_rot.forward = _rot_f
model.model.norm.register_forward_pre_hook(_in_cpu, with_kwargs=True)
model.model.norm.register_forward_hook(lambda m, a, o: o.to("musa"))
model.lm_head.register_forward_pre_hook(_in_cpu, with_kwargs=True)

# per-stage timing with forward hooks
stamps = []
def tmark(tag):
    def f(mod, args, out):
        stamps.append((tag, time.time()))
    return f
model.model.layers[0].register_forward_pre_hook(lambda m, a: stamps.append(("l0_start", time.time())))
model.model.layers[23].register_forward_hook(lambda m, a, o: stamps.append(("l23_end", time.time())))
model.model.layers[26].register_forward_pre_hook(lambda m, a, k=None: stamps.append(("l26_start", time.time())), with_kwargs=True)
model.model.layers[27].register_forward_hook(lambda m, a, o: stamps.append(("l27_end", time.time())))
model.lm_head.register_forward_hook(lambda m, a, o: stamps.append(("lm_end", time.time())))

ids = tok.apply_chat_template([{"role": "user", "content": "hi"}],
                              add_generation_prompt=True, return_tensors="pt").to("musa")
with torch.no_grad():
    o = model(ids, use_cache=True)
torch.musa.synchronize()
past, cur = o.past_key_values, o.logits[:, -1:].argmax(-1).to("musa")

for step in range(3):
    stamps.clear()
    t0 = time.time()
    with torch.no_grad():
        o = model(cur, past_key_values=past, use_cache=True)
        past, cur = o.past_key_values, o.logits[:, -1:].argmax(-1).to("musa")
    torch.musa.synchronize()
    print(f"step {step}: total {(time.time()-t0)*1000:.0f} ms")
    prev = t0
    for tag, t in stamps:
        print(f"    {tag:10s} +{(t-prev)*1000:7.1f} ms")
        prev = t
    print(f"    {'tail':10s} +{(time.time()-prev)*1000:7.1f} ms")