"""Qwen2-VL-7B-Instruct on MTT S80 (fp16, torch_musa) — schematic understanding.
Visual encoder on GPU; last N_CPU LLM layers on CPU in fp32; lm_head on GPU.
Env: N_CPU_LAYERS (default 3), IMG, PROMPT
"""
import time, glob, os, sys, torch, torch_musa
from transformers import AutoProcessor, Qwen2VLForConditionalGeneration
from PIL import Image

snap = sorted(glob.glob(
    "/home/ubuntu/.cache/huggingface/hub/models--Qwen--Qwen2-VL-7B-Instruct/snapshots/*"))[-1]
proc = AutoProcessor.from_pretrained(snap, local_files_only=True)

t0 = time.time()
model = Qwen2VLForConditionalGeneration.from_pretrained(
    snap, torch_dtype=torch.float16, local_files_only=True, low_cpu_mem_usage=True)
model.eval()
print(f"loaded in {time.time()-t0:.1f}s", flush=True)
print("top-level:", [n for n, _ in model.named_children()], flush=True)
print("visual types:", {type(m).__name__ for m in model.visual.modules()} if hasattr(model, "visual") else "n/a", flush=True)

N_CPU = int(os.environ.get("N_CPU_LAYERS", "3"))
lm = model.model                              # Qwen2VLModel
layers = lm.layers
KEEP_CPU = [f"model.layers.{i}" for i in range(len(layers) - N_CPU, len(layers))]
print("KEEP_CPU:", KEEP_CPU, flush=True)

for name, p in model.named_parameters():
    if name.startswith("model.norm") or any(name.startswith(k + ".") for k in KEEP_CPU):
        p.data = p.data.float()

def _move(x, dev):
    if torch.is_tensor(x):
        return x.to(dev)
    if isinstance(x, (tuple, list)):
        return type(x)(_move(i, dev) for i in x)
    return x

def _in_cpu(mod, args, kwargs=None):
    return (tuple(_move(x, "cpu") for x in args),
            {k: _move(v, "cpu") for k, v in (kwargs or {}).items()})

def _out_musa(mod, args, out):
    if isinstance(out, tuple):
        return (out[0].to("musa"),) + tuple(
            o.to("musa") if torch.is_tensor(o) else o for o in out[1:])
    return out.to("musa") if torch.is_tensor(out) else out

# everything to GPU first
V_ON_CPU = os.environ.get("VISUAL_ON_CPU", "0") == "1"
if V_ON_CPU:
    model.visual.to("cpu")
else:
    model.visual.to("musa")
lm.embed_tokens.to("musa")
for i, layer in enumerate(layers):
    if f"model.layers.{i}" in KEEP_CPU:
        layer.register_forward_pre_hook(_in_cpu, with_kwargs=True)
        layer.register_forward_hook(_out_musa)
    else:
        layer.to("musa")
lm.norm.register_forward_pre_hook(_in_cpu, with_kwargs=True)
lm.norm.register_forward_hook(lambda m, a, o: o.to("musa").to(torch.float16))
if V_ON_CPU:
    # visual output must land on musa where the text model scatters it
    def _v_out(mod, args, out):
        if torch.is_tensor(out):
            return out.to("musa")
        if isinstance(out, (tuple, list)):
            return type(out)(o.to("musa") if torch.is_tensor(o) else o for o in out)
        return out
    model.visual.register_forward_hook(_v_out)
model.lm_head.to("musa")
# rotary_emb (if any) shared
rot = getattr(lm, "rotary_emb", None)
if rot is not None:
    rot.to("cpu")
    _orig = rot.forward
    def _rot_f(h, *a, **kw):
        dev = h.device
        o = _orig(_move(h, "cpu"), *_move(a, "cpu"), **{k: _move(v, "cpu") for k, v in kw.items()})
        return tuple(x.to(dev) if torch.is_tensor(x) else x for x in o)
    rot.forward = _rot_f

torch.musa.synchronize()
print(f"VRAM {torch.musa.memory_allocated()/1e9:.2f}GB", flush=True)

img_path = os.environ.get("IMG", "/home/ubuntu/tmp/sch_before.png")
prompt = os.environ.get("PROMPT", "这张原理图的主控芯片型号是什么？用一句话回答。")
print("IMG:", img_path, "size:", Image.open(img_path).size, flush=True)

messages = [{"role": "user", "content": [
    {"type": "image"}, {"type": "text", "text": prompt}]}]
text = proc.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
im = Image.open(img_path).convert("RGB")
max_side = int(os.environ.get("MAX_SIDE", "1000"))
if max(im.size) > max_side:
    s = max_side / max(im.size)
    im = im.resize((int(im.size[0] * s), int(im.size[1] * s)), Image.LANCZOS)
print("resized to", im.size, flush=True)
inputs = proc(text=[text], images=[im], return_tensors="pt")
# input_ids/attention_mask must be on musa; pixel_values on the visual's device
inputs = {k: (v.to("cpu") if (V_ON_CPU and k == "pixel_values") else
              (_move(v, "musa") if torch.is_tensor(v) else v)) for k, v in inputs.items()}
print("pixel_values:", inputs["pixel_values"].shape, flush=True)

t0 = time.time()
with torch.no_grad():
    out = model.generate(**inputs, max_new_tokens=int(os.environ.get("MAXTOK", "128")),
                         do_sample=False, temperature=None, top_p=None)
torch.musa.synchronize()
dt = time.time() - t0
n = out.shape[1] - inputs["input_ids"].shape[1]
print(f"=== {n} tok in {dt:.1f}s = {n/dt:.2f} tok/s ===")
print(proc.batch_decode(out[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)[0])
print(f"peak VRAM {torch.musa.max_memory_allocated()/1e9:.2f}GB")