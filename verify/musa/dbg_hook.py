import torch, glob
from transformers import AutoModelForCausalLM

snap = sorted(glob.glob(
    "/home/ubuntu/.cache/huggingface/hub/models--Qwen--Qwen2.5-7B-Instruct/snapshots/*"))[-1]
model = AutoModelForCausalLM.from_pretrained(
    snap, torch_dtype=torch.float16, local_files_only=True, low_cpu_mem_usage=True)
model.eval()

KEEP_CPU = ["model.layers.26", "model.layers.27"]
for p in model.parameters():
    pass
print("rotary dtype/dev:", model.model.rotary_emb.inv_freq.dtype,
      model.model.rotary_emb.inv_freq.device)
print("model.rotary_emb exists on:", hasattr(model.model, "rotary_emb"))
print("layer26 fwd params:", [n for n, _ in model.model.layers[26].named_children()])

fired = []
def h(mod, args, kwargs=None):
    fired.append((mod.__class__.__name__, "hook"))
    return None
model.model.layers[26].register_forward_pre_hook(h)

ids = torch.randint(0, 1000, (1, 4))
with torch.no_grad():
    model(ids)
print("hook fired:", fired)