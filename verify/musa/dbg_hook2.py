import torch, glob
from transformers import AutoModelForCausalLM

snap = sorted(glob.glob(
    "/home/ubuntu/.cache/huggingface/hub/models--Qwen--Qwen2.5-7B-Instruct/snapshots/*"))[-1]
model = AutoModelForCausalLM.from_pretrained(
    snap, torch_dtype=torch.float16, local_files_only=True, low_cpu_mem_usage=True).eval()

def show(mod, args, kwargs=None):
    print("ARGS:", [(type(a).__name__, getattr(a, "device", None),
                     tuple(a.shape) if torch.is_tensor(a) else None) for a in args])
    if kwargs:
        print("KW:", {k: (getattr(v, "device", type(v).__name__)) for k, v in kwargs.items()})
    return None
model.model.layers[26].register_forward_pre_hook(show)
cl = model.model.layers[26]
print("calling layer 26 directly with rot on cpu")
ids = torch.randint(0, 100, (1, 4))
with torch.no_grad():
    try:
        model(ids)
    except Exception as e:
        print("ERR", str(e)[:200])