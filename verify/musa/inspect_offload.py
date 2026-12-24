import torch, glob
from transformers import AutoModelForCausalLM
snap = sorted(glob.glob(
    "/home/ubuntu/.cache/huggingface/hub/models--Qwen--Qwen2.5-7B-Instruct/snapshots/*"))[-1]
model = AutoModelForCausalLM.from_pretrained(
    snap, torch_dtype=torch.float16, local_files_only=True,
    device_map="auto", max_memory={0: "12.6GiB", "cpu": "30GiB"})
for name in ("model.layers.24.self_attn.q_proj.weight", "lm_head.weight", "model.norm.weight"):
    p = dict(model.named_parameters())[name]
    print(name, "| dtype", p.dtype, "| device", p.device)
print("--- offload module device:", model.model.layers[24].self_attn.q_proj.weight.device)
print("hf_device_map keys sample:", [(k, v) for k, v in model.hf_device_map.items() if k.startswith("model.layers.2")][:6])