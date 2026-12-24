import time, glob, torch, torch_musa
from transformers import AutoModelForCausalLM, AutoTokenizer
from accelerate import infer_auto_device_map, dispatch_model

snap = sorted(glob.glob(
    "/home/ubuntu/.cache/huggingface/hub/models--Qwen--Qwen2.5-7B-Instruct/snapshots/*"))[-1]
tok = AutoTokenizer.from_pretrained(snap, local_files_only=True)

model = AutoModelForCausalLM.from_pretrained(
    snap, torch_dtype=torch.float16, local_files_only=True, low_cpu_mem_usage=True)
model.eval()
dm = infer_auto_device_map(model, max_memory={0: "12.6GiB", "cpu": "30GiB"},
                           no_split_module_classes=["Qwen2DecoderLayer"])
model = dispatch_model(model, device_map=dm)

cpu_keys = sorted({k for k, v in dm.items() if v == "cpu"})
print("cpu:", cpu_keys)
# upcast cpu-resident weights to fp32 (x86 fp16 GEMV ~5x slower)
n = 0
for p in model.parameters():
    if p.device.type == "cpu" and p.dtype == torch.float16:
        p.data = p.data.float(); n += 1
print("upcast", n, "params to fp32")

ids = tok.apply_chat_template([{"role": "user", "content": "hi"}],
                              add_generation_prompt=True, return_tensors="pt").to("musa")

t0 = time.time()
with torch.no_grad():
    o = model(ids, use_cache=True)
torch.musa.synchronize()
print(f"prefill {ids.shape[1]} tok: {time.time()-t0:.2f}s")

past, cur = o.past_key_values, o.logits[:, -1:].argmax(-1)
for N in (3, 6):
    t0 = time.time()
    with torch.no_grad():
        for _ in range(N):
            o = model(cur, past_key_values=past, use_cache=True)
            past, cur = o.past_key_values, o.logits[:, -1:].argmax(-1)
    torch.musa.synchronize()
    print(f"decode N={N}: {(time.time()-t0)/N*1000:.0f} ms/tok = {N/(time.time()-t0):.2f} tok/s")