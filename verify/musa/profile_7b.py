import time, glob, torch, torch_musa
from transformers import AutoModelForCausalLM, AutoTokenizer

snap = sorted(glob.glob(
    "/home/ubuntu/.cache/huggingface/hub/models--Qwen--Qwen2.5-7B-Instruct/snapshots/*"))[-1]
tok = AutoTokenizer.from_pretrained(snap, local_files_only=True)
model = AutoModelForCausalLM.from_pretrained(
    snap, torch_dtype=torch.float16, local_files_only=True,
    device_map="auto", max_memory={0: "12.6GiB", "cpu": "30GiB"})
model.eval()
print("threads:", torch.get_num_threads(), "| cpu offloaded:",
      [k for k, v in model.hf_device_map.items() if v == "cpu"])

# single-token decode simulation: run full model forward 10 times at seq_len 1
ids = tok.apply_chat_template([{"role": "user", "content": "hi"}],
                              add_generation_prompt=True, return_tensors="pt").to("musa")
t0 = time.time()
with torch.no_grad():
    o = model(ids, use_cache=True)
torch.musa.synchronize()
print(f"prefill {ids.shape[1]} tok: {time.time()-t0:.2f}s")

past = o.past_key_values
cur = o.logits[:, -1:].argmax(-1)
t0 = time.time()
N = 8
with torch.no_grad():
    for _ in range(N):
        o = model(cur, past_key_values=past, use_cache=True)
        past = o.past_key_values
        cur = o.logits[:, -1:].argmax(-1)
torch.musa.synchronize()
print(f"decode: {(time.time()-t0)/N*1000:.0f} ms/token = {N/(time.time()-t0):.2f} tok/s")