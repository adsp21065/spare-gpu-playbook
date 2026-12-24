import torch, torch_musa
free, total = torch.musa.mem_get_info()
print("free %.2f GB / total %.2f GB" % (free / 1e9, total / 1e9))
chunks = []
try:
    for i in range(20):
        chunks.append(torch.empty(1 << 30, dtype=torch.uint8, device="musa"))
        print(f"alloc {i+1} GiB OK")
except Exception as e:
    print("FAILED at", len(chunks), "GiB:", str(e)[:120])
print("held %.1f GiB" % len(chunks))