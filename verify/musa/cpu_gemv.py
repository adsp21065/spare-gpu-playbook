import torch, time
# how slow is CPU fp16 GEMV vs fp32? (lm_head is 152064 x 3584 = 545M params)
for dt in (torch.float16, torch.bfloat16, torch.float32):
    w = torch.randn(4096, 3584, dtype=dt)   # scaled-down proxy
    x = torch.randn(1, 3584, dtype=dt)
    for _ in range(2):
        w @ x.T
    t0 = time.time()
    for _ in range(10):
        w @ x.T
    ms = (time.time() - t0) / 10 * 1000
    print(f"CPU {str(dt):16s} 4096x3584 GEMV: {ms:.1f} ms  -> lm_head (152064 rows) ~{ms*152064/4096:.0f} ms")

print("threads:", torch.get_num_threads())