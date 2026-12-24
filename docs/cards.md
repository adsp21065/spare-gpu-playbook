# 四张卡能跑什么

数字一律是 HuggingFace API 报的**文件字节数**（`?blobs=true` 的 `siblings[].size`），不是估的。
KV cache 另算，所以每档都留了余量（留 ≥2GB）。

| 卡 | 显存 | 算力 / 后端 | 能跑 | 勉强 | 放不进 |
|---|---|---|---|---|---|
| **GTX 1050 Ti** | 4 GB | sm_61 / CUDA（自编 llama.cpp） | Qwen3.5-0.8B 全档；2B ≤Q6_K (1.57GB)；**4B Q4_K_M 2.74GB**（本机现役：qwen3:4b Q4_K_M 2.5GB @25 tok/s）；9B 只有 UD-IQ2_XXS 3.19GB | 9B Q3_K_M 4.67GB | 9B Q4_K_M 5.68GB+；任何 MoE |
| **RTX 3060** | 12 GB（8G 版另算） | sm_86 / CUDA，fp16 快 | Qwen3.5-9B Q6_K 7.46GB / Q8_0 9.53GB；4B 全档；27B UD-IQ2_XXS 8.57GB（能跑但很慢） | 27B IQ4_XS 14.98GB（挤） | 35B-A3B 最小 11.39GB，无 KV 余量 |
| **A10** | 24 GB（约 23GB 可用） | sm_86 / CUDA，**无原生 FP8** | Qwen3.5-9B Q8_0 9.53GB；**27B Q4_K_M 16.74GB**；35B-A3B UD-Q3_K_XL 16.60GB / UD-IQ4_XS 17.49GB（3B 激活，出字快） | 35B-A3B Q4_K_M 22.02GB（KV 砍到 8k）；27B Q5_K_M 19.61GB | 35B-A3B BF16 69.4GB；27B Q6 22.45GB+KV；官方 FP8 仓在 sm86 上退化成 BF16 体积 |
| **摩尔 MTT S80** | 16 GB | CC 2.1 / MUSA 4.3.0 + torch_musa 2.5.0；llama.cpp `GGML_MUSA=ON` | **Qwen2-VL-7B 已实测跑通**（占 12.2GB，端口 8092）；Qwen3.5-9B Q4_K_M 5.68 / Q5_K_M 6.58 / Q6 7.46 理论可行；4B 全档 | Qwen3.5-9B Q8_0 9.53（没试过）；27B IQ4_XS 14.98（太满） | 35B-A3B 最小 10.66GB+；**bf16 完全不可用**（muDNN err 98） |

## 按"想干什么活"反查

| 想干的活 | 用哪张卡 | 用什么 |
|---|---|---|
| 中文文本打标/分类（公告、标题） | 1050 Ti | qwen3:4b Q4_K_M（本机实测 25 tok/s，2.5GB） |
| 识图 / 看图说话 | S80 | Qwen2-VL-7B-Instruct GGUF（本机实测跑通，占 12.2GB） |
| 文本 embedding（检索/记忆） | 任一 ≥4GB 卡 | bge-m3（1.2GB）或 qwen3-embedding:0.6b（639MB） |
| 要 27B 级推理质量 | A10 | Qwen3.5-27B Q4_K_M 16.74GB（甜点） |
| 便宜主力，9B 够用 | 3060 | Qwen3.5-9B Q8_0 9.53GB |
| 小到能塞 4GB 的任意通用对话 | 1050 Ti | Qwen3.5-4B Q4_K_M 2.74GB / 2B 或 0.8B |

## 显存里除了权重还要什么

- **KV cache**：16k context 下 9B 约 1–2GB，27B 更多。所以 12GB 卡上 9B Q8 已经是顶。
- 想省 KV 就 `-ctk q8_0 -ctv q8_0`。
- 常驻服务（llama-server）会**一直占着显存**，不是用时才占。1050 Ti 上 llama-server
  常驻 3667 MiB / 4096 MiB —— 装第二个模型之前先算这笔账。

## 不确定 / 没验证的部分

- S80 那行只有 **Qwen2-VL-7B 实测**；Qwen3.5-9B Q4 在 S80 上**还没加载过**。
- "勉强"那两档（A10 的 35B-A3B Q4_K_M、3060 的 27B IQ4）要压 context 或明显变慢，别当默认。
- 3060 默认按 12GB 版算；8GB 版每档都要降一档（9B 只能 Q4_K_M 5.68GB，27B 完全放不进）。