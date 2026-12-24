---
name: spare-gpu-playbook
description: Use when you have idle/spare GPUs (GTX 1050 Ti 4GB, RTX 3060 12GB, A10 24GB, MTT S80 16GB) and want an agent to put them to work as "small brains" — picking which small model fits which card, exposing it as an OpenAI-compatible endpoint, guarding VRAM, and deciding when NOT to call it. Also covers llama.cpp sm_61 builds, the MUSA/S80 install pitfalls, and one failed world-model case.
version: 1.0.0
author: adsp21065
license: MIT
metadata:
  hermes:
    tags: [gpu, idle-gpu, small-models, vllm-alternative, llamacpp, musa, mtt-s80, agent-infra]
    related_skills: [llm-model-selection-gpu-fit, llama-cpp, local-llm-workstation]
---

# spare-gpu-playbook

闲置的算力卡（小脑）怎么给 agent 用。**本文件只是入口；内容在 `docs/`，改内容去改 md。**

## 何时用

- 手头有多张不用的老卡（1050 Ti 4GB / 3060 12GB / A10 24GB / MTT S80 16GB），
  想知道它们还能干点什么
- 要给 agent 挂一个"小脑"服务（打标/分类/识图/embedding），不知道选什么模型、怎么开端点
- 遇到 相关问题：sm_61 上 ollama 用不了、S80 的 bf16 报错、显存被常驻服务占满
- 要复核"这张卡能不能跑这个模型"（按字节数和 KV 余量，不按参数量拍脑袋）

## 去哪看（按问题找文件）

| 问题 | 文件 |
|---|---|
| 这张卡能跑什么？反向查"想干的活用什么" | [docs/cards.md](docs/cards.md) |
| agent 怎么接、怎么降级、什么别调（**核心**） | [docs/agent-integration.md](docs/agent-integration.md) |
| 摩尔 MTT S80 的 6 个安装坑、CC2.1 短板 | [docs/musa-s80.md](docs/musa-s80.md) |
| GTX 1050 Ti 自编 llama.cpp（sm_61） | [docs/llama-cuda.md](docs/llama-cuda.md) |
| 一个失败案例：DreamerV3 世界模型（无超额） | [docs/dreamerv3.md](docs/dreamerv3.md) |

## 七条铁律（先记住这七条，细节再看 docs）

1. **小脑只暴露 HTTP**（每卡一个 llama-server，OpenAI 兼容）；agent 只写 URL，换卡不动代码。
   默认无鉴权 → 绑 127.0.0.1 或内网，别对公网开 0.0.0.0。
2. **用 `/v1/completions` 不用 chat**：思考型小模型 chat 模板会把 60 token 的答案吐成 870。
   要 chat 就 `--chat-template-kwargs '{"enable_thinking":false}' --reasoning-format none`。
3. **数字归 Python，小脑只做定性**：qwen3:4b 会把 spread 抄成 cn10y、把 high_risk_notice
   抄成股票代码。数值自己算，模型只答"风险点是什么"。
4. **显存独占靠串行**：训练前 `systemctl --user stop qwen-llama-server`，跑完 `start` 且
   **必须 curl /health 验**；restart 放 systemd `Restart=on-failure`，别只写在脚本里。
5. **先问 /health 再调用，不活就降级**：规则层先跑、模型只补模糊条；挂了整个流程不挂。
6. **什么该调什么不调**：只要"看一眼就知道"的给（打标/分类/识图/embedding）；
   要多步推理、要抄准数字的给主脑或 Python。输出只进候选，**不能直接变动作**。
7. **别做**：用 ollama 跑 sm_61（libggml-cuda 只编到 sm_100/sm_120，会静默掉 CPU）；
   4GB 卡上开大 context（`-c 8192 -np 4` 已是上限）；无鉴权对公网；拿小模型当决策源。

## 怎么装这个 skill

```bash
hermes skills install https://raw.githubusercontent.com/adsp21065/spare-gpu-playbook/main/SKILL.md
```

或者直接 clone 仓库读 `docs/`。

## 许可

文档 MIT。各模型/框架许可：llama.cpp MIT、DreamerV3 MIT、Qwen 系 Apache-2.0。