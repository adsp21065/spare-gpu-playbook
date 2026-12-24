# spare-gpu-playbook

**闲置的算力卡（小脑）怎么给 agent 用。**

一台机器的主脑是你正在用的这个 LLM。它很贵、很吃显存、要联网。但机器上还插着几张
不用的老卡：一张 4GB 的 1050 Ti、一张 16GB 的摩尔 S80、也许还有 12GB 的 3060 或
24GB 的 A10。它们跑不动大模型，但**跑得动一堆小模型**：图像识别、语音、OCR、
embedding、分类、量化、事件打标……这些活不需要主脑干，也不该让主脑干。

> 这个仓库就是一份手册：**哪张卡能跑什么、怎么装、agent 怎么调它。**

⚠ 不是 benchmark 榜单。里面每个数字都标了「实测」还是「估的/没验证」。别把估的当实测。

## 仓库里有什么

| 目录 | 内容 |
|---|---|
| [docs/](docs/) | 手册正文（cards / agent-integration / musa-s80 / llama-cuda / dreamerv3） |
| [deploy-musa/](deploy-musa/) | S80 的安装/启动脚本 + `vlm-server.service` |
| [verify/musa/](verify/musa/) | S80 的验证套件（原作者的 `~/musa_test/`）：8 项验收、算子覆盖扫描、bench |
| [SKILL.md](SKILL.md) | 给 agent 装的一层壳（`hermes skills install <raw URL>`） |

| 文件 | 内容 |
|---|---|
| [SKILL.md](SKILL.md) | **给 agent 装的一层壳**（Hermes skill）：`hermes skills install <本仓库 SKILL.md 的 raw URL>` 即可 |
| [docs/cards.md](docs/cards.md) | **四张卡对照表**：显存 / 算力 / 能跑什么 / 放不进什么 |
| [docs/agent-integration.md](docs/agent-integration.md) | **agent 怎么用**：端点怎么开、怎么选卡、显存守卫、超时、失败回退 |
| [docs/musa-s80.md](docs/musa-s80.md) | 摩尔 MTT S80（MUSA 4.3.0 + torch_musa）安装的 6 个坑、已知短板 |
| [docs/llama-cuda.md](docs/llama-cuda.md) | GTX 1050 Ti 自编 llama.cpp（sm_61）；为什么 ollama 跑不了 |
| [docs/dreamerv3.md](docs/dreamerv3.md) | 一个"小脑"实例：世界模型（决策层）的环境与结果——含失败结论 |

## 三句话原则

1. **主脑不干的活给小脑。** 打标、分类、embedding、OCR、语音转写、图像描述——
   这些都是"不需要推理深度、只要模型小"的活。
2. **一卡一用、显存要留。** 4GB 卡上 llama-server 常驻 3.6GB 就别再挂别的；
   训练任务（要独占）必须和常驻推理服务串行。
3. **小脑的结论只是提示。** 小模型会错。它的输出必须进"候选"，不能直接变成动作。

## 起点：本机现役的四张卡

| 卡 | 显存 | 现在在跑什么 |
|---|---|---|
| GTX 1050 Ti | 4 GB | qwen3:4b（公告事件打标）、DreamerV3 训练（与前项互斥） |
| MTT S80 | 16 GB | Qwen2-VL-7B（识图，端口 8092） |
| RTX 3060 | 12 GB | （未部署，见 docs/cards.md 的能跑清单） |
| A10 | 24 GB | （未部署，见 docs/cards.md） |

## 许可

文档 MIT。各模型/框架的许可见各文档里的表（llama.cpp MIT、DreamerV3 MIT、Qwen 系 Apache-2.0）。