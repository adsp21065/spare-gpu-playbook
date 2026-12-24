# agent 怎么用这些卡

这是本仓库的核心。上面 `cards.md` 说的是"能跑什么"，这里说**怎么接、怎么调、什么时候别调**。

## 1. 形态：小脑只暴露 HTTP，不暴露代码

每张卡上的模型都开成一个 OpenAI 兼容端点（llama.cpp `llama-server`），agent 只写 URL。

```
GTX 1050 Ti  127.0.0.1:8089  /v1/completions   qwen3:4b   打标/分类
MTT S80      0.0.0.0:8092    /v1/chat/completions  Qwen2-VL-7B  识图
（未部署）    3060 / A10 按 cards.md 挑完再开
```

好处：换卡不动 agent 代码；不在这台机器上也能调（内网）；挂了只是 URL 不通。

**安全**：这些端点默认**无鉴权**，只绑 `127.0.0.1` 或内网；别暴露到公网。

## 2. 调用：`/v1/completions` 而不是 chat

qwen3:4b 这类思考型小模型的 chat 模板会吐很长的 think 段（实测 60 token 的答案会变
870 token）。优先用 **prompt 续写**：

```python
import json, urllib.request

def ask(prompt, url="http://127.0.0.1:8089/v1/completions",
        n_predict=64, max_timeout=20):
    body = {"prompt": prompt, "n_predict": n_predict, "temperature": 0}
    req = urllib.request.Request(url, data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=max_timeout) as r:
        return json.load(r)["choices"][0]["text"]
```

要 chat 接口就关思考流（启动参数）：
`--chat-template-kwargs '{"enable_thinking":false}' --reasoning-format none`

## 3. 铁律：数字归 Python，小脑只做定性

这是踩出来的。**别让小模型抄数字。** qwen3:4b 会把 `spread` 抄成 `cn10y`、把
`high_risk_notice` 抄成股票代码。

正确分工：
- **数值**（涨跌幅、分位、计数、金额）→ Python 算
- **定性**（"今天有风险点吗""这条公告算不算利空"）→ 小脑

```python
# 好：先算后问
vars = numeric_vars()                 # Python 算好的数字
watch = ask("以下是数字 ... 风险点是什么？")   # 小脑只挑风险点
# 坏：
# watch = ask("今天是 3586 点，涨跌 ...")   # 小脑会抄错
```

## 4. 显存独占：会撞的两种任务

显存一卡一次只能一个模型。**同一张卡上的常驻服务和训练必须串行**：

```bash
# 训练要独占 → 先停常驻推理
systemctl --user stop  qwen-llama-server.service
timeout $((MAXMIN*60)) python -m train   # 4GB 卡上 DreamerV3 要 4GB
systemctl --user start qwen-llama-server.service   # 训练完立刻起回来
curl -s http://127.0.0.1:8089/health                # 必须验，别假设它起来了
```

连跑几天不看的话：超时/崩溃路径也要重启服务（放 systemd `Restart=on-failure`，
不要只写在脚本里）。

## 5. 守卫与降级

调用前先问一下活不活，**不活就降级，不要重试到超时**：

```python
def alive(url):
    try:
        urllib.request.urlopen(url.rsplit("/v1", 1)[0] + "/health", timeout=2)
        return True
    except Exception:
        return False

if alive(URL):
    tag = ask(prompt)          # 走模型
else:
    tag = rule_layer(text)     # 规则层兜底，跳过模型
```

规则层（关键词正则）先跑、模型只补模糊条 —— 这样模型挂了整个流程不挂。
参考实现：[China_stock_regression_check](https://github.com/adsp21065/China_stock_regression_check)
的 `tools/notice_tag.py`（19 条规则 + LLM 兜底）。

**容错**：`temperature=0`、`n_predict` 卡上限（别看它写 800）；
大输入分块；并发别超 `-np`（本机 `-np 4`，实测约 0.62s/条）。

## 6. 该不该调：什么时候不用小脑

| 场景 | 用什么 |
|---|---|
| 需要推理深度（多步、约数、解释） | 主脑 |
| 需要抄准数字 | Python |
| 批量分类 / 打标 / 判一条文本是利空还是中性 | 小脑 |
| 识图 / OCR | 小脑（VLM） |
| embedding / 检索 | 小脑（bge-m3 等） |
| 需要 27B 级质量 | A10 + Qwen3.5-27B Q4 |
| 一句一句话术润色 | 不值得调小脑，主脑自己写 |

判断标准很简单：**这活要不要"聪明"？** 只要"看一眼就知道"的，给小脑。
它成本低、离线、不吃主脑上下文 —— 但输出只能进"候选"，**不能直接变动作**。

## 7. 别做的事

- 不要用 ollama 引擎去跑 sm_61 的卡（ollama 的 libggml-cuda 只编到 sm_100/sm_120，
  会静默掉回 CPU）。自己在 CUDA 上编 llama.cpp，见 `llama-cuda.md`。
- 不要在小显存卡上开大 context（4GB 卡上 `-c 8192 -np 4` 已是上限，会 OOM）。
- 不要把 `--host 0.0.0.0` 开在无鉴权又对公网的机器上。
- 不要因为"能跑"就真拿小模型当决策源：它给的只是**提示**。