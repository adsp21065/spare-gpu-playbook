# 一个"小脑"实例：DreamerV3 世界模型（决策层）

这不是"能跑多少 token"的展示，是一个**真拿去干活的失败案例**——写出来是因为
失败的原因比成功更有用。

## 它是什么

DreamerV3（官方 JAX 实现，`danijar/dreamerv3`，MIT）。本仓库在
`embodied/envs/stock.py` 注册了 `task=stock` / `stock_train`，把 A 股指数日频数据
变成 RL 环境：动作 = 3 档仓位（0 / 半 / 满），奖励 = 仓位 × 次日收益（百分点）。

## 环境（踩过的坑）

| 项 | 值 |
|---|---|
| 代码 | https://github.com/danijar/dreamerv3（clone 到 `~/dreamerv3`，commit e01491f） |
| venv | `~/venvs/dreamer`，Python 3.12.3 |
| 依赖 | jax 0.4.33、jaxlib 0.4.33、**jax-cuda12-plugin 0.4.33 + jax-cuda12-pjrt**、**nvidia-cudnn-cu12 9.29**、optax 0.2.2 |
| 必须 | 缺 `nvidia-cudnn-cu12` 会报 `DNN init failed`——不是装了 jax 就行 |
| 设备 | `jax.devices()` → `[CudaDevice(id=0)]`（1050 Ti） |
| 显存 | 4GB 卡，训练期间与 llama-server **互斥** |

## 特征（14 维）

`data/worldmodel/daily.csv`，1229 行 × 14 列，2021-11-25 → 2026-12-18。

- 前 9 维指数：`ret1, ret1_sz, ret5, ret20, vol20, amt_ratio, dd, up, above_ma60`
- 后 5 维货币：`fx_level, fx_chg20, fx_pct250, spread_cn_us, spread_chg20`
- T+1 的 `next_ret` = 次日 `ret1`；fx_level 用当日中间价 **as-of 对齐**，
  特征只用当日及以前信息（防未来函数）

## 跑

```bash
cd ~/dreamerv3 && ~/venvs/dreamer/bin/python -m dreamerv3.main \
  --configs size1m --task stock_train --logdir ~/dwlog/stock_night \
  --run.steps 30000 --run.envs 4 --run.train_ratio 8 \
  --run.report_every 500 --run.save_every 5000 --run.log_every 500
```

## 结果（不好看，但要说清楚）

- 30000 步那次：episode 均值 **4.45** vs 「一直满仓」**5.93** → **没有超额**
- 早前 stock_night（29116 步 / 116 episode）：均值 2.96、中位 2.85、p10 -8.19、p90 15.28；
  满仓基线（250 天随机窗 1 万次）均值 4.73、中位 2.74、p10 -10.88、p90 21.96
- 差值 1.8 ≈ 1.5–2 个标准误（SE≈±1.1）→ **统计上分不开**
- 样本只有 1229 天 / 116 局，**未做 2026 样本外**

结论：**目前没有超额收益**；它输出的是**仓位**，不是价格预测。

## 教训（这才是要带走的）

1. **"能跑"和"有用"是两件事。** 30000 步 3 分钟就跑完了、rc=0、loss 也降了——
   但拿它对基线一比，没有优势。
2. **基线必须选"什么都不做"。** 这里基线是"一直满仓"；没有这个对照，
   一个均值 4.45 的模型看起来挺像回事。
3. **差异要看标准误。** 差 1.8、SE 1.1，就是分不开；别把噪声当能力。
4. **显存小不挡训练。** 4GB 卡上 30000 步 3 分钟（envs=4, train_ratio=8）——小卡做
   小实验完全够。**小卡干大活不行，干小活很行。**