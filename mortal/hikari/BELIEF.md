# 训练信念头 / 价值头，让搜索真正用上它们

从 zeus 等 Mortal 权重继承来的 HikariNet，信念头（对手手牌张数、听牌、待牌）、价值头和神谕 critic 都是随机的，
所以 PR #2 的搜索只能均匀采样世界、也不能提前截断 rollout。这里补上：

| 文件 | 作用 |
| --- | --- |
| `model.py` 的 `BeliefAdapter`（`belief_tap='tiles'`） | 从 Mortal 残差主干**压平之前**的 34 牌种特征图读出信念：2 层小 Transformer（34 个牌种 token + 1 个由策略特征初始化的全局 token），约 0.63M 参数。原来的信念头只能从 1024 维策略特征里挤出 3×34 个按牌种的答案，太窄 |
| `belief_train.py` | 只训练信念 / 价值 / 名次头和神谕 critic。默认**冻结主干和策略头**（`requires_grad=False`，BN 保持 eval），训练结束时断言探针批次上的策略 logits 与起点逐位相同；`--trunk-lr 1e-6` 可以微调主干，同时用 KL 拉住起点策略，并报告一致率 / KL |
| `belief_eval.py` | 校准评估：手牌张数 NLL 和 MAE（对比按牌种频率的常数基线）、听牌 NLL / Brier / AUC / ECE、待牌 top-1/3/5 命中和召回、待牌 AUC、放铳预测（每张合法打牌的风险 `1 − Π_j(1 − P(听牌_j)·P(待牌_jt))`，标签为「有非振听听牌家等这张」）的 AUC / NLL / ECE，策略所选牌的实际与预测放铳率、风险最低的牌的放铳率、价值 MSE |
| `search.py` | ① **信念采样器**：一般手牌按「剩余期望张数」`E[(N_k − 已抽)^+]` 逐张抽取，信念认为对手没有的牌几乎不会抽到；听牌手先生成多个合法候选，再按待牌头概率重采样；`--belief expected` 保留旧做法作对照。② **截断**：`max_depth` 步后用价值头（自己的观测）或 `cutoff='critic'`（神谕 critic，看得到采样世界的全部手牌和牌山，确定化 rollout 里正好可用）估值。③ `value_scale_for` 按 checkpoint 里记录的价值目标自动换算量纲（得点 1 万点单位 ↔ 搜索的千点，或 GRP 名次分；pts 不一致直接报错） |
| 振听头 + 温度缩放 | 适配头额外输出「听牌时是否振听」，放铳风险乘上 `1 − P(振听)`（振听家不会被荣和）。训练结束后在验证牌谱上对手牌 / 听牌 / 待牌 / 振听四组 logits 各拟合一个温度（Guo et al. 2017），只改善概率校准、不改变任何排序；温度存在 checkpoint 里，搜索采样直接用校准后的概率。`--no-calibrate` 关闭 |
| `search_bench.py` | 在同一批关键决策上比较不同搜索设置的延迟、rollout 步数，以及截断和完整 rollout 的选择一致率 |

## 运行命令（在 `mortal` 目录，Windows cmd 下把行尾 `\` 换成 `^`）

**1. 生成教师自对弈牌谱**（日志里写有牌局种子，神谕标签是精确的）。约 600 个种子 = 2,400 个半庄 ≈ 400 万个样本：

```bash
python -m hikari.train -c hikari/config.4090.toml gen-teacher --teacher ensemble --seeds 600 --out runs/belief_games
# 或只用 zeus：--teacher mortal:D:/majhongai/models/zeus.pth
```

**2. 训练头**（主干冻结，策略不变）。有 GRP 时价值头学「期望名次分变化」，和 `--grp` 搜索一致；没有就去掉 `--grp --pts`，价值头学得点变化：

```bash
python -m hikari.belief_train --mortal D:/majhongai/models/zeus.pth \
    --logs "runs/belief_games/*.json.gz" --out runs/belief/zeus_belief.pth \
    --grp runs/hikari_4090/grp.pth --pts 6,3,0,-9 \
    --steps 20000 --batch-size 512 --device cuda --num-workers 4
```

也可以从已有的 Hikari checkpoint 出发：`--ckpt runs/hikari_4090/bc_ema.pth`（会自动补上 BeliefAdapter）。
日志和每 5,000 步的验证报告写在 `runs/belief/zeus_belief.metrics.jsonl`。

**3. 校准报告**（和未训练的头对比）：

```bash
python -m hikari.belief_eval --ckpt runs/belief/zeus_belief.pth --baseline-mortal D:/majhongai/models/zeus.pth \
    --logs "runs/belief_games/*.json.gz" --val-split 0.05 --max-samples 100000 --device cuda --json runs/belief/calib.json
```

`--val-split 0.05` 只评估训练时按文件留出的那 5%（和 `belief_train --val-frac 0.05` 的默认值、默认种子一致），
不会把训练过的牌谱算进去。注意 `gen-teacher` 的种子是固定的，再跑一次 `gen-teacher --seeds 50` 得到的是**同样的**牌局，不能当验证集。

**4. 截断的延迟 / 一致性**：

```bash
python -m hikari.search_bench --ckpt runs/belief/zeus_belief.pth --device cuda --positions 60 --worlds 16 \
    --settings full,depth8,depth16,depth8-critic,depth16-critic --grp runs/hikari_4090/grp.pth
```

**5. 搜索对弈评测**（对比 PR #2 的 `--belief uniform` 完整 rollout）：

```bash
python -m hikari.search_eval --ckpt runs/belief/zeus_belief.pth --seeds 50 --device cuda \
    --belief model --max-depth 16 --cutoff critic --grp runs/hikari_4090/grp.pth
```

## 判断信念头是否「可用」的参考线

* 听牌 AUC ≥ 0.85、ECE ≤ 0.02；
* 听牌家待牌 top-3 命中 ≥ 0.6（随机约 0.15）；
* 放铳 AUC ≥ 0.85，且「风险最低的牌」的放铳率明显低于平均；
* 手牌张数 NLL 明显低于频率基线。

达不到时先加数据（更多种子），再考虑 `--belief-depth 3` 或 `--trunk-lr 1e-6`（看报告里的策略一致率，低于 0.99 就调小）。
`search_bench` 里截断设置相对 `full` 的选择一致率应在 0.8 以上，否则把 `max_depth` 调大。

## 本地验证（CPU，极小模型）

* `python -m pytest hikari/ -q`：41 个测试全部通过（新增 `test_belief.py` 11 个、`test_belief_eval.py` 3 个），包括：
  冻结训练后主干和策略头权重与 Mortal checkpoint 完全相同；`--trunk-lr 1e-6` 时策略一致率 > 0.95；
  信念采样器按张数分布抽牌、听牌采样偏向待牌头相信的牌；用模型信念采样的世界重放后观测与真实观测逐位一致；
  value / critic 截断；量纲换算和不匹配时报错。
* 随机初始化的小模型（16 通道 × 2 块）在 12 局教师牌谱上冻结训练 300 步：听牌 AUC 0.93、待牌 top-3 0.88、放铳 AUC 0.97、
  手牌 NLL 0.580（基线 0.605）。这只说明流程是通的，真实数字要在 zeus 上跑。
* `search_bench`（CPU，8 个世界，12 个决策）：完整 rollout 平均 81 步、1,240 ms；8 步截断 184 ms，critic 截断 161 ms，16 步 334 ms，
  即 **6–8 倍提速**。小模型没有学过，所以和完整 rollout 的一致率（0.58–0.83）没有参考意义。

## 已知限制

* 温度是在验证牌谱上拟合的，同一批牌谱上的 NLL / ECE 会略偏乐观；AUC、top-k 不受影响。
* 价值头在 rollout 中途的局面上估值，但训练样本只来自决策点；critic 截断不受这个影响。
* 教师自对弈里的对手是老师本身，对其它风格的对手，信念会有偏差。
