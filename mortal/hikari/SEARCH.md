# Hikari 推理时搜索

`hikari/search.py` 在关键决策上做**基于信念的确定化蒙特卡洛搜索**，不需要重新训练，
任何 Hikari 权重（包括从 Mortal 继承来的）都能直接用。思路属于 PIMC / Suphx pMCPA / piKL 一类，
并针对麻将做了几处关键处理（见下文「一致性」）。

## 流程

```
决策点（只用自己的视角：自己的手牌 + 公开牌河/副露/宝牌指示牌）
 │
 ├─ 1. 触发判断：立直 / 吃碰杠 / 有人立直时的押引打牌 / 策略不确定（top1 概率 < 阈值）
 ├─ 2. 采样 N 个隐藏世界
 │     · 对手手牌按信念头的期望张数加权抽取（或均匀）
 │     · 立直家：构造「4 面子 + 雀头 − 1 张」的听牌手，且听的牌不能是他自己打过的、
 │       也不能是他立直后别人打出而他没和的牌（否则他早就和了）
 │     · 非立直家：按听牌头的概率决定是否也采样成听牌手
 │     · 由当前手牌**倒推**每家过去摸到的牌（摸切 = 摸到的就是打出的；手切 = 从手里随机选一张），
 │       于是整副牌山（配牌、摸牌顺序、岭上、宝牌/里宝指示牌）都确定了
 ├─ 3. 在 libriichi 的 SearchBoard 上**重放整局公开历史**，校验重放后自己的观测与真实观测逐位相同
 │     （违反任何规则的世界直接丢弃）
 ├─ 4. 每个世界复制 K 份，分别执行策略的前 K 个候选动作，4 家都用策略网络打到本局结束
 │     · 所有 (世界 × 候选) 同步推进，每一步只做一次批量前向
 │     · 同一个世界的不同候选共用同一组随机噪声（共同随机数），比较是配对的，方差小
 └─ 5. 选择：argmax Q(a) + λ·log π(a)；只有当配对差的均值超过 z 个标准误时才偏离策略原选择
```

收益函数：默认是本局得点变化（千点）；给 `--grp` 时用 GRP 的「期望名次分变化」，与 Hikari 训练用的奖励一致。

## 为什么要「重放」而不是直接从中盘建局面

libriichi 的局面状态（振听、一发、四风连打、包牌、岭上、宝牌翻开时机……）很多，手工拼一个中盘局面
很容易漏。重放公开历史让规则引擎自己维护全部状态，并且可以逐位检查「采样世界里我看到的东西和真实
完全一样」。测试在随机对局（含大量吃碰杠、立直）的 2,186 个采样世界上验证了观测 100% 一致。

## libriichi 改动（尽量小，方便和提速分支合并）

* 新文件 `libriichi/src/arena/search_board.rs`：`SearchBoard`，单局棋盘，可以
  * 从种子或任意指定的牌山建局；`copy()` 复制；
  * `actors()` / `encode_obs()` / `set_action(动作序号)` / `set_event(mjai JSON)` / `step()` 逐步推进；
  * `encode_batch(boards, players)` 用 rayon 并行编码观测并释放 GIL（v4 观测里的单人期望表很贵，这是 CPU 上的主要开销）；
  * `shanten(34 张计数)` 计算向听。
* `board.rs` 给 `Board` / `BoardState` 加了 `Clone`；`arena/mod.rs` 注册新类。只改了 3 行。

## 用法

```python
from hikari.search import Searcher, SearchConfig, player_view
searcher = Searcher(net, SearchConfig(n_worlds=16, top_k=3), device=torch.device('cuda'))
res = searcher.decide(player_view(kyoku_log, me), me, obs, mask)
res.action, res.q, res.latency
```

`player_view` 接收本局 mjai 事件（mjai bot 收到的本来就是这个格式），把别家配牌和摸牌换成 `?`。

对比评测（同一牌山，基线对局 4 家都用策略；搜索对局让搜索方轮流坐 4 个位置，其余 3 家用策略，按座位配对比较）：

```bash
python -m hikari.search_eval --mortal D:/majhongai/models/zeus.pth --seeds 50 --device cuda --belief uniform
python -m hikari.search_eval --ckpt runs/hikari_4090/best.pth --seeds 50 --device cuda --grp runs/hikari_4090/grp.pth
```

主要参数：`--worlds`（世界数）、`--top-k`、`--trigger`（策略 top1 概率低于它才搜索，1.01 = 关键决策总是搜索）、
`--discards all|danger|none`、`--lam`、`--z`、`--min-prob`、`--length 4`（东风战，更快）。

## 已知限制和下一步

* **信念头要训练过才有用**：从 Mortal 直接继承的网络信念头是随机的，评测时请用 `--belief uniform`，
  或者先按 `BELIEF.md` 用 `hikari.belief_train` 训练信念头（主干冻结，策略不变）
  （此时就是带规则约束的 PIMC）。BC / 自对弈之后再用 `--belief model`。
* **rollout 里对手也用自己的策略**（自我模型）。对其它 AI 实战时这是近似。
* **延迟**：完整 rollout 平均要走约 50–100 步；每步的开销是 1 次批量前向 + 全部棋盘的观测编码。
  `--max-depth 8/16` 在若干步后改用价值头或神谕 critic（`--cutoff critic`）估值，CPU 上实测快 6–8 倍；
  需要 `belief_train` 训练过的 checkpoint（里面记录了价值目标，量纲自动换算），见 `BELIEF.md`。
* 每个决策都搜一遍很贵，所以默认只在关键决策、并且策略不确定时搜索。
* 同一套机器可以直接用来生成「反事实 rollout 标签」（Epsilon-Prism 的做法）作为训练目标。
