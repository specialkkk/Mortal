# Hikari：面向超越 LuckyJ 的立直麻将自对弈架构

Hikari 建在 Mortal 的 `libriichi`（Rust 对局引擎、特征编码、牌谱加载）之上，换掉了 Mortal 的
「离线 DQN + CQL」训练方式，改成一条**策略梯度 + 联赛自对弈**的路线。设计参考了公开资料中最强的
几个麻将 AI（Suphx、LuckyJ/JueJong、NAGA、Mortal）和不完全信息博弈的主要论文。

> **坦白说明**：这里交付的是可运行、经过测试的训练框架和训练方案，不是一个已经训练好的、比 LuckyJ
> 强的模型。真正达到天凤 10 段以上需要大规模算力（见下文估算）和长时间评估，本仓库里的测试只在 CPU
> 上用极小模型验证了整个流程是通的。

## 1. 现有方案对比

| 系统 | 训练方式 | 公开情况 | 对 Hikari 的启发 |
| --- | --- | --- | --- |
| Suphx (MSRA, 2020) | 监督学习 + 分布式 RL；**Oracle guiding**（先用完全信息训练再逐渐去掉）；**GRP** 全局奖励预测；运行时策略适应 | 论文 | 神谕信息、GRP 奖励 |
| LuckyJ / JueJong (腾讯) | **ACH**（Actor-Critic Hedge，ICLR 2022）：在 centered logits 上做 Hedge 式更新，带比例和 logit 双重阈值；大规模自对弈 | 论文（ACH），模型不公开 | 策略损失直接采用 ACH |
| NAGA (Dwango) | 监督学习为主，CNN | 不公开 | — |
| Mortal | 离线 DQN + CQL，ResNet + 通道注意力，GRP 奖励，可选在线训练 | 开源（本仓库） | 引擎、特征、GRP 全部复用 |
| Epsilon (Nano/Prism) | Java + DJL；Nano：BC + PPO，按 KL 自适应学习率，带置信区间的晋级评估；Prism：纯自对弈，在同一牌山上对候选动作做反事实 rollout 标注 | 开源 | 评估流程（duplicate 牌山、晋级门槛）；反事实 rollout 列入路线图 |

Mortal 的弱点在于它本质是对人类牌谱或自身数据的**值函数回归**：Q 值是蒙特卡洛回报的回归目标，
CQL 让它保守地贴近数据中的行为。这对模仿顶级人类很有效，但很难让策略超越数据本身。LuckyJ 的
优势来自真正的**策略优化 + 自对弈**，而 ACH 是为多人不完全信息博弈专门设计的。

## 2. 架构

```
           ┌──────────────── HikariNet（实战使用，约 6.8M 参数）────────────────┐
obs (1012×34) ─► 34 个牌种 token + 2 个全局 token ─► Transformer（每头 34×34 相对位置偏置）
                    │ 牌种 token ─► 打牌 logits（34 + 3 张赤5，对牌种等变）
                    │ 全局 token0 ─► 立直/吃/碰/杠/和/流局/跳过 logits，局收益 V(s)，下局名次
                    │ 全局 token1 ─► 3 家对手是否听牌
                    └ 牌种 token ─► 3 家对手每种牌持有张数（0..4）、听牌种类（信念/危险度）

obs + 神谕信息 (217×34) ─► OracleCritic（约 2.1M 参数，只在训练时使用）─► V(s, 隐藏信息)
```

* **牌种 Transformer**：Mortal 的特征本来就是 `(通道, 34)`，把每个牌种当成一个 token 很自然。
  打牌动作直接从对应牌种的 token 读出，模型对牌种置换天然等变（有单元测试验证）；相对位置偏置
  让注意力自己学出「同花色相邻」之类的结构。
* **信念头（对手手牌 / 听牌 / 待牌）**：标签直接取自 libriichi 的神谕特征，不需要额外标注。
  这是 Suphx、LuckyJ 一类系统都会做的辅助任务，主要帮助防守（判断危险牌）。
* **神谕价值网络（非对称 Actor-Critic）**：critic 能看到对手手牌和牌山，所以基线方差大幅降低；
  因为动作只依赖公开信息，用依赖隐藏信息的基线仍然是无偏的。思路来自 Suphx 的 oracle guiding
  和 PerfectDou 的「完全信息训练、不完全信息执行」。

## 3. 训练流程

**阶段 1：行为克隆（`bc`）。** 用天凤凤凰桌等高水平牌谱做监督学习，同时训练价值头、神谕 critic、
信念头和名次头。所有顶级系统都是从这一步开始的，它让自对弈不必从随机策略起步。

**阶段 2：ACH 联赛自对弈（`selfplay`）。** 每一轮：

1. 冻结当前网络作为行为策略 θ_old，用 libriichi 的 `OneVsThree` 生成对局（牌局种子写进牌谱，
   所以神谕特征可以精确还原牌山）；
2. 对手按 PFSP（AlphaStar 的优先虚拟自对弈）选择：默认 60% 纯自对弈（4 席都是训练者，数据量 ×4），
   其余从历史快照和外部基线（例如最强的 Mortal 权重）中选，越难赢的对手被抽中的概率越高；
3. 奖励沿用 Mortal 的 GRP：每局的奖励是「预计最终名次分」的变化量，所以优化目标就是名次期望；
4. 优势 A = 局奖励 − V_oracle(s, 隐藏信息)，按批归一化；
5. 损失 = ACH 策略损失 − 熵奖励 + 对 BC 策略的 KL 锚定（逐轮衰减，piKL / R-NaD 的做法，
   防止早期崩坏）+ 价值、critic、名次、信念等辅助损失；
6. 定期保存快照加入联赛，并对固定基线做 duplicate 评估。

ACH 损失（`losses.py`）：y 为合法动作上去均值后的 logits，c = π(a)/π_old(a)，

```
A ≥ 0 时：只在 c < 1+ε 且 y(a) <  l_th 时更新
A < 0 时：只在 c > 1−ε 且 y(a) > −l_th 时更新
L = −门控 · y(a) · A / π_old(a)
```

和 PPO 的区别在于梯度作用在 logits 上（Hedge / NeuRD 动态），并且 logit 有上下界。这在多人
零和博弈里比 softmax 策略梯度更不容易来回振荡。`policy_loss = 'ppo'` 保留作对照实验。

## 4. 使用方法

```bash
cargo build -p libriichi --lib --release
cp target/release/libriichi.so mortal/   # Windows 下是 riichi.dll → libriichi.pyd
cd mortal
python -m pytest hikari/test_hikari.py -q                      # 约 1 分钟，CPU 即可
python train_grp.py                                            # 若还没有 GRP 权重（Mortal 原有流程）
python -m hikari.train -c hikari/config.example.toml bc
python -m hikari.train -c hikari/config.example.toml selfplay
python -m hikari.train -c hikari/config.example.toml eval \
    --ckpt runs/hikari/latest.pth --opponent mortal:/path/to/mortal.pth --seeds 2500
```

训练记录写在 `runs/hikari/metrics.jsonl`，联赛状态在 `league.json`，快照在 `snapshots/`。
`selfplay` 可以随时中断，重新运行会从 `latest.pth` 继续（包括种子游标）。

## 5. 数据和算力估算

| 项目 | 建议 |
| --- | --- |
| BC 牌谱 | 天凤凤凰桌 mjai 格式牌谱，至少几百万个半庄（Mortal 社区常用的规模） |
| GRP | 用同一批牌谱按 Mortal 的 `train_grp.py` 训练 |
| 自对弈量 | 1,000 万到 1 亿半庄量级。作为参照，Epsilon-Nano 的记录是 685 轮共约 2,244 万半庄训练、2,660 万半庄评估 |
| 硬件 | 起步：1 张 24GB GPU + 32 核 CPU 可以跑通并看到增益；认真冲击顶尖水平：8 张 A100/H100 级 GPU + 128 核以上 CPU 跑 1–3 个月 |

对局生成主要吃 CPU（libriichi 的规则引擎）和推理 GPU，学习部分一张卡就够。生成和学习目前是
同步交替的；规模扩大后应拆成多台机器异步生成（IMPALA 式），ACH 对行为策略滞后几轮是容忍的。

## 6. 评估：怎样才算「超越」

LuckyJ 不开放对战，NAGA 也不开放，所以只能分层评估：

1. **内部**：1 对 3 duplicate 对局（同一牌山轮换 4 个座位）对最新最强的 Mortal 权重。平均名次
   每差 0.01 大约需要 5 万个半庄才能在 95% 置信度下分辨，duplicate 能降低一部分方差。
   `stats.py` 会给出平均名次、95% 置信区间、天凤点数和**安定段位** `5·(p1+p2)/p4 − 2`。
2. **外部**：在天凤特上/凤凰桌开 AI 账号实战（据[报道](https://technode.com/2023/07/12/tencents-mahjong-ai-sets-new-gaming-record-on-international-mahjong-platform/)，LuckyJ 用 1,321 局达到十段，安定段位 10.68），或者在 RiichiLab
   等平台和其它 bot 对战。只有这一步的结果才能真正说明是否超过 LuckyJ。

## 7. 路线图（按预期收益排序）

1. **跑通规模化训练**：BC → 自对弈，对 Mortal 的 duplicate 平均名次稳定低于 2.5 并持续下降。
2. **神谕蒸馏**：先训练能看到全部信息的教师策略，再用 KL 把它逐渐蒸馏到学生策略
   （Suphx oracle guiding 的策略版）。
3. **反事实 rollout 标签**（Epsilon-Prism 的做法）：在关键决策上，用同一牌山把每个候选动作打到
   局末，用 GRP 收益差作为标签，大幅降低运气带来的方差。
4. **推理时搜索**：从信念头采样对手手牌和牌山，对前几名候选动作做有限深度 rollout
   （Suphx 的运行时策略适应、ReBeL / Student of Games 的思路），需要 libriichi 增加局面克隆接口。
5. **模型放大和蒸馏**：在算力允许时把 `dim/depth` 放大到 20–50M 参数，再蒸馏回小模型用于实战。

## 参考文献

* Li et al., *Suphx: Mastering Mahjong with Deep Reinforcement Learning*, arXiv:2003.13590
* Fu et al., *Actor-Critic Policy Optimization in a Large-Scale Imperfect-Information Game* (ACH), ICLR 2022
* Hennes et al., *Neural Replicator Dynamics*, arXiv:1906.00190
* Yang et al., *PerfectDou: Dominating DouDizhu with Perfect Information Distillation*, NeurIPS 2022
* Jacob et al., *Modeling Strong and Human-Like Gameplay with KL-Regularized Search* (piKL), ICML 2022
* Perolat et al., *Mastering the Game of Stratego with Model-Free Multiagent RL* (R-NaD / DeepNash), Science 2022
* Vinyals et al., *Grandmaster level in StarCraft II using multi-agent RL* (PFSP), Nature 2019
* Brown et al., *Combining Deep RL and Search for Imperfect-Information Games* (ReBeL), NeurIPS 2020
* Schmid et al., *Student of Games*, Science Advances 2023
* Schulman et al., *Proximal Policy Optimization Algorithms*, arXiv:1707.06347
* Espeholt et al., *IMPALA*, ICML 2018
* Nishimori et al., *Mahjax: A GPU-Accelerated Mahjong Simulator*, arXiv:2605.20577
