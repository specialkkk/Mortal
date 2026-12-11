# Hikari：面向超越 LuckyJ 的立直麻将自对弈架构

Hikari 建在 Mortal 的 `libriichi`（Rust 对局引擎、特征编码、牌谱加载）之上，换掉了 Mortal 的
「离线 DQN + CQL」训练方式，改成一条**策略梯度 + 联赛自对弈**的路线。设计参考了公开资料中最强的
几个麻将 AI（Suphx、LuckyJ/JueJong、NAGA、Mortal）和不完全信息博弈的主要论文。

> **坦白说明**：这里交付的是可运行、经过测试的训练框架和训练方案，不是一个已经训练好的、比 LuckyJ
> 强的模型。真正达到天凤 10 段以上需要大规模算力（见下文估算）和长时间评估，本仓库里的测试只在 CPU
> 上用极小模型验证了整个流程是通的。

## 0. 端到端运行手册（整合版：PR #1–#4）

这个分支把四部分合在一起：**PR #1** 训练主干（BC → ACH 自对弈、小网络打牌大网络学习、云端配置、对 zeus 的判定和防过拟合），
**PR #2** 推理时搜索（`search.py`、`search_eval.py`，见 [SEARCH.md](SEARCH.md)），
**PR #3** 反事实 rollout 标签 + 专家迭代 Prism（`prism.py`，见 [PRISM.md](PRISM.md)），
**PR #4** 按牌山配对评估、序贯晋级门控、熵退火、`compare`（`duplicate.py`，见第 13 节）。

### 统一入口和配置

所有命令都从 `mortal` 目录用同一个入口、同一个配置文件运行（旧的 `python -m hikari.train / hikari.prism / hikari.search_eval` 仍可用）：

```bash
python -m hikari -c CONFIG <命令> [参数]
#   bc | selfplay | train-grp | gen-teacher | eval | compare | gauntlet | league-eval   (训练与评估)
#   prism label | prism train | prism loop                                          (Prism)
#   search-eval                                                                     (搜索 A/B)
```

`CONFIG` 笔记本用 `hikari/config.4090.toml`，云端用 `hikari/cloud/config.cloud.toml`。`prism` 和 `search-eval`
从配置里取默认值：`device`、`--grp`（`[reward].grp_state_file`）、`--ckpt`（`<run_dir>/best.pth`）、`[prism]` / `[search]` 段里的参数，
`prism loop` 的晋级直接用 `[eval]` 段。命令行参数总是优先。

### 唯一的晋级规则（self-play 和 Prism 共用，`train.promotion_eval`）

`best.pth` 只有同时满足两条才会更新：

1. **配对序贯门控**（PR #4）：候选在固定的 1,000 个评估牌山上 1 对 3 zeus，每 250 个牌山和当前 best 逐牌山比较天凤点数；
   落后 2 个标准误就提前停；打满后领先至少 1 个标准误才算通过。
2. **防过拟合否决**（PR #1）：只有第 1 条通过时才去打 `[eval.extra_opponents]`（Throne_v2 和留出的 Aegis_v2，各 1,000 个半庄）；
   对任何一个显著变弱就不晋级（日志里写 `vetoed (名字)`）。

最终验收（`eval`、`gauntlet`、`compare`）用**另一组牌山**（`HELDOUT_KEY`），和晋级用的牌山不重叠。

**目标 2.48**（`[eval] target`，PR #1 的 60b0a40）：晋级评估只作初筛；一次**打满**的初筛平均名次 ≤ 2.48 时，
再在第三组全新牌山（`CONFIRM_START`，不和初筛、晋级、验收重叠）上打 `confirm_seeds` 复核，只有复核结果能判 **TARGET MET**
（95% 置信区间上限 < 2.50 且均值 ≤ 2.48），通过的权重另存为 `target_met_<iter>.pth`。目标不改变 `best.pth` 的晋级条件。
`eval` / `gauntlet` 不加 `--target` 时也按配置里的 `target` 判定。

### 笔记本（Windows，RTX 4090 Laptop）

```bat
:: 0) 准备：模型放在 D:\majhongai\models\（zeus / Throne_v1 / Throne_v2 / Aegis_v2 / Lance_v3）
::    用新目录，不要动正在训练的旧目录
git clone -b claude/project-thread-7t4b3j https://github.com/specialkkk/Mortal D:\majhongai\Mortal-int
cd D:\majhongai\Mortal-int
cargo build -p libriichi --lib --release
copy target\release\riichi.dll mortal\libriichi.pyd
cd mortal
python -m pytest hikari -q -k "not end_to_end"          :: 全部测试（54 个），4 核 CPU 约 7 分钟

:: 1) 选基础模型（约半天），按结果改 [init].mortal 和 [teachers]
python -m hikari -c hikari/config.4090.toml league-eval --seeds 250 mortal:D:/majhongai/models/zeus.pth mortal:D:/majhongai/models/Throne_v2.pth mortal:D:/majhongai/models/Throne_v1.pth mortal:D:/majhongai/models/Aegis_v2.pth mortal:D:/majhongai/models/Lance_v3.pth
:: 2) 老师对局 + GRP + 蒸馏（1-2 天）
python -m hikari -c hikari/config.4090.toml gen-teacher --teacher ensemble --seeds 5000 --out runs/teacher_games
python -m hikari -c hikari/config.4090.toml train-grp runs/teacher_games/*.json.gz --out runs/hikari_4090/grp.pth
python -m hikari -c hikari/config.4090.toml bc
:: 3) ACH 自对弈，随时 Ctrl+C，重跑即续；每 10 轮按上面的规则评估和晋级
python -m hikari -c hikari/config.4090.toml selfplay
:: 4) 从 best.pth 出发用 Prism 精修关键决策（立直 / 副露 / 押引），必须先赢过出发点才会写 runs/prism/best.pth
python -m hikari -c hikari/config.4090.toml prism loop --out runs/prism --eval-every 5
:: 5) 验收：留出牌山，对 zeus 显著更强且对其它模型都不显著更弱
python -m hikari -c hikari/config.4090.toml compare --a runs/prism/best.pth --b runs/hikari_4090/best.pth --opponent mortal:D:/majhongai/models/zeus.pth
python -m hikari -c hikari/config.4090.toml gauntlet --ckpt runs/prism/best.pth --seeds 12500 mortal:D:/majhongai/models/zeus.pth mortal:D:/majhongai/models/Aegis_v2.pth mortal:D:/majhongai/models/Throne_v1.pth mortal:D:/majhongai/models/Throne_v2.pth mortal:D:/majhongai/models/Lance_v3.pth
:: 6) （可选）实战时加搜索的收益，同一牌山配对 A/B
python -m hikari -c hikari/config.4090.toml search-eval --seeds 50 --belief model
```

第 5 步的 `compare` 判断 Prism 是否比自对弈的 best 更强，用更强的那个跑 `gauntlet`。

### 云端（Linux，1–N 张 GPU）

```bash
# 新目录，不影响正在跑的旧训练；模型仍放在 /root/data/hikari/models/
curl -O https://raw.githubusercontent.com/specialkkk/Mortal/claude/project-thread-7t4b3j/mortal/hikari/cloud/setup.sh
HIKARI_CN=1 bash setup.sh /root/data/hikari-int     # setup.sh 默认拉这个整合分支，编译 libriichi 并跑测试
cd /root/data/hikari-int/Mortal/mortal && source ../../venv/bin/activate
C=hikari/cloud/config.cloud.toml; M=/root/data/hikari/models
python -m hikari -c $C league-eval --seeds 250 mortal:$M/zeus.pth mortal:$M/Throne_v2.pth mortal:$M/Throne_v1.pth mortal:$M/Aegis_v2.pth mortal:$M/Lance_v3.pth
python -m hikari -c $C gen-teacher --teacher ensemble --seeds 5000 --out /root/data/hikari/runs/teacher_games
python -m hikari -c $C train-grp /root/data/hikari/runs/teacher_games/*.json.gz --out /root/data/hikari/runs/hikari/grp.pth
python -m hikari -c $C bc
nohup python -m hikari -c $C selfplay > selfplay.log 2>&1 &
python -m hikari -c $C prism loop --out /root/data/hikari/runs/prism --eval-every 5
python -m hikari -c $C gauntlet --ckpt /root/data/hikari/runs/hikari/best.pth --seeds 12500 \
    mortal:$M/zeus.pth mortal:$M/Aegis_v2.pth mortal:$M/Throne_v1.pth mortal:$M/Throne_v2.pth mortal:$M/Lance_v3.pth
```

### 从 PR #1 的旧训练接着跑

旧的 `run_dir`（`latest.pth`、`best.pth`、`best.json`）可以直接续：**先停掉旧进程**，再用本分支在同一个 `run_dir` 上运行 `selfplay`。
旧的 `best.json` 只有一个平均名次，没有逐牌山数据；第一次评估前会先让旧的 `best.pth` 打一遍评估牌山，
拿它的逐牌山结果当比较基准（多花一次评估的时间），之后就是正常的配对门控。两个进程不要同时写同一个 `run_dir`。

### 合并时发现的设计冲突和取舍

| 冲突 | 各 PR 的做法 | 整合后 | 理由 |
| --- | --- | --- | --- |
| 晋级规则（共三套） | PR #1：平均名次比历史最好低，且对额外对手不显著变弱；PR #4：同一牌山配对、序贯门控、领先 `promote_z` 个标准误；PR #3 `prism loop`：平均名次比历史最好低 | 门控 **和** 否决都要过，self-play 和 Prism 用同一个函数 | 「比历史最好低」会系统性选中运气最好的一次（第 13 节模拟：真实差距为 0 时 48% 被晋级，门控下 14%）；否决条件防的是另一件事（只对 zeus 进步），两者叠加最严 |
| Prism 的起点 | PR #3 第一次评估无条件写 `best.pth` | 先用出发权重打一遍评估牌山作为基准，Prism 必须赢过它 | 否则 Prism 可能把比自对弈 best 更弱的权重当成 best |
| 验收牌山 | PR #1 的 `eval`/`gauntlet` 和训练中评估用同一组牌山（种子键 0x4B1C，从 100000 起） | 晋级用 `PANEL_KEY`，验收用 `HELDOUT_KEY`；`eval --panel` 可显式用晋级牌山 | best 是在晋级牌山上挑出来的，再在同一组牌山上验收会高估 |
| 评估指标 | PR #1 用平均名次（2.50 基准），PR #4 用天凤点数 | 两个都输出；判定（STRONGER / WEAKER）看平均名次的置信区间，晋级看配对点数 | 和 zeus 比的成功标准保持 PR #1 的定义；晋级要和安定段位一致的目标 |
| 名次效用 | 搜索和 Prism 用 `[6,3,0,-9]`，评估用 `[90,45,0,-135]` | 不改 | 两者成比例（÷15），排序和显著性完全一样，不是真冲突 |
| 额外对手的评估频率 | PR #1 每次评估都打 | 只在门控通过时打 | 门控不通过时结果不影响决策；省下每次 2,000 个半庄 |
| 入口和配置 | 三个模块各自一套参数 | `python -m hikari -c CONFIG ...`，配置加 `[prism]`、`[search]` 段 | 一个文件管所有路径和超参 |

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

## 8. 单张 4090 笔记本的最强版本方案（`config.4090.toml`）

已有的 5 个模型（zeus、Throne_v1/v2、Aegis_v2、Lance_v3）都是 Mortal v4、512 通道 × 24 块、约 4,100 万参数。
从零开始自对弈，在单卡上很难追上它们；改成小模型再蒸馏又会损失强度。所以最强的路线是：

1. **直接继承最强模型**（`backbone = 'mortal'`）：Hikari 的编码器就是 Mortal 的 ResNet，权重从最强模型拷过来；
   策略头用 softmax(Q/0.1) 初始化，初始决策和原模型完全一致（已在真实的 zeus 权重上验证一致率 100%）。
   在这个基础上加神谕 critic、信念头和价值头。
2. **循环赛选底座**（`league-eval`）：5 个模型两两 1 对 3 duplicate 对局，平均名次最低的作底座，前 3 名作老师。
3. **集成蒸馏**（`gen-teacher --teacher ensemble` + `bc`）：老师集成（几个模型概率取平均）通常比任何单个模型都强。
   让集成自己对打生成牌谱，学生用软标签学习集成的分布，同时把 critic 和信念头训练好。
   晋级门槛：学生对底座模型的平均名次不高于 2.50。
4. **纯自对弈**（`selfplay`）：之后完全不用 Mortal 的在线训练路线，只做 ACH 自对弈：
   * 一半对局是自己打自己，另一半从你的 5 个模型和历史快照中按 PFSP 抽对手；对某个模型赢得越多，它被抽中的概率越低，自然被淘汰；
   * 对老师集成的 KL 约束每轮乘 0.99 衰减，前期防崩坏，后期放开；
   * 前 5 轮只训练 critic，再开始更新策略；
   * 学习率按 KL 目标自动调节（来自 Epsilon-Nano 的做法）；
   * 每 10 轮对你最强的模型打 4,000 局 duplicate，成绩最好的权重自动保存为 `best.pth`。

强度优先，所以第 4 步可以一直跑下去，随时 Ctrl+C，重新运行会接着训练。`metrics.jsonl` 里的 `gen_sec`
是每轮生成 1,000 个半庄的耗时，可以据此估算一周能打多少局。显存不够时先把 `batch_size` 降到 256。

### 在继承的 ResNet 里加入的新技术

| 技术 | 做法 | 为什么不破坏起点 |
| --- | --- | --- |
| 牌种注意力 | 在第 8、16、24 个残差块后各插一个 Transformer 块，把 34 个牌种当 token。卷积每层只看相邻 3 张牌，注意力一层就能联系任意两张牌（筋、字牌、宝牌关系） | LayerScale 门控初始化为 0，插入后输出与原模型完全一致（zeus 上实测对数概率最大差 4e-5，决策一致率 100%），训练中门控逐渐打开 |
| 现代 Transformer 组件 | RMSNorm 前置归一化、SwiGLU 前馈、每个头一张 34×34 可学习的牌间相对偏置、PyTorch SDPA（FlashAttention 内核） | 同上 |
| 分层学习率 | 新加的头、注意力、critic 用 10 倍学习率，继承来的 ResNet 用小学习率 | 防止把已有的强度洗掉 |
| 权重 EMA | 评估、快照和 `best.pth` 都用滑动平均权重 | RL 微调的权重噪声大，EMA 通常更稳更强 |
| bf16 混合精度 + 可选 torch.compile | 训练和推理都用 bf16 | — |

已经在架构里的其它技术：神谕 critic（Suphx oracle guiding / PerfectDou）、对手手牌与听牌信念头（对手建模）、
GRP 名次奖励（Suphx / Mortal）、ACH（LuckyJ）、PFSP 联赛（AlphaStar）、对老师集成的 KL 锚定（piKL / R-NaD）、
duplicate 牌山（同一牌山 4 个座位轮换，自对弈和评估都有，降低运气方差）。

### 采纳了你的「麻将学习算法调研」里的结论

* **奖励设计最关键**：Suphx 相对 NAGA 的优势主要来自防守（4 位率 18.7%、放铳率 10.06% 都是同期最低），这和按名次设计的奖励一致。
  所以 `config.4090.toml` 把名次分从 Mortal 默认的等差 `[6,4,2,0]` 改成和天凤凤凰桌同比例的 `[6,3,0,-9]`（+90/+45/0/−135），
  直接优化安定段位最看重的「不吃 4 位」。
* **没有人类牌谱也能有 GRP**：新增 `train-grp`，直接用老师集成对打的牌谱训练 GRP，得到按名次计算的每局奖励。
* **Suphx 的自适应熵**：熵系数按 α ← α + β(H_target − H) 自动调节（`entropy_target`）。
* **神谕信息只在训练时用**（Suphx oracle guiding、RVR 的神谕 critic、国标冠军的完全信息蒸馏）：Hikari 的神谕 critic 就是 RVR 的做法。
* **duplicate 评估**：已有。
* **LuckyJ 实战时用了搜索**（腾讯称「基于乐观价值估计的不完全信息搜索」），Suphx 的 pMCPA 对未适应版本胜率 66% 但没上线：所以推理时搜索排在下一步第 1 位。
* **吞吐参考**：Mortal 文档给出 4090 + 7950X、192×40 模型约每小时 4 万半庄。你的 512×24 模型计算量大约是它的 4 倍，笔记本 4090 粗估每小时 5 千到 1 万半庄，一周约 100 万半庄量级（以实际 `gen_sec` 为准）。

还没做、按单卡每 GPU 小时的预期收益排序的下一步：
1. **推理时搜索**（预期收益最大，但开发量也最大）：只在立直、副露、押引等关键决策上，从信念头采样对手手牌和牌山，
   对概率最高的 2–3 个动作各打几十次到局末，用 GRP 收益修正选择（Suphx 运行时策略适应、ReBeL / Student of Games 的简化版）。
   需要给 libriichi 加局面克隆接口。
2. **反事实 rollout 标签**（Epsilon-Prism）：关键决策上用同一牌山打分支，进一步降低方差。
3. **教师-学生神谕蒸馏的策略版**（Suphx）：完全信息策略作老师，KL 逐渐衰减。

## 9. 自对弈吞吐

实测发现瓶颈不在神经网络，而在 Mortal v4 特征里的「单人期望值表」（SP 计算）：同样的对局，关掉它每小时 24.6 万半庄，
开着只有 7 千（4 核 CPU，不跑网络）。而且同一个决策点会算两次：对局时一次，训练读牌谱时又一次。

| 优化 | 做法 | 实测 |
| --- | --- | --- |
| SP 精确缓存（Rust，`libriichi.sp_cache`） | 以计算器的完整输入为键缓存期望值表；对局时写入，训练读牌谱时直接命中 | zeus 自对弈的 4 个半庄：读取 2.05 秒 → 0.04 秒，结果完全一致；对局本身也有约 57% 的重复命中 |
| 流水线 | 学习第 k 轮时，后台线程已经在用 θ_k 打第 k+1 轮（ACH 用的就是生成数据的那个策略，延迟 1 轮没有偏差） | — |
| 多个 arena 并行 | 每个 arena 内部 Rust 用满所有核；几个 arena 在线程里交错，一个在 CPU 上编码时另一个在 GPU 上推理 | — |
| 推理 | fp16 + 锁页内存异步传输；可选批大小分桶 + `torch.compile`（CUDA Graphs） | — |
| 合计 | 同一台 4 核机器、极小网络、含训练 | 每小时 1,215 → 2,051 半庄（1.7 倍） |

线程数按本机核数自动设置（`gen_threads = 'auto'`，Rust 默认用满全部核）。在 4090 笔记本上真正的瓶颈取决于 CPU 核数和
41M 模型的推理速度，跑起来以后看 `metrics.jsonl` 里的 `hanchans_per_hour`、`gen_sec` 和 `wait_gen_sec`：
`wait_gen_sec` 大说明生成跟不上（CPU 或推理慢），接近 0 说明训练是瓶颈。

Windows 下编译 libriichi：`cargo build -p libriichi --lib --release`，再把 `target/release/riichi.dll`
复制成 `mortal/libriichi.pyd`。

## 10. 云服务器（RTX 5090 等）

```bash
HIKARI_CN=1 bash hikari/cloud/setup.sh /root/data/hikari   # 国内镜像；Rust + CUDA PyTorch + 编译 libriichi + 测试
# 把模型放到 /root/data/hikari/models/，然后按 hikari/cloud/config.cloud.toml 顶部的步骤 0-2 执行
```

`config.cloud.toml` 和 4090 版是同一条流程，区别在于：Linux 下打开 `torch.compile`（训练）和 CUDA Graphs（推理）；
`actor_devices = 'auto'` 会把对局分到所有可见 GPU 上，训练放在 `device` 指定的卡上，多卡时并行对局数自动设为 GPU 数 × 2；
每轮 2,000 个半庄，24GB 的 4090/4090D 用 512 的批大小（32GB 以上可以用 1024）。路径默认按仙宫云的数据盘 `/root/data`。RTX 50 系列需要 CUDA 12.8 以上的 PyTorch（`CUDA_WHL=cu128`，脚本默认）。

## 11. 成败标准：对 zeus

最终检验对象是 zeus：新模型 1 席对 3 个 zeus，duplicate 牌山轮换座位。实力相同时平均名次正好是 2.50。
`eval` 和训练中的定期评估都会给出判定：95% 置信区间上限低于 2.50 记为 **STRONGER (significant)**（成功），
下限高于 2.50 记为 **WEAKER (significant)**（失败），其余是「还不显著」，需要加局数。
**目标：对 3 个 zeus 平均名次 ≤ 2.48**（配置里的 `eval.target`）。达到时判定为 **TARGET MET**：95% 置信区间上限低于 2.50，且平均名次不高于 2.48。
定期评估（1,000 个种子 = 4,000 个半庄，标准误约 0.017）只作初筛；初筛达到 2.48 时，自动在另一批全新牌山上跑 `confirm_seeds` 复核（笔记本 3,000 个种子 = 1.2 万个半庄，云端 5,000 个种子 = 2 万个半庄）。复核通过的权重另存为 `target_met_<iter>.pth`。
要分辨 0.02 的差距大约需要 1.2–2 万个半庄，所以最终验收建议 `--seeds 5000 --target 2.48`。

```bash
python -m hikari.train -c hikari/cloud/config.cloud.toml eval --ckpt /root/data/hikari/runs/hikari/best.pth \
    --opponent mortal:/root/data/hikari/models/zeus.pth --seeds 5000 --target 2.48
```

### 防止过拟合 zeus

* **zeus 不进训练对手池**：它只作为初始权重和老师之一，训练中从不和它对打，模型没法专门学「怎么剥削 zeus」。
* **Aegis_v2 也留出**：既不进对手池也不作老师，只用来检查泛化。
* **评估用留出的牌山**：评估的种子键和训练完全不同，不会在训练见过的牌山上测；最终验收（`eval`、`gauntlet`、`compare`）
  又和晋级用的牌山分开（见第 0 节）。
* **晋级要过两关**：先过配对序贯门控（第 13 节），通过后再对 Throne_v2 和留出的 Aegis_v2 各打 1,000 个半庄；
  对任何一个显著变弱，就算对 zeus 进步了也不更新 `best.pth`。
* **最终验收 `gauntlet`**：对 zeus 显著更强，且对其它模型都不显著更弱，才算通过。

```bash
python -m hikari.train -c hikari/cloud/config.cloud.toml gauntlet --ckpt /root/data/hikari/runs/hikari/best.pth --seeds 12500 \
    mortal:/root/data/hikari/models/zeus.pth mortal:/root/data/hikari/models/Aegis_v2.pth \
    mortal:/root/data/hikari/models/Throne_v1.pth mortal:/root/data/hikari/models/Throne_v2.pth \
    mortal:/root/data/hikari/models/Lance_v3.pth
```

### 4090 笔记本实测（i9-13900HX 32 线程，RTX 4090 Laptop 16GB，Windows，512×24 Mortal 模型）

| 并行 arena 数 | 稳定吞吐（含训练） | 单独生成 400 半庄 |
| --- | --- | --- |
| 5 | 约 4,200 半庄/小时 | 169 秒 |
| 4 | 4,541 | 191 秒 |
| 1 | **4,862** | 157 秒 |

CPU 只用了 25–30%，GPU 在生成和训练同时进行时达到 76–97%：**瓶颈是 GPU**，不是规则引擎。每轮训练约 30 万个局面、
250–310 秒，生成和训练共用一张卡时生成慢一倍。据此做了调整：`gen_threads = 'auto'` 改为每张 GPU 一个 arena；
学习端跳过只有一个合法动作的局面（`skip_forced`），并且每轮随机取一半局面（`train_fraction = 0.5`）；打开 cuDNN benchmark。

## 12. 小网络打牌、大网络学习（`[actor]`）

实测瓶颈是 GPU：41M 的大网络既要打牌又要训练。打开 `[actor]` 后，自对弈改由小网络（默认 256 通道 × 12 块，
每个局面的计算量约为大网络的 1/8）来打，大网络只负责学习：

* **离策略修正**：数据由小网络产生，大网络用 V-trace 式截断重要性权重 ρ = min(1, π_大(a)/π_小(a)) 修正优势。
  不截断时，ACH 的估计 y(a)·A·ρ/π_大(a) 正好等于严格的重要性加权 y(a)·A/π_小(a)。
* **持续蒸馏**：每个训练批次上，小网络都用 KL(π_大 ‖ π_小) 追随大网络，所以两者差距保持很小（日志里的 `actor_kl`、
  `actor_agree`、`rho`、`rho_truncated` 可以直接看差距）。
* **热启动**：`bc` 阶段小网络和大网络同时学老师的分布；没有 `bc.pth` 时，前 `warmup_iters` 轮仍由大网络打牌，小网络边看边学。
* 最终交付、评估和快照都是大网络，和 zeus 比的也是大网络。

## 13. 从开源日麻项目里吸收的做法（`duplicate.py`、熵退火）

调研了 GitHub 上公开的日麻训练方案和论文（Mortal 及其分支 Mortal-Policy、TanyaoDojo、hongdp/LLM_Mahjong、
kanachan、Akochan、mjx、Mahjax、hydra、RiichiEnv、RiichiLM、Meowjong、windshadow233 的 Suphx 复现、Epsilon，
以及 Suphx、ACH、VLOG、Mahjax、Meowjong、IJCAI 麻将比赛等论文），只把**有对照实验支撑、且 Hikari 还没有**的做法整合进来。

### 已整合

| 做法 | 来源与证据 | 在 Hikari 里 |
| --- | --- | --- |
| 按牌山分组的统计 | TanyaoDojo：置信区间按「同一牌山的 4 局」算，不按单局算；配对后每组标准差约 45 分 | `evaluate()` 现在额外返回每个牌山的天凤点数（`groups`）、按牌山计算的 `avg_pt` 和 95% 置信区间 |
| 同一牌山配对比较 | TanyaoDojo、LLM_Mahjong：所有比较都在共享牌山上做，结论用标准误表示 | 自对弈评估每次用同一组固定牌山，候选模型和当前 best 逐牌山相减，运气基本抵消 |
| 序贯晋级门控 | TanyaoDojo：序贯检验和固定 12k 局门槛做出同样的取舍，只用约一半对局 | 每次 250 个牌山，候选比 best 差 2 个标准误就提前停；打满全部牌山、领先 `promote_z` 个标准误才更新 `best.pth`。原来的规则是「历次评估里平均名次最低的那次」，会系统性地选中运气最好的一次 |
| 以评估目标作为选择标准 | TanyaoDojo：「训练目标必须等于评估目标」，Mahjax 线因为按单局点数训练失败 | best 按天凤凤凰桌点数（+90/+45/0/−135）选，和安定段位一致 |
| 决策类型诊断 | TanyaoDojo：和 Mortal v4 的差距几乎都在押引（−0.15）和立直判断（−0.18），普通打牌约为 0；LLM_Mahjong：瓶颈在面对立直时的多步弃和 | 每次评估输出和了率、放铳率、立直率、副露率，写进 `metrics.jsonl` |
| 训练末期熵退火 | LLM_Mahjong exp102：+0.68 ± 0.28 个百分点，全部来自进攻 | `entropy_anneal_start / entropy_anneal_iters / entropy_target_final`，熵目标线性下降，自适应熵系数随之收紧 |
| `compare` 命令 | 同上 | `python -m hikari.train -c ... compare --a A.pth --b mortal:B.pth --opponent mortal:zeus.pth --seeds 1000`，两个模型在同一批牌山上对同一个对手，给出差值、95% 区间和结论，可以提前停 |

按 TanyaoDojo 测得的每牌山配对标准差 45 分模拟（1,000 个牌山，每次 250 个）：

| 候选真实差距（点/半庄） | 门控用掉的对局 | 门控下被晋级的概率 | 「均值更好就晋级」的概率 |
| --- | --- | --- | --- |
| −6 | 42% | 0.00 | 0.00 |
| −3 | 75% | 0.00 | 0.01 |
| −1 | 94% | 0.05 | 0.24 |
| 0 | 97% | 0.14 | 0.48 |
| +3 | 100% | 0.87 | 0.98 |

也就是说门控主要防止把「其实一样或略差」的权重当成新的 best；省下的对局取决于候选有多差。
1,000 个牌山能分辨的差距大约是 ±3 点/半庄，更小的差距要上云后加大 `seeds`（TanyaoDojo：0.5 点需要 20 万局以上）。

### 有对照实验、但结论是「没用」或「不适合现在做」的

| 做法 | 证据 | 处理 |
| --- | --- | --- |
| Oracle guiding（神谕信息逐渐去掉） | LLM_Mahjong exp68、exp132：−1.28 ± 0.61 个百分点 | 不做策略版神谕蒸馏；神谕 critic 只作基线，保留 |
| 牌色置换数据增强 | TanyaoDojo：+0.00 ± 0.60 | 不做 |
| 放大网络 | LLM_Mahjong：同类网络放大 5.7 倍只有 +0.41 ± 0.60；TanyaoDojo：+v4 大小网络 −0.18 | 先不放大；换网络**类型**（CNN→ConvFormer，+5.0 个百分点）才有用，Hikari 已经在 ResNet 里插了牌种注意力 |
| 放铳惩罚等奖励塑形、PBRS | LLM_Mahjong exp73/74/85/90/95：去掉惩罚后防守会退回 | 不做，奖励保持纯名次（GRP） |
| 反事实 rollout 优势、推理时搜索 | LLM_Mahjong 在 CNN 上无显著提升（exp72、exp86、exp100） | 由路线图线程（Prism、PR #2）负责；建议只用在押引和立直这类决策上 |
| 对手池偏重强模型 | TanyaoDojo：−0.23（不显著） | 保持 PFSP |
| 数据按玩家水平筛选 | TanyaoDojo：只用最强 25% 玩家的牌谱 +0.55，但进入在线训练后增益消失 | Hikari 的 BC 数据来自老师集成，不适用 |

### 其他项目的情况（供参考）

* **Mortal-Policy**：Mortal v4 改成策略梯度，离线 AWR → 在线带重要性采样和 PPO 截断的策略梯度，作者称比价值方法更稳更强，权重未公开。和 Hikari 的 BC → ACH 是同一路线。
* **LLM_Mahjong**：2M 参数 ConvFormer 纯自对弈 PPO，2.56 亿局后对自家 BC 模型 0.523 的牌山胜率，和 Mortal 同档；单 GPU 租用约 121 美元到 1.92 亿局。说明小模型加大量自对弈在单卡上可行。
* **TanyaoDojo**：Mortal 结构的离线 Q 学习 + 锚定在线 RL，独立训练的最好模型对 Mortal v4 仍是 −0.64 点；在 Mortal v4 权重上微调（A²）是 +0.12 ± 0.10，即从强模型继续训练才是最可行的超越路径，这也是 Hikari 继承 zeus 等模型的原因。
* **hydra v3 / Mahjax**：把规则引擎搬到 GPU（Mahjax 8 张 A100 每秒 100 万到 200 万步，hydra 在 RTX 5070 上每秒约 30 万个 RL 决策）。吞吐量远高于 libriichi，但规则需要和天凤逐项对齐，暂不迁移。
* **kanachan**：雀魂大规模牌谱 + Transformer，牌作为 token，不用人工特征；没有公开权重和强度。
* **RiichiEnv**：Rust 高速环境，兼容 Mortal 的 mjai 流程，可作为第二套规则引擎做交叉验证。
* **Akochan、MajsoulAI、Archer**：基于期望值计算或未公开训练方法，没有可直接复用的训练代码。

## 14. 长时间运行：守护程序与内存（`hikari.supervise`）

所有长任务（自对弈、生成老师牌谱、训练 GRP、评估）都通过守护程序运行：

```bash
# Linux / 云服务器（从 mortal/ 目录运行）
python -m hikari.supervise -c hikari/cloud/config.cloud.toml --detach -- selfplay
# Windows 笔记本
python -m hikari.supervise -c D:/majhongai/train_4090.toml --detach -- selfplay
# 多步流水线：每一步都检查产出，缺了就停（退出码 4），不会带着缺失数据继续往下跑
python -m hikari.supervise -c cfg.toml --expect "runs/teacher/**/*.json.gz" -- gen-teacher --out runs/teacher --seeds 1000 \
  && python -m hikari.supervise -c cfg.toml --expect runs/hikari/grp.pth -- train-grp "runs/teacher/**/*.json.gz" --out runs/hikari/grp.pth \
  && python -m hikari.supervise -c cfg.toml --detach -- selfplay
```

| 功能 | 做法 |
|---|---|
| 后台独立运行 | `--detach` 在新会话/进程组里重新启动自己，关掉终端、SSH 或对话都不会停；`supervisor.pid` 防止同一个 run_dir 跑两个 |
| 崩溃重启 | 子进程失败后退避重启（30 秒起，翻倍，最多 10 分钟），`selfplay` 自动从 `latest.pth` 续训（检查点原子写入）；`--restart-window` 小时内失败超过 `--max-restarts` 次就放弃（退出码 3） |
| 卡死检测 | 子进程每 30 秒写一次心跳；心跳 10 分钟没更新，或者 `--stall-hours` 小时 run_dir 没有任何进展，就杀掉重启 |
| 启动前检测内存 | 可用内存不少于 `--min-free-ram-gb`（默认 4），每块 GPU 空闲显存不少于 `--min-free-vram-gb`（默认 2），不够就等，最多等 `--preflight-wait` 分钟，之后降一档再启动 |
| 全程监控内存 | 每分钟把空闲内存、子进程常驻内存、GPU 显存写进 `memory.csv`；每轮的 `metrics.jsonl` 也记录 `mem_free_gb`、`mem_proc_gb`、`cuda_peak_alloc_gb`、`cuda_reserved_gb` |
| 留出余量、自动降档 | `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`，每个进程最多用 90% 显存（`cuda_memory_fraction` / `--memory-fraction`）；显存或内存不足失败（或空闲内存连续两次低于 `--critical-free-ram-gb`，抢在系统随机杀进程之前）时，先把 `batch_size` 乘 0.75，再降 `seeds_per_iter`，结果记在 `supervise_overrides.toml` 里，以后重启都沿用 |
| 限制负载 | `--duty 0.5` 让子进程（连同它的子进程）按 `--duty-period` 秒一个周期轮流运行和暂停，任何命令都能限到约一半负载；`--cpu-threads N` 同时限制 Rust/OpenMP 线程数 |
| 用完即释放 | 每轮结束释放本轮的对局、数据加载器、策略快照和最后一个 batch，然后 `gc.collect()` 加 `torch.cuda.empty_cache()` |

日志：`supervise.log`（守护程序）、`train.log`（训练输出）、`memory.csv`、`effective_config.toml`（实际使用的配置）。停止：Linux 用 `kill $(cat supervisor.pid)`，守护程序会先停掉训练进程再退出；Windows 用 `taskkill /T /F /PID <supervisor.pid 里的进程号>`，`/T` 会连同训练进程一起结束。

## 15. 以 zeus 为主：加权老师和风格监测

- `[teachers] weights = [0.5, 0.25, 0.25]`：集成老师按权重混合 softmax(Q/T)，自动归一化；不写则等权。命令行里的 `ensemble:` 规格也支持权重：`ensemble:D:/m/zeus.pth@0.5,D:/m/Throne_v2.pth@0.25,D:/m/Lance_v3.pth@0.25`（要么都写权重，要么都不写）。
- `[loss] style_ref = 'zeus.pth'`：只做监测，不参与训练。每轮 metrics 里记录 `style_top1`（和 zeus 贪心动作相同的比例），有 KL 锚点时还记录 `anchor_top1`。风格跑偏会先在这里看到。
