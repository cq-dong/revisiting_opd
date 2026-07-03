# 学生-教师 Logprob 统计工具 — 设计文档

- 日期:2026-07-03
- 代码库:revisiting_opd(verl-agent / GiGPO 衍生的 On-Policy Distillation 框架)
- 状态:待实现

## 1. 背景与目标

验证**教师模型对学生动作的前向 logprob**(及逐 token 熵、top-K 交集)能否反映动作质量、是否与轨迹正确性相关。

教师分两类(正交于特权):
- **强教师**(`teacher_type=strong`):revisiting_opd 现有的 `ref` 强模型(如 OpenThinker3-7B / alfworld-teacher-gigpo)。
- **自教师**(`teacher_type=self`):权重 = 学生本身,教师的"优势"只来自特权上下文。

特权上下文(多选,可组合/单独):
- `none` — 无特权(对照)。
- `answer` — 答案特权。
- `success_traj` — 成功轨迹特权(同题其它正确轨迹作 in-context 参考)。
- `failure_traj` — 失败轨迹特权(同题其它错误轨迹作 in-context 参考)。

**本工具的核心交付物是数据记录**:采集并落盘每条轨迹的逐 token(学生 & 各条件教师)logprob / top-K(含解码文本)/ 熵 / top-K 交集,以及轨迹级正确性与完整轨迹文本。离线分析由用户自行进行,本工具不实现分析脚本(仅留可选的 schema 自检)。

## 2. 现状(代码库已有,可复用)

- **教师 = `ref` 模型**,forced-decode 前向打分已有 4 个变体:
  - `compute_ref_log_prob`(标量 logprob)— `verl/workers/fsdp_workers.py:721`、`verl/workers/multitask_ref_worker.py:264`
  - `compute_ref_log_prob_with_logits`(教师自身 top-K 的 logits/indices)— `fsdp_workers.py:821`、`multitask_ref_worker.py:388`
  - `compute_ref_log_prob_at_indices`(gather 到学生 top-K)— `fsdp_workers.py:862`
  - `compute_ref_log_prob_with_topk`(旧式 top-K logprob + token id)— `fsdp_workers.py:961`
- **学生 top-K**:`student_topk_log_probs`(在教师 top-K 位置取学生 logprob)— `fsdp_workers.py:1004`
- **逐 token 工具**:`topk_logprobs_from_logits`、`logprobs_from_logits_for_indices` — `verl/utils/torch_functional.py:131`
- **学生逐 token 熵**:`batch.batch["entropys"]` — `verl/workers/actor/dp_actor.py`(`compute_log_prob(calculate_entropy=True)`)
- **N 条轨迹/题**:`env.rollout.n`(group_size)。Math 单轮(`\boxed{}`+mathd/sympy 判对,`env_package/math/math_reward.py`);ALFWorld 多轮(`info['won']` 二值,`env_package/alfworld/envs.py:48`)。
- **rollout dump**:`_dump_generations` / `_attach_rollout_dump_infos` — `verl/trainer/ppo/ray_trainer_multitask.py:740/799`,开关 `trainer.rollout_data_dir`,目前仅文本+标量。
- **val_only 入口**:`ray_trainer_multitask.py:1258`(analysis_only 镜像之)。
- ref worker 直接吃 `data.batch["input_ids"]` —— 把特权前缀 token 拼到 input_ids 前、调 attention_mask 与 response token range,即可让 ref 前向对"特权前缀+学生轨迹"打分,无需改 ref worker 内部。

## 3. 关键缺口(本工具要补)

1. **特权上下文不存在**:grep ref worker 的 `env_kwargs|ground_truth|privileged|expert|oracle` 零匹配;`env_kwargs`(含 ground_truth)在 `rollout_loop.py:322` 被 `pop` 仅用于 reward,从不进任何模型 prompt。prompt 模板(`prompts/math.py`、`prompts/alfworld.py`)亦无答案/专家序列。→ 全新功能。
2. **top-K 候选解码文本不落盘**:现仅在 `visualize_distribution.py:634` 为 HTML hover 临时解码,从不持久化。
3. **教师逐 token 熵未算**:ref 前向 `calculate_entropy=False`。
4. **无 top-K 交集标量**:仅 HTML 可视化,无标量指标。
5. **dump 无 token 级数据**:仅文本+标量。

## 4. 特权上下文构造(§2 定稿)

### 4.1 教师输入

教师对一条目标轨迹 forced-decode 打分,输入 = **特权前缀 + 学生完整轨迹(学生 prompt + 学生 response)**。
**特权前缀加在学生 prompt 之前,不改动学生轨迹 token**,保证教师逐 token 信号与学生逐 token 一一对应(可做交集与相关性),且可复现。

### 4.2 特权前缀结构

| 条件 | Math 前缀 | ALFWorld 前缀 |
|---|---|---|
| `none` | 无 | 无 |
| `answer` | `[特权] 正确答案:{ground_truth}` | **N/A(不实现)** |
| `success_traj` | `[特权] 正确答案:{ground_truth}\n同题成功轨迹参考:\n{traj}` | `[特权] 同题成功轨迹参考:\n{traj}` |
| `failure_traj` | `[特权] 正确答案:{ground_truth}\n同题失败轨迹参考:\n{traj}` | `[特权] 同题失败轨迹参考:\n{traj}` |

- Math 的 `answer` 来自 `env_kwargs.ground_truth`(`env_package/math/envs.py:19`),需在阶段 A 保留一份到 `non_tensor_batch`。
- ALFWorld 无数值答案,不实现 `answer`;其"正确目标"由成功轨迹本身体现。ALFWorld 轨迹特权前缀**不含** answer 行(用户决策:b)。

per-task 启用矩阵:Math = {none, answer, success_traj, failure_traj};ALFWorld = {none, success_traj, failure_traj}。

### 4.3 两阶段执行(轨迹特权依赖同题 N 条先采完)

1. **阶段 A — 学生 rollout**:每题采 N 条,记录每条(token 序列、rollout logprob、correctness、学生自身 top-K+解码、学生熵)。Math 单轮;ALFWorld 多轮,参考轨迹 = 多步 (obs, action) 文本拼接。保留 `ground_truth`(math)到 non_tensor_batch。
2. **阶段 B — 教师打分**:对每条目标轨迹 × 每个启用条件,构造特权前缀 → 教师 forced-decode → 教师 logprob / top-K+解码 / 熵 / 交集。

### 4.4 随机抽样与复现性

`success_traj`/`failure_traj` 从同题**其它**(排除目标轨迹本身)轨迹里按正确性筛池,**随机抽 1 条**。记录 `ref_traj_uid` + `ref_traj_correct`。抽样种子 = `int(hashlib.md5(f"{question_uid}|{traj_uid}|{condition}|{analysis.seed}".encode()).hexdigest(), 16)`(确定性,Python 侧 `random.Random(seed)`,可复现)。用 `hashlib` 而非内置 `hash`,因后者受 `PYTHONHASHSEED` 影响跨进程不稳定。

### 4.5 空池处理

同题 N 条里找不到对应正确/错误轨迹时:该轨迹的该条件记 `defined=false` 并**跳过教师打分**(省算力),其它可算条件照常。输出该条件字段为 `null` + `defined=false`。

### 4.6 强教师 vs 自教师(同一套特权构造)

特权前缀构造完全相同,差异仅在教师权重来源:
- `strong`:用 `MultiTaskRefWorker`(`task_ref_models`,逐 task 路由)。
- `self`:复用 `actor_rollout_wg` 同一权重做 forced-decode。`none`+`self` = 学生自身 rollout logprob(sanity check),该格免重复前向。

## 5. 逐 token 信号捕获与存储 schema(§3 定稿)

### 5.1 每条轨迹逐 token 信号(学生 & 各条件教师各自)

| 字段 | 形状 | 说明 | 来源 |
|---|---|---|---|
| `logprob` | (L,) | 该 token 对数概率 | 学生:rollout/重算 logprob;教师:forced-decode |
| `topk_token_ids` | (L, K) | 自身 top-K 候选 token id | `topk_logprobs_from_logits` |
| `topk_token_strs` | (L, K) | top-K 候选**解码文本** | `tokenizer.decode([id])` — 新增落盘 |
| `topk_logprobs` | (L, K) | top-K 候选 logprob | `topk_logprobs_from_logits` |
| `entropy` | (L,) | 该位置熵(全词表) | 学生:现有 `entropys`;教师:新增(打开 `calculate_entropy`) |

L = 该轨迹 response 有效 token 数,K = 配置(默认 10)。

### 5.2 top-K 交集标量(每 token,每个启用条件教师)

```
intersection_size  = |教师自身 top-K token ids ∩ 学生自身 top-K token ids|
intersection_ratio = intersection_size / K
```
输出 `topk_intersection_size` (L,)、`topk_intersection_ratio` (L,)。`none`+`self` 条件下交集恒为 K(sanity check)。

### 5.3 轨迹级 / 问题级字段

| 字段 | 说明 |
|---|---|
| `task_type` | math / alfworld |
| `question_uid` / `extra_info.index` | 题目标识 |
| `traj_uid` | 轨迹标识(题内第几条) |
| `correctness` | 0/1(math: sympy/mathd;alfworld: `info['won']`) |
| `student_full_traj` | 完整轨迹文本(math: prompt+response;alfworld: 多步 obs+action 拼接) |
| `response_length` | 有效 response token 数 |
| `teacher_type` | strong / self |
| `conditions` | dict:启用条件 → {`defined`, `teacher_logprob_mean`, `teacher_entropy_mean`, `topk_intersection_ratio_mean`, `ref_traj_uid`(轨迹特权时), `ref_traj_correct`, 逐 token 数组(logprob/topk_token_ids/topk_token_strs/topk_logprobs/entropy/topk_intersection_size/topk_intersection_ratio)} |
| `student_tokens` | 学生逐 token 数组(logprob/topk_*/entropy),同上结构 |
| `config_snapshot` | 运行配置快照(teacher_type, privileged_context, topk_k, rollout_n, seed, 模型路径) |

### 5.4 存储格式

**Parquet**(每题 N 条 → N 行,逐 token 数组用 list of lists,Parquet 原生嵌套)。一个条件矩阵运行 → 一个 parquet。
路径:`{trainer.default_local_dir}/analysis/{teacher_type}__{priv_flags}.parquet`(如 `self__answer,success_traj.parquet`)。
理由:token 级嵌套数据 JSONL 冗长难分析,Parquet 列式+嵌套适合 pandas/duckdb 离线分析。

### 5.5 复用与新增

| 能力 | 复用 | 新增 |
|---|---|---|
| 学生 rollout+logprob+熵 | rollout loop、`compute_log_prob(calculate_entropy=True)` | 学生 top-K+解码文本落盘 |
| 教师强模型 top-K 前向 | `compute_ref_log_prob_with_logits` | ref entropy + 解码文本落盘 + 接受特权前缀 input_ids |
| 教师自模型前向 | `actor_rollout_wg.compute_log_prob` | 同上 entropy + top-K + 解码 |
| 交集 | — | 张量集合运算小工具 |
| 特权前缀构造 | — | prompt builder(per task/condition) |
| 落盘 | — | Parquet writer(token 级嵌套) |

## 6. 执行流程(§4 定稿)

### 6.1 入口

`verl/trainer/main_ppo_multitask.py` 加 `analysis_only` 分支(镜像 `val_only`,`ray_trainer_multitask.py:1258`):读 config → 走新 `RayTrainerMultitask.run_analysis()` 而非 `fit()`。不初始化 critic/optimizer,不做 PPO update。

新增 config 块:
```yaml
analysis:
  enabled: true
  teacher_type: self            # strong | self
  privileged_context: [none, answer, success_traj, failure_traj]  # 按task过滤N/A
  topk_k: 10
  rollout_n: 8                  # 覆盖 env.rollout.n
  output_dir: ${trainer.default_local_dir}/analysis
  max_questions: 20             # 首轮小规模;上量调大/去掉
  seed: 42
```

### 6.2 阶段 A — 学生 rollout(每题 N 条)

- 复用 `TrajectoryCollector.multi_turn_loop`,`env.rollout.n = N`。Math 单轮 / ALFWorld 多轮。
- 捕获:response token、rollout logprob、correctness、**学生自身 top-K(id+解码+logprob)、学生逐 token 熵**。
- 保留每题 `ground_truth`(math)到 non_tensor_batch 供阶段 B。
- 阶段 A 结束按 `question_uid` 分组,得每题 N 条轨迹 + correctness,供阶段 B 抽样。

### 6.3 阶段 B — 教师打分(每条轨迹 × 每启用条件)

- 对每条目标轨迹:
  - 每个启用条件构造特权前缀(§4.2 矩阵)。
  - `success_traj`/`failure_traj`:同题其它轨迹按正确性筛池,**空池→`defined=false` 跳过**;非空→确定性种子抽 1 条,记 `ref_traj_uid`。
  - 教师 forced-decode 前向(特权前缀 + 学生完整轨迹):
    - `teacher_type=strong` → `MultiTaskRefWorker.compute_ref_log_prob_with_logits`(+ 新增 entropy)
    - `teacher_type=self` → `actor_rollout_wg.compute_log_prob`(+ entropy,走 `_forward_micro_batch_with_logits` 已有 top-K+熵)
    - `none`+`self` → 复用学生 rollout logprob,免前向
  - 捕获:教师逐 token logprob、教师自身 top-K(id+解码+logprob)、教师逐 token 熵、top-K 交集。
  - 按 student response token range 切片,保证逐 token 对齐。

### 6.4 worker 复用

- `strong`:沿用 `MultiTaskRefWorker`(逐 task 路由,已返回 `ref_logits_k`/`ref_topk_indices`)。改:(a) 打开 entropy、(b) 解码 top-K 落盘、(c) 接受特权前缀(把构造好的 input_ids 喂入,调整 attention_mask 与 response token range)。
- `self`:不加载 ref worker,教师前向直接调 `actor_rollout_wg.compute_log_prob`(同一 student 权重),走 actor `_forward_micro_batch_with_logits`(已有 top-K+熵)。特权前缀同样在喂入前拼接。

## 7. 离线分析(§5 降级)

**不实现分析脚本**。仅留可选的 schema 自检脚本(读 parquet,打印行列数、字段类型、空池统计),确保数据落盘正确。分析由用户自行进行。

## 8. 范围与非目标

- 非目标:实现相关性/AUC/交集率分布等分析脚本(用户自己做)。
- 非目标:从 ALFWorld oracle 在线提取专家动作序列(工程量大且脆弱;ALFWorld 的成功轨迹特权已覆盖"答案"语义)。
- 非目标:训练 / PPO update / critic / 梯度。
- 首轮规模:小规模跑通管道(math ~20题×8、alfworld ~10题×8),验证输出 schema 与对齐,再上量。

## 9. 风险与注意

- **token 对齐**:特权前缀加在前面、学生轨迹不动是逐 token 对齐的前提;教师前向必须按学生 response 的 token range 切片取信号。ALFWorld 多轮轨迹需把多步 response token 拼接后再统一切片。
- **特权前缀长度**:多轮 ALFWorld + 参考轨迹可能超 `max_prompt_length`;需对前缀做截断(截参考轨迹,不截学生轨迹),并在输出记录是否截断。
- **空池比例**:小规模(N=8)时 success/failure 空池比例可能偏高,影响该条件有效样本数;上量时 N 可调大。输出须含 `defined` 计数以便评估。
- **自教师 none sanity check**:应满足教师 logprob == 学生 rollout logprob;若不等则提示前向/温度不一致,作为实现正确性校验。
