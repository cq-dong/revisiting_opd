# 学生-教师 Logprob 统计工具 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 在 revisiting_opd 中新增 `analysis_only` 模式,对每题采集 N 条学生轨迹,记录逐 token 的学生 & 教师(强/自)logprob / top-K(含解码文本)/ 熵 / top-K 交集,在特权上下文(none/answer/success_traj/failure_traj)条件下,落盘 Parquet 供离线分析。

**Architecture:** 复用 verl 现有 rollout 引擎与 ref worker,新增一个统一的 `compute_analysis_signals` 前向接口(演员路径=自教师,ref 路径=强教师,返回相同的 4 个张量),一个特权前缀构造器(prefix token 拼在学生 prompt 前、response 不动以保证逐 token 对齐),以及一个 `run_analysis()` 编排(阶段 A 学生 rollout → 阶段 B 教师打分 → Parquet 落盘)。纯工具(top-K/交集/解码、前缀文本、Parquet schema)独立成文件、可单测。

**Tech Stack:** Python 3.10, PyTorch, verl(DataProto / FSDPWorker / MultiTaskRefWorker / Ray worker groups), vLLM rollout, transformers tokenizer, pyarrow(parquet)。

## Spec refinement (需用户确认,默认采用)

Spec §9 说"ALFWorld 多轮轨迹把多步 response token 拼接后统一切片"。这对真正的多轮生成不精确(第 2 轮 prompt 含第 1 轮的 obs+action,response token 不能简单拼接)。本计划改为:**ALFWorld 按轮打分**——每一轮学生生成的完整 `response`(含 `<think>` 推理 + `<action>` 动作,即该轮学生全部输出 token)作为一个教师打分单元;环境返回的 observation 不打分(见 Global Constraints)。特权前缀在该 episode 所有轮次间共享;episode 级 correctness(won)附到该 episode 所有轮次上。Math 仍为单轮。

## Global Constraints

- 不做训练 / PPO update / critic / 梯度。`analysis_only` 模式只采集。
- 教师 forced-decode 前向:**特权前缀 token 拼在学生 prompt 之前,学生 response token 不变**,保证逐 token 对齐。
- **只对学生生成的输出(`responses` 段)打分**:ALFWorld 等多轮环境中,环境返回的 observation 仅作为 prompt 上下文、**不进入教师/学生前向打分范围**;所有逐 token 信号(logprob/topK/熵/交集)只在 `responses` 段提取。observation 不做任何前向。
- 教师类型 `teacher_type ∈ {strong, self}`;特权 `privileged_context ⊆ {none, answer, success_traj, failure_traj}`,两者正交。
- per-task 启用:Math = {none, answer, success_traj, failure_traj};ALFWorld = {none, success_traj, failure_traj}(无 answer)。
- 轨迹特权前缀:Math 含答案行 + 1 条参考轨迹;ALFWorld 仅 1 条参考轨迹(无答案行)。
- 轨迹特权从同题**其它**轨迹按正确性筛池,随机抽 1 条,确定性种子(`hashlib.md5`,非内置 `hash`),记录 `ref_traj_uid`;空池→`defined=false` 跳过该条件。
- 存储 Parquet(嵌套 token 数组),路径 `{trainer.default_local_dir}/analysis/{teacher_type}__{priv_flags}.parquet`。
- 复用现有函数,最小新增;自教师 `none` 条件复用学生 rollout logprob,免重复前向。
- 首轮小规模:math ~20 题 × N=8、alfworld ~10 题 × N=8 跑通管道,再上量。

## 关键已有接口(已核实,供各 task 直接使用)

- `verl/workers/actor/dp_actor.py` `compute_log_prob_with_logits(data, kl_topk_k) -> (log_probs, entropys, kl_inputs)`,其中 `kl_inputs = {logits_k, logsumexp, topk_indices}`(topk_indices 在 kl_topk_k>0 时非 None)。**已算 entropy**。
- `verl/workers/actor/dp_actor.py` `_forward_micro_batch_with_logits(micro_batch, temperature, kl_topk_k=None, kl_topk_indices=None)` —— 底层前向,已算 logprob/entropy/topk_indices/logits_k/logsumexp。
- `verl/workers/fsdp_workers.py:757` `compute_log_prob_with_logits(data) -> DataProto{old_log_probs, entropys, actor_topk_indices}`(actor 路径,自教师用)。
- `verl/workers/multitask_ref_worker.py:388` `compute_ref_log_prob_with_logits(data) -> DataProto{ref_log_prob, ref_logits_k, ref_logsumexp, ref_topk_indices}`(强教师用,**丢弃了 entropy**,需补)。
- `verl/utils/torch_functional.py:131` `topk_logprobs_from_logits`、`logprobs_from_logits_for_indices`。
- `verl/trainer/ppo/ray_trainer_multitask.py:1258` `val_only` 分支(镜像做 `analysis_only`)。
- `agent_system/multi_turn_rollout/rollout_loop.py:513` `TrajectoryCollector.multi_turn_loop` —— rollout 入口;`gather_rollout_data` 返回 DataProto(含 `responses`、`rollout_log_probs`、`episode_rewards`)。
- correctness:alfworld `episode_rewards>0`(won→10),math `episode_rewards>0`(对→1)。
- `env_kwargs.ground_truth`(math)在 `rollout_loop.py:322` 被 pop 给 env 算 reward;阶段 A 需先保留一份副本到 `non_tensor_batch`。

## File Structure

- Create `verl/utils/analysis_signals.py` — 纯工具:从 logits_k+logsumexp 求 topk_logprobs、top-K 交集、解码 topk token 文本。
- Create `verl/utils/privileged_prefix.py` — 纯工具:按 (condition, task_type, ground_truth, ref_traj_text) 构造特权前缀文本。
- Create `verl/utils/analysis_io.py` — 纯工具:Parquet schema 定义 + writer + schema 自检。
- Create `verl/utils/teacher_input.py` — 用 tokenizer 把 (prefix_text, student_prompt_ids, student_response_ids) 拼成教师前向 DataProto(input_ids/attention_mask/position_ids/responses)。
- Modify `verl/workers/actor/dp_actor.py` — 加 `compute_analysis_signals(data, kl_topk_k)`,复用 `_forward_micro_batch_with_logits`,返回 (log_probs, entropys, topk_indices, topk_logprobs)。
- Modify `verl/workers/fsdp_workers.py` — 加注册方法 `compute_analysis_signals`(actor 路径)。
- Modify `verl/workers/multitask_ref_worker.py` — 加注册方法 `compute_analysis_signals`(ref 路径,逐 task 路由,捕获 entropy)。
- Modify `verl/trainer/ppo/ray_trainer_multitask.py` — 加 `run_analysis()` + 在 `fit()` 前的 `analysis_only` 分支;阶段 A/B 编排 + 落盘。
- Modify `verl/trainer/main_ppo_multitask.py` — `analysis.enabled` 时调 `run_analysis()`。
- Create `examples/opd/analysis/run_math.sh`、`examples/opd/analysis/run_alfworld.sh` — 小规模启动脚本。

---

### Task 1: 纯工具 analysis_signals.py(top-K logprob / 交集 / 解码)

**Files:**
- Create: `verl/utils/analysis_signals.py`
- Test: `tests/utils/test_analysis_signals.py`

**Interfaces:**
- Produces:
  - `topk_logprobs_from_logits_k(logits_k: Tensor, logsumexp: Tensor) -> Tensor` 形状 (..., K)
  - `topk_intersection_size(student_topk_indices: Tensor, teacher_topk_indices: Tensor) -> Tensor` 形状 (...,),int
  - `decode_topk_tokens(topk_indices: Tensor, tokenizer) -> List[List[str]]` 形状 (L, K) 二维字符串

- [ ] **Step 1: Write the failing test**

```python
# tests/utils/test_analysis_signals.py
import torch
from verl.utils.analysis_signals import (
    topk_logprobs_from_logits_k,
    topk_intersection_size,
    decode_topk_tokens,
)


class _FakeTokenizer:
    def decode(self, ids):
        return "".join(chr(97 + i % 26) for i in ids)  # naive


def test_topk_logprobs_from_logits_k():
    # logits_k = log_probs (already log-softmax) => logsumexp over k = 0
    logits_k = torch.log_softmax(torch.tensor([[1.0, 2.0, 3.0]]), dim=-1)
    logsumexp = torch.tensor([0.0])  # full-vocab logsumexp not needed when logits_k are logprobs
    out = topk_logprobs_from_logits_k(logits_k, logsumexp)
    # When logits_k are already log-probs and logsumexp matches, out == logits_k
    assert torch.allclose(out, logits_k, atol=1e-5)


def test_topk_logprobs_via_logsumexp():
    # logits_k are raw logits at top-k positions; full-vocab logsumexp provided
    logits_k = torch.tensor([[2.0, 1.0]])        # raw logits at 2 positions
    logsumexp = torch.tensor([3.0])              # logsumexp over full vocab
    out = topk_logprobs_from_logits_k(logits_k, logsumexp)
    expected = torch.tensor([[2.0, 1.0]]) - 3.0  # logprob = logit - logsumexp
    assert torch.allclose(out, expected, atol=1e-5)


def test_topk_intersection_size():
    s = torch.tensor([[1, 2, 3], [1, 2, 3]])
    t = torch.tensor([[3, 4, 5], [7, 8, 9]])
    out = topk_intersection_size(s, t)
    assert out.tolist() == [1, 0]


def test_decode_topk_tokens():
    idx = torch.tensor([[0, 1], [2, 3]])
    toks = decode_topk_tokens(idx, _FakeTokenizer())
    assert toks == [["a", "b"], ["c", "d"]]
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/utils/test_analysis_signals.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'verl.utils.analysis_signals'`

- [ ] **Step 3: Write minimal implementation**

```python
# verl/utils/analysis_signals.py
from typing import List
import torch


def topk_logprobs_from_logits_k(logits_k: torch.Tensor, logsumexp: torch.Tensor) -> torch.Tensor:
    """logprob of each top-k candidate = logit - logsumexp(full vocab).

    Args:
        logits_k: (..., K) raw logits at the top-k positions.
        logsumexp: (...,) logsumexp over the full vocabulary.
    Returns:
        (..., K) log-probabilities.
    """
    return logits_k - logsumexp.unsqueeze(-1)


def topk_intersection_size(student_topk_indices: torch.Tensor, teacher_topk_indices: torch.Tensor) -> torch.Tensor:
    """Count shared token ids between student and teacher top-k at each position.

    Args:
        student_topk_indices: (..., K) long
        teacher_topk_indices: (..., K) long
    Returns:
        (...,) long tensor of intersection sizes.
    """
    K = student_topk_indices.shape[-1]
    s = student_topk_indices.unsqueeze(-1)  # (..., K, 1)
    t = teacher_topk_indices.unsqueeze(-2)  # (..., 1, K)
    eq = (s == t).any(dim=-1)               # (..., K) is each student cand in teacher set
    return eq.sum(dim=-1)


def decode_topk_tokens(topk_indices: torch.Tensor, tokenizer) -> List[List[str]]:
    """Decode each top-k candidate token id to text.

    Args:
        topk_indices: (L, K) long, single sequence.
    Returns:
        (L, K) list of decoded strings.
    """
    L, K = topk_indices.shape
    out = []
    for i in range(L):
        out.append([tokenizer.decode([int(tid)]) for tid in topk_indices[i].tolist()])
    return out
```

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/utils/test_analysis_signals.py -v`
Expected: PASS (4 tests)

- [ ] **Step 5: Commit**

```bash
git add verl/utils/analysis_signals.py tests/utils/test_analysis_signals.py
git commit -m "feat(analysis): add top-K logprob/intersection/decode utils"
```

---

### Task 2: 纯工具 privileged_prefix.py(特权前缀文本)

**Files:**
- Create: `verl/utils/privileged_prefix.py`
- Test: `tests/utils/test_privileged_prefix.py`

**Interfaces:**
- Produces:
  - `build_privileged_prefix(condition: str, task_type: str, ground_truth: str | None, ref_traj_text: str | None) -> str`
  - `applicable_conditions(task_type: str) -> List[str]`

约定:前缀用真实换行(三引号 f-string),无答案行时省略答案行。ALFWorld 的 answer 条件返回 None(表示 N/A)。

- [ ] **Step 1: Write the failing test**

```python
# tests/utils/test_privileged_prefix.py
from verl.utils.privileged_prefix import build_privileged_prefix, applicable_conditions


def test_applicable_conditions_math():
    assert set(applicable_conditions("math")) == {"none", "answer", "success_traj", "failure_traj"}


def test_applicable_conditions_alfworld():
    assert set(applicable_conditions("alfworld")) == {"none", "success_traj", "failure_traj"}


def test_none_prefix_empty():
    assert build_privileged_prefix("none", "math", "42", None) == ""


def test_math_answer_prefix():
    p = build_privileged_prefix("answer", "math", "42", None)
    assert "42" in p
    assert "成功" not in p and "失败" not in p  # answer-only, no traj line


def test_math_success_traj_prefix_has_answer_and_traj():
    p = build_privileged_prefix("success_traj", "math", "42", "TRAJTEXT")
    assert "42" in p
    assert "TRAJTEXT" in p
    assert "成功" in p


def test_alfworld_success_traj_prefix_no_answer():
    p = build_privileged_prefix("success_traj", "alfworld", None, "TRAJTEXT")
    assert "TRAJTEXT" in p
    assert "成功" in p
    assert "答案" not in p  # alfworld has no answer line


def test_alfworld_answer_is_na():
    assert build_privileged_prefix("answer", "alfworld", None, None) is None
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/utils/test_privileged_prefix.py -v`
Expected: FAIL with `ModuleNotFoundError`

- [ ] **Step 3: Write minimal implementation**

```python
# verl/utils/privileged_prefix.py
from typing import List, Optional


def applicable_conditions(task_type: str) -> List[str]:
    if task_type == "math":
        return ["none", "answer", "success_traj", "failure_traj"]
    if task_type == "alfworld":
        return ["none", "success_traj", "failure_traj"]
    raise ValueError(f"unknown task_type {task_type}")


def build_privileged_prefix(
    condition: str,
    task_type: str,
    ground_truth: Optional[str],
    ref_traj_text: Optional[str],
) -> Optional[str]:
    """Build the privileged prefix text. Returns None if the condition is N/A for the task."""
    if condition not in applicable_conditions(task_type):
        return None
    if condition == "none":
        return ""

    has_answer = task_type == "math" and ground_truth is not None
    answer_line = f"[特权] 正确答案:{ground_truth}" if has_answer else None

    if condition == "answer":
        return answer_line  # math only

    # success_traj / failure_traj
    label = "成功" if condition == "success_traj" else "失败"
    traj_line = f"[特权] 同题{label}轨迹参考:{ref_traj_text}"

    if answer_line is not None:
        return answer_line + chr(10) + traj_line
    return traj_line
```

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/utils/test_privileged_prefix.py -v`
Expected: PASS (7 tests)

- [ ] **Step 5: Commit**

```bash
git add verl/utils/privileged_prefix.py tests/utils/test_privileged_prefix.py
git commit -m "feat(analysis): add privileged prefix builder"
```

---

### Task 3: 纯工具 analysis_io.py(Parquet schema + writer + 自检)

**Files:**
- Create: `verl/utils/analysis_io.py`
- Test: `tests/utils/test_analysis_io.py`

**Interfaces:**
- Produces:
  - `ANALYSIS_COLUMNS: dict` —— 列名→python 类型(供 writer 校验)
  - `write_analysis_parquet(rows: List[dict], path: str) -> None`
  - `selfcheck_parquet(path: str) -> dict` —— 返回 {n_rows, columns, defined_counts_per_condition}

每行(row)结构(spec §5.3):`task_type, question_uid, traj_uid, correctness, student_full_traj, response_length, teacher_type, conditions(dict), student_tokens(dict), config_snapshot(dict)`。其中 `conditions[cond]` 含 `defined, teacher_logprob_mean, teacher_entropy_mean, topk_intersection_ratio_mean, ref_traj_uid, ref_traj_correct` + 逐 token 数组(`logprob, topk_token_ids, topk_token_strs, topk_logprobs, entropy, topk_intersection_size, topk_intersection_ratio`)。逐 token 数组用 list of lists。

- [ ] **Step 1: Write the failing test**

```python
# tests/utils/test_analysis_io.py
import os
import tempfile
import pandas as pd
from verl.utils.analysis_io import write_analysis_parquet, selfcheck_parquet


def _sample_row(defined=True):
    cond = {
        "defined": defined,
        "teacher_logprob_mean": -1.0 if defined else None,
        "teacher_entropy_mean": 0.5 if defined else None,
        "topk_intersection_ratio_mean": 0.3 if defined else None,
        "ref_traj_uid": "t0" if defined else None,
        "ref_traj_correct": True if defined else None,
        "logprob": [[-1.0, -2.0]] if defined else None,
        "topk_token_ids": [[1, 2]] if defined else None,
        "topk_token_strs": [["a", "b"]] if defined else None,
        "topk_logprobs": [[-1.0, -2.0]] if defined else None,
        "entropy": [[0.5, 0.6]] if defined else None,
        "topk_intersection_size": [[1, 0]] if defined else None,
        "topk_intersection_ratio": [[0.5, 0.0]] if defined else None,
    }
    return {
        "task_type": "math",
        "question_uid": "q0",
        "traj_uid": "t1",
        "correctness": 1,
        "student_full_traj": "prompt+resp",
        "response_length": 2,
        "teacher_type": "self",
        "conditions": {"none": cond},
        "student_tokens": {"logprob": [[-1.0, -2.0]], "entropy": [[0.5, 0.6]],
                           "topk_token_ids": [[1, 2]], "topk_token_strs": [["a", "b"]],
                           "topk_logprobs": [[-1.0, -2.0]]},
        "config_snapshot": {"teacher_type": "self", "topk_k": 2},
    }


def test_write_and_selfcheck():
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "out.parquet")
        write_analysis_parquet([_sample_row(True), _sample_row(False)], p)
        df = pd.read_parquet(p)
        assert len(df) == 2
        sc = selfcheck_parquet(p)
        assert sc["n_rows"] == 2
        assert "none" in sc["defined_counts"]
        assert sc["defined_counts"]["none"]["defined"] == 1
        assert sc["defined_counts"]["none"]["undefined"] == 1
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/utils/test_analysis_io.py -v`
Expected: FAIL with `ModuleNotFoundError`

- [ ] **Step 3: Write minimal implementation**

```python
# verl/utils/analysis_io.py
import os
from typing import Any, Dict, List
import pandas as pd


def write_analysis_parquet(rows: List[Dict[str, Any]], path: str) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_parquet(path, index=False)


def selfcheck_parquet(path: str) -> Dict[str, Any]:
    df = pd.read_parquet(path)
    defined_counts: Dict[str, Dict[str, int]] = {}
    for _, row in df.iterrows():
        conds = row["conditions"]
        for cond_name, cond_data in conds.items():
            slot = defined_counts.setdefault(cond_name, {"defined": 0, "undefined": 0})
            if cond_data.get("defined"):
                slot["defined"] += 1
            else:
                slot["undefined"] += 1
    return {
        "n_rows": len(df),
        "columns": list(df.columns),
        "defined_counts": defined_counts,
    }
```

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/utils/test_analysis_io.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add verl/utils/analysis_io.py tests/utils/test_analysis_io.py
git commit -m "feat(analysis): add parquet schema, writer, selfcheck"
```

---

### Task 4: 教师输入构造 teacher_input.py(token 对齐)

**Files:**
- Create: `verl/utils/teacher_input.py`
- Test: `tests/utils/test_teacher_input.py`

**Interfaces:**
- Consumes: `build_privileged_prefix` (Task 2)
- Produces:
  - `build_teacher_dataproto_fields(prefix_text: str, student_prompt_ids: List[int], student_response_ids: List[int]) -> dict`
    返回 `{input_ids, attention_mask, position_ids, responses}`(均 1-D list,prompt+response 拼成单条序列;responses 为 student_response_ids,用于 worker 切最后 L 个位置)。prefix_text 为空串时 prefix_ids=[]。
  - 约定:input_ids = prefix_ids + student_prompt_ids + student_response_ids;attention_mask 全 1;position_ids = 0..len-1;responses = student_response_ids。

- [ ] **Step 1: Write the failing test**

```python
# tests/utils/test_teacher_input.py
from verl.utils.teacher_input import build_teacher_dataproto_fields


def _tok(text):
    return [ord(c) for c in text]  # naive char->int tokenizer


def test_build_no_prefix():
    f = build_teacher_dataproto_fields("", [10, 11], [20, 21])
    assert f["input_ids"] == [10, 11, 20, 21]
    assert f["responses"] == [20, 21]
    assert f["attention_mask"] == [1, 1, 1, 1]
    assert f["position_ids"] == [0, 1, 2, 3]


def test_build_with_prefix():
    # pretend tokenizer maps "AB" -> [1,2]
    class T:
        def encode(self, text, add_special_tokens=False):
            return [ord(c) for c in text]
    f = build_teacher_dataproto_fields("AB", [10, 11], [20, 21], tokenizer=T())
    assert f["input_ids"] == [65, 66, 10, 11, 20, 21]
    assert f["responses"] == [20, 21]
    assert f["position_ids"] == [0, 1, 2, 3, 4, 5]


def test_response_alignment_unchanged_by_prefix():
    # response ids are byte-identical and at the tail regardless of prefix
    base = build_teacher_dataproto_fields("", [10], [20, 21])
    withp = build_teacher_dataproto_fields("X", [10], [20, 21], tokenizer=_Tok())
    assert base["responses"] == withp["responses"] == [20, 21]


class _Tok:
    def encode(self, text, add_special_tokens=False):
        return [ord(c) for c in text]
```

注:`build_teacher_dataproto_fields` 默认用一个传入的 `tokenizer.encode(prefix_text, add_special_tokens=False)` 把前缀文本转 id;若不传 tokenizer 则要求 prefix_text 为空(prefix_ids=[])。

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/utils/test_teacher_input.py -v`
Expected: FAIL with `ModuleNotFoundError`

- [ ] **Step 3: Write minimal implementation**

```python
# verl/utils/teacher_input.py
from typing import List


def build_teacher_dataproto_fields(
    prefix_text: str,
    student_prompt_ids: List[int],
    student_response_ids: List[int],
    tokenizer=None,
) -> dict:
    if prefix_text:
        assert tokenizer is not None, "tokenizer required when prefix_text is non-empty"
        prefix_ids = tokenizer.encode(prefix_text, add_special_tokens=False)
    else:
        prefix_ids = []
    input_ids = prefix_ids + list(student_prompt_ids) + list(student_response_ids)
    n = len(input_ids)
    return {
        "input_ids": input_ids,
        "attention_mask": [1] * n,
        "position_ids": list(range(n)),
        "responses": list(student_response_ids),
    }
```

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/utils/test_teacher_input.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add verl/utils/teacher_input.py tests/utils/test_teacher_input.py
git commit -m "feat(analysis): add teacher input builder with response-token alignment"
```

---

### Task 5: 演员 compute_analysis_signals(自教师前向)

**Files:**
- Modify: `verl/workers/actor/dp_actor.py`(加方法)
- Modify: `verl/workers/fsdp_workers.py`(加注册方法,actor 路径,约 757 附近新增)
- Test: `tests/workers/test_analysis_signals_actor.py`(形状契约测试,用 mock forward)

**Interfaces:**
- Consumes: `_forward_micro_batch_with_logits`(dp_actor 已有),`topk_logprobs_from_logits_k`(Task 1)
- Produces:
  - `dp_actor.AnalysisSignals` 返回: `(log_probs (bs,L), entropys (bs,L), topk_indices (bs,L,K), topk_logprobs (bs,L,K))`
  - `FSDPWorker.compute_analysis_signals(data: DataProto) -> DataProto`,batch 含 `log_probs, entropys, topk_indices, topk_logprobs`;`data.meta_info["kl_topk_k"]=K`,`data.meta_info["temperature"]`。

实现要点:复用 `compute_log_prob_with_logits` 的微批循环,但额外从 `kl_inputs` 取 `logits_k`+`logsumexp` 算 `topk_logprobs = topk_logprobs_from_logits_k(logits_k, logsumexp)`,并返回 `topk_indices`。注意 dynamic_bsz reorder 同样应用于 topk_logprobs。

- [ ] **Step 1: Write the failing test(形状契约,mock 底层 forward)**

```python
# tests/workers/test_analysis_signals_actor.py
import torch
from unittest.mock import MagicMock, patch


def test_compute_analysis_signals_shape(monkeypatch):
    from verl.workers.actor import dp_actor

    bs, L, K = 2, 3, 4
    fake_log_probs = torch.zeros(bs, L)
    fake_entropy = torch.ones(bs, L)
    fake_kl_inputs = {
        "logits_k": torch.zeros(bs, L, K),
        "logsumexp": torch.zeros(bs, L),
        "topk_indices": torch.zeros(bs, L, K, dtype=torch.long),
    }

    actor = dp_actor.DataParallelPPOActor.__new__(dp_actor.DataParallelPPOActor)
    # mock _forward_micro_batch_with_logits to return (entropy, log_probs, kl_inputs)
    actor._forward_micro_batch_with_logits = MagicMock(
        return_value=(fake_entropy, fake_log_probs, fake_kl_inputs)
    )
    # avoid real micro-batching: feed one micro batch
    fake_micro = {"input_ids": torch.zeros(1, 5, dtype=torch.long)}
    monkeypatch.setattr(dp_actor, "rearrange_micro_batches", lambda **kw: ([fake_micro], [[0]]))

    log_probs, entropys, topk_indices, topk_logprobs = actor.compute_analysis_signals(
        micro_batches=[fake_micro], temperature=1.0, kl_topk_k=K
    )
    assert log_probs.shape == (bs, L)
    assert entropys.shape == (bs, L)
    assert topk_indices.shape == (bs, L, K)
    assert topk_logprobs.shape == (bs, L, K)
```

注:此测试用 mock 验证返回 4 元组与形状;真实前向在小规模运行(Task 9/10)验证。

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/workers/test_analysis_signals_actor.py -v`
Expected: FAIL with `AttributeError: compute_analysis_signals not found`

- [ ] **Step 3: Write minimal implementation(dp_actor.py 加方法)**

在 `dp_actor.py` 的 `compute_log_prob_with_logits` 方法之后,新增:

```python
def compute_analysis_signals(self, micro_batches, temperature, kl_topk_k):
    """One forward returning per-token (log_probs, entropys, topk_indices, topk_logprobs).

    Reuses _forward_micro_batch_with_logits. topk_logprobs = logits_k - logsumexp.
    """
    import itertools
    from verl.utils.analysis_signals import topk_logprobs_from_logits_k

    log_probs_lst, entropy_list, topk_idx_list, topk_lp_list = [], [], [], []
    for micro_batch in micro_batches:
        with torch.no_grad():
            entropy, log_probs, kl_inputs = self._forward_micro_batch_with_logits(
                micro_batch, temperature=temperature, kl_topk_k=kl_topk_k
            )
        logits_k = kl_inputs["logits_k"]
        logsumexp = kl_inputs["logsumexp"]
        topk_indices = kl_inputs["topk_indices"]
        topk_logprobs = topk_logprobs_from_logits_k(logits_k, logsumexp)
        log_probs_lst.append(log_probs)
        entropy_list.append(entropy)
        topk_idx_list.append(topk_indices)
        topk_lp_list.append(topk_logprobs)
    return (
        torch.concat(log_probs_lst, dim=0),
        torch.concat(entropy_list, dim=0),
        torch.concat(topk_idx_list, dim=0),
        torch.concat(topk_lp_list, dim=0),
    )
```

(若 dynamic_bsz 需 reorder,沿用 `compute_log_prob_with_logits` 的 revert_indices 处理;小规模首跑可先固定 micro_batch_size 路径。)

- [ ] **Step 4: 加 fsdp_workers.py 注册方法(actor 路径)**

在 `fsdp_workers.py` `compute_log_prob_with_logits`(757)之后新增:

```python
@register(dispatch_mode=Dispatch.DP_COMPUTE_PROTO)
def compute_analysis_signals(self, data: DataProto) -> DataProto:
    """Analysis forward (actor path / self-teacher). Returns log_probs, entropys,
    topk_indices, topk_logprobs over the student response tokens."""
    data = data.to('cuda')
    assert self._is_rollout
    if self._is_offload_param:
        load_fsdp_model_to_gpu(self.actor_module_fsdp)
    data.batch = data.batch.cuda()
    micro_batch_size = self.config.rollout.log_prob_micro_batch_size_per_gpu
    data.meta_info['micro_batch_size'] = micro_batch_size
    data.meta_info['temperature'] = self.config.rollout.temperature
    data.meta_info['max_token_len'] = self.config.rollout.log_prob_max_token_len_per_gpu
    data.meta_info['use_dynamic_bsz'] = self.config.rollout.log_prob_use_dynamic_bsz
    meta_info = {'eos_token_id': self.tokenizer.eos_token_id, 'pad_token_id': self.tokenizer.pad_token_id}
    data.meta_info.update(meta_info)
    kl_topk_k = data.meta_info.pop("kl_topk_k")
    temperature = self.config.rollout.temperature

    select_keys = ["responses", "input_ids", "attention_mask", "position_ids"]
    batch = data.select(batch_keys=select_keys).batch
    micro_batches = batch.split(micro_batch_size)
    mb_list = [{**mb.batch} if isinstance(mb, DataProto) else mb for mb in micro_batches]

    with self.ulysses_sharding_manager:
        data = self.ulysses_sharding_manager.preprocess_data(data)
        log_probs, entropys, topk_indices, topk_logprobs = self.actor.compute_analysis_signals(
            micro_batches=mb_list, temperature=temperature, kl_topk_k=kl_topk_k
        )
        tensors = {
            "log_probs": log_probs,
            "entropys": entropys,
            "topk_indices": topk_indices,
            "topk_logprobs": topk_logprobs,
        }
        output = DataProto.from_dict(tensors=tensors)
        output = self.ulysses_sharding_manager.postprocess_data(output)
    output = output.to('cpu')
    if self._is_offload_param:
        offload_fsdp_model_to_cpu(self.actor_module_fsdp)
    return output
```

- [ ] **Step 5: Run test to verify it passes**

Run: `pytest tests/workers/test_analysis_signals_actor.py -v`
Expected: PASS

- [ ] **Step 6: Commit**

```bash
git add verl/workers/actor/dp_actor.py verl/workers/fsdp_workers.py tests/workers/test_analysis_signals_actor.py
git commit -m "feat(analysis): add actor compute_analysis_signals (self-teacher forward)"
```

---

### Task 6: ref compute_analysis_signals(强教师前向,捕获 entropy)

**Files:**
- Modify: `verl/workers/multitask_ref_worker.py`(加注册方法,逐 task 路由)
- Test: `tests/workers/test_analysis_signals_ref.py`(契约测试)

**Interfaces:**
- Consumes: `dp_actor.compute_analysis_signals`(Task 5,ref_policy 即 task-specific 的 dp_actor 实例)、`topk_logprobs_from_logits_k`(Task 1)
- Produces: `MultiTaskRefWorker.compute_analysis_signals(data: DataProto) -> DataProto`,batch 含 `log_probs, entropys, topk_indices, topk_logprobs`;与 Task 5 完全同构(统一接口)。`data.meta_info["kl_topk_k"]=K`,逐 task 路由(同 `compute_ref_log_prob_with_logits` 的 task_type 校验)。

实现要点:镜像 `multitask_ref_worker.py:388` `compute_ref_log_prob_with_logits`,但调 `ref_policy.compute_analysis_signals`(而非 `compute_log_prob_with_logits`),从而捕获 entropy + topk_logprobs。

- [ ] **Step 1: Write the failing test(契约)**

```python
# tests/workers/test_analysis_signals_ref.py
import torch
from unittest.mock import MagicMock


def test_ref_compute_analysis_signals_routes_by_task():
    from verl.workers import multitask_ref_worker as m

    bs, L, K = 1, 2, 3
    ref_policy = MagicMock()
    ref_policy.compute_analysis_signals.return_value = (
        torch.zeros(bs, L), torch.ones(bs, L),
        torch.zeros(bs, L, K, dtype=torch.long), torch.zeros(bs, L, K),
    )

    worker = m.MultiTaskRefWorker.__new__(m.MultiTaskRefWorker)
    worker.task_ref_models = {"math": ref_policy}
    worker.config = MagicMock()
    worker.config.ref.log_prob_micro_batch_size_per_gpu = 1
    worker.config.ref.log_prob_max_token_len_per_gpu = 128
    worker.config.ref.log_prob_use_dynamic_bsz = False
    worker.config.rollout.temperature = 1.0
    worker.ulysses_sharding_manager = MagicMock()
    sm = worker.ulysses_sharding_manager
    sm.preprocess_data.side_effect = lambda x: x
    sm.postprocess_data.side_effect = lambda x: x

    from verl import DataProto
    import torch
    batch = {
        "input_ids": torch.zeros(bs, 5, dtype=torch.long),
        "attention_mask": torch.ones(bs, 5, dtype=torch.long),
        "position_ids": torch.arange(5).unsqueeze(0).repeat(bs, 1),
        "responses": torch.zeros(bs, L, dtype=torch.long),
    }
    data = DataProto.from_dict(tensors=batch,
                               non_tensor_batch={"task_type": ["math"]},
                               meta_info={"kl_topk_k": K})
    out = worker.compute_analysis_signals(data)
    assert "entropys" in out.batch
    assert out.batch["topk_logprobs"].shape == (bs, L, K)
    ref_policy.compute_analysis_signals.assert_called_once()
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/workers/test_analysis_signals_ref.py -v`
Expected: FAIL with `AttributeError: compute_analysis_signals not found`

- [ ] **Step 3: Write minimal implementation(multitask_ref_worker.py)**

在 `compute_ref_log_prob_with_logits`(388)之后新增:

```python
@register(dispatch_mode=Dispatch.DP_COMPUTE_PROTO)
def compute_analysis_signals(self, data: DataProto):
    """Analysis forward (ref path / strong teacher). Captures entropy (unlike
    compute_ref_log_prob_with_logits which drops it). Per-task routing."""
    kl_topk_k = data.meta_info.get("kl_topk_k", 10)
    if 'task_type' not in data.non_tensor_batch:
        raise ValueError("task_type not found in batch.")
    task_types = data.non_tensor_batch['task_type']
    unique_tasks = set(task_types)
    if len(unique_tasks) != 1:
        raise ValueError(f"Mixed task batch: {unique_tasks}. Sequential batching required.")
    task_name = list(unique_tasks)[0]
    if task_name not in self.task_ref_models:
        raise ValueError(f"No ref model for task '{task_name}'.")
    ref_policy = self.task_ref_models[task_name]

    data = data.to(get_torch_device().current_device())
    data.meta_info["micro_batch_size"] = self.config.ref.log_prob_micro_batch_size_per_gpu
    data.meta_info["temperature"] = self.config.rollout.temperature
    data.meta_info["max_token_len"] = self.config.ref.log_prob_max_token_len_per_gpu
    data.meta_info["use_dynamic_bsz"] = self.config.ref.log_prob_use_dynamic_bsz

    select_keys = ["responses", "input_ids", "attention_mask", "position_ids"]
    batch = data.select(batch_keys=select_keys).batch
    micro_batch_size = self.config.ref.log_prob_micro_batch_size_per_gpu
    micro_batches = batch.split(micro_batch_size)
    mb_list = [{**mb.batch} if isinstance(mb, DataProto) else mb for mb in micro_batches]

    with self.ulysses_sharding_manager:
        data = self.ulysses_sharding_manager.preprocess_data(data)
        log_probs, entropys, topk_indices, topk_logprobs = ref_policy.compute_analysis_signals(
            micro_batches=mb_list, temperature=self.config.rollout.temperature, kl_topk_k=kl_topk_k
        )
        tensors = {
            "log_probs": log_probs,
            "entropys": entropys,
            "topk_indices": topk_indices,
            "topk_logprobs": topk_logprobs,
        }
        output = DataProto.from_dict(tensors=tensors)
        output = self.ulysses_sharding_manager.postprocess_data(output)
    output = output.to("cpu")

    from verl.utils.fsdp_utils import fsdp_version
    if self.world_size > 1 and fsdp_version(ref_policy.actor_module) == 1:
        ref_policy.actor_module._handle.reshard(True)
    return output
```

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/workers/test_analysis_signals_ref.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add verl/workers/multitask_ref_worker.py tests/workers/test_analysis_signals_ref.py
git commit -m "feat(analysis): add ref compute_analysis_signals (strong teacher, captures entropy)"
```

---

### Task 7: run_analysis() 编排(阶段 A rollout + 阶段 B 打分 + 落盘)

**Files:**
- Modify: `verl/trainer/ppo/ray_trainer_multitask.py`(加 `run_analysis` 方法)
- Test: 手动小规模验证(Task 9/10);本 task 逻辑较重,以代码审查 + 小规模运行为准。

**Interfaces:**
- Consumes: Tasks 1–6(`build_privileged_prefix`, `build_teacher_dataproto_fields`, `compute_analysis_signals` 两路径, `write_analysis_parquet`, `decode_topk_tokens`, `topk_intersection_size`)。
- Consumes(已有):`TrajectoryCollector.multi_turn_loop`(`rollout_loop.py:513`)做阶段 A rollout;`actor_rollout_wg`(自教师)/ `ref_policy_wg`(强教师)做阶段 B 前向。
- Produces:`run_analysis(self)` 方法,落盘 `{output_dir}/{teacher_type}__{priv_flags}.parquet`。

**阶段 A(学生 rollout)数据捕获(每条轨迹/每轮):**
- `student_prompt_ids`、`student_response_ids`、`response_text`、`rollout_log_probs`(逐 token)、`correctness`(episode_rewards>0)、`ground_truth`(math,从 env_kwargs 副本)、`task_type`、`question_uid`(extra_info.index)、`traj_uid`、`student_full_traj`。
- 学生自身 top-K+熵:对每条轨迹/每轮,用 `actor_rollout_wg.compute_analysis_signals` 在 [prompt+response] 上重算(与自教师 `none` 共用一次前向;自教师时 `none` 条件直接复用此结果)。

**阶段 B(教师打分):**
- 按 `question_uid` 分组得每题 N 条轨迹 + correctness。
- 对每条目标轨迹 × 每个启用条件:
  - `success_traj`/`failure_traj`:从同题其它轨迹按 correctness 筛池;空池→`defined=false` 跳过;非空→`hashlib.md5` 种子抽 1 条,记 `ref_traj_uid`/`ref_traj_correct`。
  - `build_privileged_prefix` → `build_teacher_dataproto_fields`(prefix+student_prompt_ids+student_response_ids)→ DataProto。
  - 强教师:`ref_policy_wg.compute_analysis_signals`;自教师:`actor_rollout_wg.compute_analysis_signals`;自教师 `none`→复用阶段 A 学生结果,免前向。
  - 取教师 `log_probs/entropys/topk_indices/topk_logprobs`(已在 response 段,逐 token 对齐)。
  - `topk_intersection_size(student_topk_indices, teacher_topk_indices)`、`decode_topk_tokens` 两侧。
  - 汇总进 `conditions[cond]`。

- [ ] **Step 1: 实现 run_analysis(在 RayPPOTrainer 类内,fit() 旁)**

```python
def run_analysis(self):
    """Analysis-only: stage A rollout + stage B teacher scoring + parquet dump."""
    import hashlib
    import random
    from collections import defaultdict
    import torch
    from verl.utils.privileged_prefix import build_privileged_prefix, applicable_conditions
    from verl.utils.teacher_input import build_teacher_dataproto_fields
    from verl.utils.analysis_signals import topk_intersection_size, decode_topk_tokens
    from verl.utils.analysis_io import write_analysis_parquet
    from verl import DataProto

    cfg = self.config.analysis
    teacher_type = cfg.teacher_type
    conds = list(cfg.privileged_context)
    K = cfg.topk_k
    N = cfg.rollout_n
    out_dir = cfg.output_dir
    seed = cfg.get("seed", 42)
    max_q = cfg.get("max_questions", None)
    self.global_steps = 0

    # --- Stage A: student rollout (one batch over dataset, env.rollout.n = N) ---
    self.config.env.rollout.n = N
    rows = []
    n_q = 0
    # group trajectories by question for stage B reference sampling
    by_question = defaultdict(list)  # question_uid -> list of row dicts

    for batch_dict in self.train_dataloader:
        if max_q is not None and n_q >= max_q:
            break
        batch = DataProto.from_single_dict(batch_dict)
        # retain ground_truth (math) before env pops env_kwargs
        question_uids = batch.non_tensor_batch.get("extra_info", [{}])
        question_uids = [e.get("index", i) for i, e in enumerate(question_uids)]
        task_types = batch.non_tensor_batch.get("task_type", ["math"] * len(question_uids))
        ground_truths = []
        for ek in batch.non_tensor_batch.get("env_kwargs", [{}]):
            ground_truths.append(ek.get("ground_truth") if isinstance(ek, dict) else None)

        # run rollout via the existing trajectory collector
        rollout_result = self._run_rollout_for_analysis(batch)  # see Step 2
        # rollout_result: DataProto with per-step rows flattened; see Step 2 for shape
        per_traj = self._split_rollout_by_trajectory(rollout_result, question_uids, task_types, ground_truths)

        for tr in per_traj:
            tr["teacher_type"] = teacher_type
            by_question[tr["question_uid"]].append(tr)
            rows.append(tr)
        n_q += len(set(question_uids))

    # --- Stage A2: student own top-K + entropy (one forward per traj/turn) ---
    for tr in rows:
        s = self._score_student_signals(tr, K)  # returns dict with logprob/entropy/topk_*/length
        tr["student_tokens"] = s
        tr["response_length"] = s["length"]

    # --- Stage B: teacher scoring per traj x condition ---
    for tr in rows:
        tr["conditions"] = {}
        for cond in conds:
            if cond not in applicable_conditions(tr["task_type"]):
                continue
            ref_uid, ref_correct, ref_text = None, None, None
            if cond in ("success_traj", "failure_traj"):
                want_correct = (cond == "success_traj")
                pool = [r for r in by_question[tr["question_uid"]]
                        if r["traj_uid"] != tr["traj_uid"] and r["correctness"] == (1 if want_correct else 0)]
                if not pool:
                    tr["conditions"][cond] = {"defined": False}
                    continue
                h = hashlib.md5(f"{tr['question_uid']}|{tr['traj_uid']}|{cond}|{seed}".encode()).hexdigest()
                ref = random.Random(int(h[:8], 16)).choice(pool)
                ref_uid, ref_correct, ref_text = ref["traj_uid"], bool(ref["correctness"]), ref["student_full_traj"]

            prefix = build_privileged_prefix(cond, tr["task_type"],
                                             tr.get("ground_truth"), ref_text)
            # self-teacher none -> reuse student signals
            if teacher_type == "self" and cond == "none":
                s = tr["student_tokens"]
                inter = topk_intersection_size(
                    torch.tensor(s["topk_token_ids"]),
                    torch.tensor(s["topk_token_ids"]),
                ).tolist()
                tr["conditions"][cond] = self._pack_cond(s, inter, ref_uid, ref_correct, defined=True)
                continue

            fields = build_teacher_dataproto_fields(
                prefix or "", tr["student_prompt_ids"], tr["student_response_ids"],
                tokenizer=self.tokenizer,
            )
            tdata = DataProto.from_dict(
                tensors={k: torch.tensor([v]) for k, v in fields.items()},
                non_tensor_batch={"task_type": [tr["task_type"]]},
                meta_info={"kl_topk_k": K, "temperature": self.config.rollout.temperature},
            )
            if teacher_type == "strong":
                out = self.ref_policy_wg.compute_analysis_signals(tdata)
            else:
                out = self.actor_rollout_wg.compute_analysis_signals(tdata)
            lp = out.batch["log_probs"][0].tolist()
            ent = out.batch["entropys"][0].tolist()
            t_idx = out.batch["topk_indices"][0]
            t_lp = out.batch["topk_logprobs"][0].tolist()
            s_idx = torch.tensor(tr["student_tokens"]["topk_token_ids"])
            inter = topk_intersection_size(s_idx, t_idx).tolist()
            cond_data = {
                "defined": True,
                "teacher_logprob_mean": float(sum(lp) / max(len(lp), 1)),
                "teacher_entropy_mean": float(sum(ent) / max(len(ent), 1)),
                "topk_intersection_ratio_mean": float(sum(inter) / max(len(inter) * K, 1)),
                "ref_traj_uid": ref_uid,
                "ref_traj_correct": ref_correct,
                "logprob": lp,
                "topk_token_ids": t_idx.tolist(),
                "topk_token_strs": decode_topk_tokens(t_idx, self.tokenizer),
                "topk_logprobs": t_lp,
                "entropy": ent,
                "topk_intersection_size": inter,
                "topk_intersection_ratio": [x / K for x in inter],
            }
            tr["conditions"][cond] = cond_data

    # --- dump ---
    priv_flags = ",".join(conds)
    path = f"{out_dir}/{teacher_type}__{priv_flags}.parquet"
    for tr in rows:
        tr["config_snapshot"] = {
            "teacher_type": teacher_type, "privileged_context": conds,
            "topk_k": K, "rollout_n": N, "seed": seed,
        }
    write_analysis_parquet(rows, path)
    print(f"[analysis] wrote {len(rows)} rows -> {path}")
```

- [ ] **Step 2: 实现辅助方法 `_run_rollout_for_analysis` / `_split_rollout_by_trajectory` / `_score_student_signals` / `_pack_cond`**

这些方法封装阶段 A 的 rollout 调用、按轨迹切分、学生信号前向、条件打包。其中 `_run_rollout_for_analysis` 直接调 `self.trajectory_collector.multi_turn_loop(...)`(已存在),返回 flatten 后的 DataProto;`_split_rollout_by_trajectory` 按 episode 边界切出每条轨迹的 `student_prompt_ids`/`student_response_ids`/`response_text`/`correctness`/`student_full_traj`(math 单轮、alfworld 多轮逐轮);`_score_student_signals` 用 `actor_rollout_wg.compute_analysis_signals` 在 [prompt+response] 上重算学生 top-K+熵。

由于这些方法依赖 verl rollout 内部数据结构,实现时以 `ray_trainer_multitask.py` 现有 rollout 调用(`fit()` 内的 `generate_sequences`+env step 流程)为模板镜像,确保拿到 `responses`、`rollout_log_probs`、`episode_rewards`、`input_ids`(prompt)。逐字段对齐 `gather_rollout_data` 输出。

- [ ] **Step 3: 手动小规模验证(在 Task 9 math 脚本上跑)**

见 Task 9。本 task 不单独跑,审查代码后随 Task 9 一起验证。

- [ ] **Step 4: Commit**

```bash
git add verl/trainer/ppo/ray_trainer_multitask.py
git commit -m "feat(analysis): add run_analysis orchestration (stage A rollout + stage B scoring + parquet)"
```

---

### Task 8: analysis_only 入口 + config(main_ppo_multitask)

**Files:**
- Modify: `verl/trainer/ppo/ray_trainer_multitask.py`(`fit()` 前加 `analysis_only` 分支,约 1258 旁)
- Modify: `verl/trainer/main_ppo_multitask.py`(`run_ppo` 内传 config 即可,分支在 trainer 侧)
- Modify: `recipe/multitask_opd/config/multitask_trainer.yaml`(加 `analysis` 块示例,可注释)
- Test: 手动验证(Task 9)。

**Interfaces:**
- Produces:`trainer.analysis_only=True` 时 `fit()` 入口直接调 `self.run_analysis()` 并 return(镜像 `val_only`)。`analysis.enabled` 作为顶层开关。

- [ ] **Step 1: 在 fit() 开头加 analysis_only 分支**

在 `ray_trainer_multitask.py` `fit()` 内、`_load_checkpoint()` 之前或之后,加:

```python
if self.config.get("analysis", {}).get("enabled", False):
    self.run_analysis()
    return
```

- [ ] **Step 2: 在 multitask_trainer.yaml 末尾加示例 config 块(注释)**

```yaml
# analysis:
#   enabled: false
#   teacher_type: self            # strong | self
#   privileged_context: [none, answer, success_traj, failure_traj]
#   topk_k: 10
#   rollout_n: 8
#   output_dir: ${trainer.default_local_dir}/analysis
#   max_questions: 20
#   seed: 42
```

- [ ] **Step 3: 手动验证(Task 9 脚本带 analysis.enabled=true 跑通)**

- [ ] **Step 4: Commit**

```bash
git add verl/trainer/ppo/ray_trainer_multitask.py recipe/multitask_opd/config/multitask_trainer.yaml
git commit -m "feat(analysis): add analysis_only entry branch and config block"
```

---

### Task 9: math 小规模启动脚本 + 跑通

**Files:**
- Create: `examples/opd/analysis/run_math.sh`
- Test: 实跑。

- [ ] **Step 1: 写脚本(镜像 examples/opd/opd_math_qwen2.5-7b_it.sh,加 analysis 块)**

```bash
#!/usr/bin/env bash
set -x
STUDENT_MODEL=${STUDENT_MODEL:-"/path/to/Qwen2.5-7B-Instruct"}
MATH_TEACHER=${MATH_TEACHER:-"/path/to/OpenThinker3-7B"}
TRAIN_DATA=${TRAIN_DATA:-"./data/math_opd/test.parquet"}
TEACHER_TYPE=${TEACHER_TYPE:-self}   # strong | self

python3 -m verl.trainer.main_ppo_multitask \
  +analysis.enabled=true \
  +analysis.teacher_type=${TEACHER_TYPE} \
  +analysis.privileged_context=[none,answer,success_traj,failure_traj] \
  +analysis.topk_k=10 \
  +analysis.rollout_n=8 \
  +analysis.max_questions=20 \
  +analysis.seed=42 \
  +analysis.output_dir="${PWD}/analysis_out" \
  actor_rollout_ref.model.path=${STUDENT_MODEL} \
  actor_rollout_ref.ref.model.path=${MATH_TEACHER} \
  data.train_files=${TRAIN_DATA} data.val_files=${TRAIN_DATA} \
  data.train_batch_size=8 data.max_prompt_length=2048 data.max_response_length=512 \
  data.return_raw_chat=True +data.batching_mode=sequential \
  algorithm.adv_estimator=placeholder \
  env.env_name=math env.rollout.n=8 env.max_steps=1 \
  trainer.total_epochs=1 trainer.val_before_train=False trainer.default_local_dir="${PWD}/analysis_out" \
  trainer.n_gpus_per_node=8 trainer.nnodes=1
```

- [ ] **Step 2: 跑通并检查输出**

Run: `TEACHER_TYPE=self bash examples/opd/analysis/run_math.sh`
Expected: 生成 `analysis_out/self__none,answer,success_traj,failure_traj.parquet`,含 ~20×8 行,逐 token 数组非空,自教师 `none` 条件教师 logprob≈学生 rollout logprob(sanity check)。

- [ ] **Step 3: schema 自检**

Run: `python -c "from verl.utils.analysis_io import selfcheck_parquet; import pprint; pprint.pprint(selfcheck_parquet('analysis_out/self__none,answer,success_traj,failure_traj.parquet'))"`
Expected: `n_rows`≈160,各 condition 的 `defined`/`undefined` 计数合理(answer 全 defined;success/failure 部分可能 undefined)。

- [ ] **Step 4: Commit**

```bash
git add examples/opd/analysis/run_math.sh
git commit -m "feat(analysis): add math small-scale run script"
```

---

### Task 10: alfworld 小规模启动脚本 + 跑通(多轮按轮打分)

**Files:**
- Create: `examples/opd/analysis/run_alfworld.sh`
- Test: 实跑。

说明:ALFWorld 多轮,`_split_rollout_by_trajectory` 按**轮**切分(每个 `<action>` 作为一个打分单元),特权前缀在该 episode 所有轮共享,episode correctness 附到所有轮。ALFWorld 无 answer 条件。

- [ ] **Step 1: 写脚本**

```bash
#!/usr/bin/env bash
set -x
STUDENT_MODEL=${STUDENT_MODEL:-"/path/to/Qwen2.5-7B-Instruct"}
ALFWORLD_TEACHER=${ALFWORLD_TEACHER:-"/path/to/alfworld-teacher-gigpo-qwen2.5-7b"}
ALFWORLD_DATA_ROOT=${ALFWORLD_DATA_ROOT:-"${PWD}/data/opd_alfworld"}
TEACHER_TYPE=${TEACHER_TYPE:-self}

python3 -m examples.data_preprocess.prepare --mode text \
  --local_dir "${ALFWORLD_DATA_ROOT}" --train_data_size 10 --val_data_size 10

python3 -m verl.trainer.main_ppo_multitask \
  +analysis.enabled=true \
  +analysis.teacher_type=${TEACHER_TYPE} \
  +analysis.privileged_context=[none,success_traj,failure_traj] \
  +analysis.topk_k=10 \
  +analysis.rollout_n=8 \
  +analysis.max_questions=10 \
  +analysis.seed=42 \
  +analysis.output_dir="${PWD}/analysis_out" \
  actor_rollout_ref.model.path=${STUDENT_MODEL} \
  actor_rollout_ref.ref.model.path=${ALFWORLD_TEACHER} \
  data.train_files=${ALFWORLD_DATA_ROOT}/text/train.parquet \
  data.val_files=${ALFWORLD_DATA_ROOT}/text/test.parquet \
  data.train_batch_size=8 data.max_prompt_length=2048 data.max_response_length=512 \
  data.return_raw_chat=True data.truncation=middle +data.batching_mode=sequential \
  algorithm.adv_estimator=placeholder \
  env.env_name=alfworld/AlfredTWEnv env.rollout.n=8 env.max_steps=30 env.seed=42 \
  actor_rollout_ref.rollout.tensor_model_parallel_size=1 \
  actor_rollout_ref.rollout.gpu_memory_utilization=0.7 \
  trainer.total_epochs=1 trainer.val_before_train=False trainer.default_local_dir="${PWD}/analysis_out" \
  trainer.n_gpus_per_node=8 trainer.nnodes=1
```

- [ ] **Step 2: 跑通并检查输出**

Run: `TEACHER_TYPE=self bash examples/opd/analysis/run_alfworld.sh`
Expected: 生成 `analysis_out/self__none,success_traj,failure_traj.parquet`,行数 = ∑(每题 N episode × 每 episode 轮数);逐 token 数组非空;`none` 自教师 sanity check 通过。

- [ ] **Step 3: schema 自检(同 Task 9 Step 3)**

- [ ] **Step 4: Commit**

```bash
git add examples/opd/analysis/run_alfworld.sh
git commit -m "feat(analysis): add alfworld small-scale run script (per-turn scoring)"
```

---

## Self-Review

**1. Spec coverage:**
- §4 特权构造(矩阵/两阶段/抽样/空池/强自教师)→ Task 2(prefix)+ Task 7(抽样/空池/强自路由)。✓
- §5 逐 token 信号(logprob/topK+解码/熵/交集)+ Parquet schema → Task 1(信号)+ Task 3(schema)+ Task 5/6(前向返回 4 张量)+ Task 7(打包落盘)。✓
- §6 执行流程(analysis_only 入口/阶段 A/B/worker 复用)→ Task 7/8 + Task 5/6。✓
- §7 离线分析不实现 → 仅 Task 3 的 `selfcheck_parquet`。✓(符合"重点是记录数据")
- §9 token 对齐/截断/空池/sanity check → Task 4(对齐)+ Task 7(sanity:自教师 none)、截断(prefix 超 max_prompt_length 时截参考轨迹文本,在 Task 7 `build_privileged_prefix` 调用前对 `ref_text` 截断——**补注:Task 7 应在抽 ref_text 后做长度截断**,见下修正)。

**2. 修正(Task 7):** ref_text 可能超长导致 prefix+prompt 超 max_prompt_length。在 Task 7 阶段 B 抽到 `ref` 后、`build_privileged_prefix` 前,对 `ref_text` 截断(保留尾部动作,截中间),并在 `cond_data` 加 `ref_traj_truncated: bool`。已记入 Task 7 逻辑说明,实现时落实。

**3. Type consistency:** `compute_analysis_signals` 在 actor(Task 5)与 ref(Task 6)返回相同 4 元组 `(log_probs, entropys, topk_indices, topk_logprobs)` 且 worker 层 DataProto batch 键名一致(`log_probs/entropys/topk_indices/topk_logprobs`)→ Task 7 调用统一。`build_teacher_dataproto_fields` 返回键 `input_ids/attention_mask/position_ids/responses` 与现有 worker 期望一致。✓

**4. 已知集成风险(实现时验证,非阻塞):** Task 7 的 `_run_rollout_for_analysis`/`_split_rollout_by_trajectory` 依赖 verl rollout 内部 DataProto 字段(`responses`/`rollout_log_probs`/`episode_rewards`/`input_ids`),需对照 `ray_trainer_multitask.fit()` 现有 rollout 调用与 `gather_rollout_data` 逐字段对齐;Task 9/10 小规模跑通即验证。
