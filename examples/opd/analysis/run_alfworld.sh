#!/usr/bin/env bash
# Analysis-only run: capture student/teacher per-token signals under
# privileged-context conditions for ALFWorld, dump a parquet. No training.
# ALFWorld is multi-turn: each student response (think+action) is one scoring
# unit; episode correctness (won) attaches to all turns. ALFWorld has no numeric
# answer, so privileged_context excludes 'answer' (only none/success_traj/
# failure_traj). See
# docs/superpowers/specs/2026-07-03-stu-tea-logprob-analysis-design.md
#
# Usage:
#   STUDENT_MODEL=/path/to/Qwen2.5-7B-Instruct \
#   ALFWORLD_TEACHER=/path/to/alfworld-teacher-gigpo-qwen2.5-7b \
#   TEACHER_TYPE=self bash examples/opd/analysis/run_alfworld.sh
# (TEACHER_TYPE: self = student weights, strong = ALFWORLD_TEACHER ref model)

set -x
TIME_STAMP=$(date +"%m%d_%H%M%S")
project_name='opd-analysis'
exp_name='alfworld-analysis'

export VLLM_ATTENTION_BACKEND=${VLLM_ATTENTION_BACKEND:-XFORMERS}

# ALFWorld real game data root. The env config (config_tw.yaml) references
# '$ALFWORLD_DATA/json_2.1.1/{train,valid_seen,valid_unseen}' and alfworld
# expands it via os.path.expandvars at load time (alfred_tw_env.py). Must
# point to a dir containing json_2.1.1/{train,...} and logic/{alfred.pddl,
# alfred.twl2}. If unset, alfworld falls back to its default cache dir.
export ALFWORLD_DATA=${ALFWORLD_DATA:-"${PWD}/data/alfworld_data"}

STUDENT_MODEL=${STUDENT_MODEL:-"/path/to/Qwen2.5-7B-Instruct"}
ALFWORLD_TEACHER=${ALFWORLD_TEACHER:-"/path/to/alfworld-teacher-gigpo-qwen2.5-7b"}
ALFWORLD_DATA_ROOT=${ALFWORLD_DATA_ROOT:-"${PWD}/data/opd_alfworld"}
TEACHER_TYPE=${TEACHER_TYPE:-self}                 # strong | self
N=${N:-8}                                           # trajectories per question
MAX_QUESTIONS=${MAX_QUESTIONS:-10}
TOPK_K=${TOPK_K:-10}
MAX_STEPS=${MAX_STEPS:-30}
OUT_DIR=${OUT_DIR:-"${PWD}/analysis_out/alfworld_${TEACHER_TYPE}_${TIME_STAMP}"}
num_cpus_per_env_worker=0.1

mkdir -p "${OUT_DIR}" "${ALFWORLD_DATA_ROOT}"

# ALFWorld placeholder parquets (the env loads real game files internally).
python3 -m examples.data_preprocess.prepare \
    --mode text \
    --local_dir "${ALFWORLD_DATA_ROOT}" \
    --train_data_size ${MAX_QUESTIONS} \
    --val_data_size ${MAX_QUESTIONS}

TRAIN_DATA="${ALFWORLD_DATA_ROOT}/text/train.parquet"
VAL_DATA="${ALFWORLD_DATA_ROOT}/text/test.parquet"

python3 -m verl.trainer.main_ppo_multitask \
    +analysis.enabled=true \
    +analysis.teacher_type=${TEACHER_TYPE} \
    +analysis.privileged_context='[none,success_traj,failure_traj]' \
    +analysis.topk_k=${TOPK_K} \
    +analysis.rollout_n=${N} \
    +analysis.max_questions=${MAX_QUESTIONS} \
    +analysis.seed=42 \
    +analysis.output_dir="${OUT_DIR}" \
    algorithm.adv_estimator=placeholder \
    actor_rollout_ref.model.path=${STUDENT_MODEL} \
    actor_rollout_ref.ref.model.path=${ALFWORLD_TEACHER} \
    data.train_files=${TRAIN_DATA} \
    data.val_files=${VAL_DATA} \
    data.train_batch_size=${MAX_QUESTIONS} \
    data.val_batch_size=${MAX_QUESTIONS} \
    data.max_prompt_length=2048 \
    data.max_response_length=512 \
    data.filter_overlong_prompts=True \
    data.truncation=middle \
    data.return_raw_chat=True \
    +data.batching_mode=sequential \
    actor_rollout_ref.model.use_remove_padding=True \
    actor_rollout_ref.model.enable_gradient_checkpointing=True \
    actor_rollout_ref.actor.fsdp_config.param_offload=True \
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=4 \
    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=4 \
    actor_rollout_ref.rollout.tensor_model_parallel_size=1 \
    actor_rollout_ref.rollout.name=vllm \
    actor_rollout_ref.rollout.gpu_memory_utilization=0.7 \
    actor_rollout_ref.rollout.enable_chunked_prefill=False \
    actor_rollout_ref.rollout.max_num_batched_tokens=$((2048 + 512)) \
    actor_rollout_ref.rollout.enforce_eager=False \
    actor_rollout_ref.rollout.free_cache_engine=False \
    actor_rollout_ref.rollout.do_sample=True \
    actor_rollout_ref.rollout.temperature=1.0 \
    actor_rollout_ref.rollout.top_p=0.9 \
    actor_rollout_ref.rollout.n=1 \
    actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=4 \
    actor_rollout_ref.ref.fsdp_config.param_offload=True \
    algorithm.use_kl_in_reward=${USE_KL:-$([ "${TEACHER_TYPE}" = "strong" ] && echo True || echo False)} \
    env.env_name=alfworld/AlfredTWEnv \
    env.seed=42 \
    env.max_steps=${MAX_STEPS} \
    env.rollout.n=${N} \
    env.resources_per_worker.num_cpus=${num_cpus_per_env_worker} \
    trainer.logger=['console'] \
    trainer.project_name="${project_name}" \
    trainer.experiment_name="${exp_name}" \
    trainer.n_gpus_per_node=8 \
    trainer.nnodes=1 \
    trainer.total_epochs=1 \
    trainer.val_before_train=False \
    trainer.val_only=False \
    trainer.default_local_dir="${OUT_DIR}" \
    trainer.resume_mode=auto \
    ray_init.num_cpus=96 \
    2>&1 | tee "${OUT_DIR}/${exp_name}_${TIME_STAMP}.log"
