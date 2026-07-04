# ray trainer for multitask training
# dataload, rollout, reference model(along with metrics log) are different

# Copyright 2024 Bytedance Ltd. and/or its affiliates
# Copyright 2023-2024 SGLang Team
# Copyright 2025 ModelBest Inc. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""
FSDP PPO Trainer with Ray-based single controller.
This trainer supports model-agonistic model initialization with huggingface
"""

import json
import os
import uuid
from collections import defaultdict
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import dataclass, field
from enum import Enum
from pprint import pprint
from typing import Dict, Optional, Type

import numpy as np
import ray
import torch
from codetiming import Timer
from omegaconf import OmegaConf, open_dict
from torch.utils.data import Dataset, Sampler
from torchdata.stateful_dataloader import StatefulDataLoader
from tqdm import tqdm

from verl import DataProto
from verl.protocol import pad_dataproto_to_divisor, unpad_dataproto
from verl.single_controller.base import Worker
from verl.single_controller.ray import RayClassWithInitArgs, RayResourcePool, RayWorkerGroup
from verl.single_controller.ray.base import create_colocated_worker_cls
from verl.trainer.ppo import core_algos
from verl.trainer.ppo.core_algos import agg_loss
from verl.trainer.ppo.metric_utils import (
    compute_data_metrics,
    compute_throughout_metrics,
    compute_timing_metrics,
    process_validation_metrics,
)
from verl.trainer.ppo.reward import compute_reward, compute_reward_async
from verl.utils.checkpoint.checkpoint_manager import find_latest_ckpt_path
from verl.utils.metric import (
    reduce_metrics,
)
from verl.utils.seqlen_balancing import get_seqlen_balanced_partitions, log_seqlen_unbalance
from verl.utils.torch_functional import masked_mean
from verl.utils.tracking import ValidationGenerationsLogger
from verl.workers.rollout.async_server import AsyncLLMServerManager
from gigpo import core_gigpo

from agent_system.multi_turn_rollout import TrajectoryCollector, adjust_batch

WorkerType = Type[Worker]


def _compute_entropy_top_mask(
    entropys: torch.Tensor,
    response_mask: torch.Tensor,
    top_ratio: float,
) -> torch.Tensor:
    """Keep only the top-`top_ratio` highest-entropy tokens per sample.

    Args:
        entropys: (batch_size, response_length) per-token entropy.
        response_mask: (batch_size, response_length) binary mask for valid tokens.
        top_ratio: fraction in (0, 1] of valid tokens to keep per sample.

    Returns:
        entropy_mask: (batch_size, response_length) binary mask, a subset of response_mask.
    """
    masked_entropy = entropys * response_mask + (-1e9) * (1 - response_mask)

    num_valid = response_mask.sum(dim=-1)  # (batch_size,)
    num_keep = torch.clamp((num_valid * top_ratio).long(), min=1)

    sorted_entropy, _ = masked_entropy.sort(dim=-1, descending=True)
    # threshold: the entropy value at the num_keep-th position per sample
    thresholds = sorted_entropy.gather(1, (num_keep - 1).unsqueeze(-1)).squeeze(-1)  # (batch_size,)

    entropy_mask = ((entropys >= thresholds.unsqueeze(-1)) & response_mask.bool()).float()
    return entropy_mask


class Role(Enum):
    """
    To create more roles dynamically, you can subclass Role and add new members
    """

    Actor = 0
    Rollout = 1
    ActorRollout = 2
    Critic = 3
    RefPolicy = 4
    RewardModel = 5
    ActorRolloutRef = 6


class AdvantageEstimator(str, Enum):
    """
    Using an enumeration class to avoid spelling errors in adv_estimator
    """

    GAE = "gae"
    GRPO = "grpo"
    REINFORCE_PLUS_PLUS = "reinforce_plus_plus"
    REINFORCE_PLUS_PLUS_BASELINE = "reinforce_plus_plus_baseline"
    REMAX = "remax"
    RLOO = "rloo"
    GRPO_PASSK = "grpo_passk"
    GiGPO = 'gigpo'
    OPD = "opd" # add on-policy distillation
    PLACE_HOLDER = "placeholder"  # for topk opd, where we do not compute advantage at all, 
    # but still want to use the same code structure(and reserve for future combination with other adv estimator)


@dataclass
class ResourcePoolManager:
    """
    Define a resource pool specification. Resource pool will be initialized first.
    """

    resource_pool_spec: dict[str, list[int]]
    mapping: dict[Role, str]
    resource_pool_dict: dict[str, RayResourcePool] = field(default_factory=dict)

    def create_resource_pool(self):
        for resource_pool_name, process_on_nodes in self.resource_pool_spec.items():
            # max_colocate_count means the number of WorkerGroups (i.e. processes) in each RayResourcePool
            # For FSDP backend, we recommend using max_colocate_count=1 that merge all WorkerGroups into one.
            # For Megatron backend, we recommend using max_colocate_count>1
            # that can utilize different WorkerGroup for differnt models
            resource_pool = RayResourcePool(process_on_nodes=process_on_nodes, use_gpu=True, max_colocate_count=1, name_prefix=resource_pool_name)
            self.resource_pool_dict[resource_pool_name] = resource_pool

        self._check_resource_available()

    def get_resource_pool(self, role: Role) -> RayResourcePool:
        """Get the resource pool of the worker_cls"""
        return self.resource_pool_dict[self.mapping[role]]

    def get_n_gpus(self) -> int:
        """Get the number of gpus in this cluster."""
        return sum([n_gpus for process_on_nodes in self.resource_pool_spec.values() for n_gpus in process_on_nodes])

    def _check_resource_available(self):
        """Check if the resource pool can be satisfied in this ray cluster."""
        node_available_resources = ray.state.available_resources_per_node()
        node_available_gpus = {node: node_info.get("GPU", 0) if "GPU" in node_info else node_info.get("NPU", 0) for node, node_info in node_available_resources.items()}

        # check total required gpus can be satisfied
        total_available_gpus = sum(node_available_gpus.values())
        total_required_gpus = sum([n_gpus for process_on_nodes in self.resource_pool_spec.values() for n_gpus in process_on_nodes])
        if total_available_gpus < total_required_gpus:
            raise ValueError(f"Total available GPUs {total_available_gpus} is less than total desired GPUs {total_required_gpus}")

        # check each resource pool can be satisfied, O(#resource_pools * #nodes)
        for resource_pool_name, process_on_nodes in self.resource_pool_spec.items():
            num_gpus, num_nodes = process_on_nodes[0], len(process_on_nodes)
            for node, available_gpus in node_available_gpus.items():
                if available_gpus >= num_gpus:
                    node_available_gpus[node] -= num_gpus
                    num_nodes -= 1
                    if num_nodes == 0:
                        break
            if num_nodes > 0:
                raise ValueError(f"Resource pool {resource_pool_name}: {num_gpus}*{num_nodes}" + "cannot be satisfied in this ray cluster")


def apply_kl_penalty(data: DataProto, kl_ctrl: core_algos.AdaptiveKLController, kl_penalty="kl", multi_turn=False):
    """Apply KL penalty to the token-level rewards.

    This function computes the KL divergence between the reference policy and current policy,
    then applies a penalty to the token-level rewards based on this divergence.

    Args:
        data (DataProto): The data containing batched model outputs and inputs.
        kl_ctrl (core_algos.AdaptiveKLController): Controller for adaptive KL penalty.
        kl_penalty (str, optional): Type of KL penalty to apply. Defaults to "kl".
        multi_turn (bool, optional): Whether the data is from a multi-turn conversation. Defaults to False.

    Returns:
        tuple: A tuple containing:
            - The updated data with token-level rewards adjusted by KL penalty
            - A dictionary of metrics related to the KL penalty
    """
    responses = data.batch["responses"]
    response_length = responses.size(1)
    token_level_scores = data.batch["token_level_scores"]
    batch_size = data.batch.batch_size[0]

    if multi_turn:
        loss_mask = data.batch["loss_mask"]
        response_mask = loss_mask[:, -response_length:]
    else:
        attention_mask = data.batch["attention_mask"]
        response_mask = attention_mask[:, -response_length:]

    # compute kl between ref_policy and current policy
    # When apply_kl_penalty, algorithm.use_kl_in_reward=True, so the reference model has been enabled.
    kld = core_algos.kl_penalty(data.batch["old_log_probs"], data.batch["ref_log_prob"], kl_penalty=kl_penalty)  # (batch_size, response_length)
    kld = kld * response_mask
    beta = kl_ctrl.value

    token_level_rewards = token_level_scores - beta * kld

    current_kl = masked_mean(kld, mask=response_mask, axis=-1)  # average over sequence
    current_kl = torch.mean(current_kl, dim=0).item()

    # according to https://github.com/huggingface/trl/blob/951ca1841f29114b969b57b26c7d3e80a39f75a0/trl/trainer/ppo_trainer.py#L837
    kl_ctrl.update(current_kl=current_kl, n_steps=batch_size)
    data.batch["token_level_rewards"] = token_level_rewards

    metrics = {"actor/reward_kl_penalty": current_kl, "actor/reward_kl_penalty_coeff": beta}

    return data, metrics

def apply_invalid_action_penalty(data: DataProto, invalid_action_penalty_coef=float):
    reward_tensor = data.batch['token_level_scores']
    if 'step_rewards' in data.batch.keys():
        step_rewards = data.batch['step_rewards']
    for i in range(len(data)):
        data_item = data[i]  # DataProtoItem

        prompt_ids = data_item.batch['prompts']

        prompt_length = prompt_ids.shape[-1]

        valid_response_length = data_item.batch['attention_mask'][prompt_length:].sum()

        action_valids = data_item.non_tensor_batch['is_action_valid'].astype(np.float32)
        action_invalids = torch.tensor(1 - action_valids, dtype=torch.float32, device=prompt_ids.device).squeeze(0)
        # invalid action penalty
        # assert reward_tensor[i, valid_response_length - 1] != 0.0, f'i={i}'
        reward_tensor[i, valid_response_length - 1] -= invalid_action_penalty_coef * action_invalids

        if 'step_rewards' in data.batch.keys():
            step_rewards[i] -= invalid_action_penalty_coef * action_invalids
    
    valid_action_ratio = np.mean(data.non_tensor_batch['is_action_valid'].astype(np.float32)).item()
    metrics = {'episode/valid_action_ratio': valid_action_ratio}
    return data, metrics

def compute_response_mask(data: DataProto):
    """Compute the attention mask for the response part of the sequence.

    This function extracts the portion of the attention mask that corresponds to the model's response,
    which is used for masking computations that should only apply to response tokens.

    Args:
        data (DataProto): The data containing batched model outputs and inputs.

    Returns:
        torch.Tensor: The attention mask for the response tokens.
    """
    responses = data.batch["responses"]
    response_length = responses.size(1)
    attention_mask = data.batch["attention_mask"]
    return attention_mask[:, -response_length:]


def compute_advantage(data: DataProto, adv_estimator, gamma=0.0, lam=1.0, num_repeat=1, multi_turn=False, norm_adv_by_std_in_grpo=True, step_advantage_w=1.0, gigpo_mode="mean_std_norm", gigpo_enable_similarity=False, gigpo_similarity_thresh=0.95, reward_weight=0.0, use_opd_topk=False, clip_log_ratio=False, **kwargs):
    """Compute advantage estimates for policy optimization.

    This function computes advantage estimates using various estimators like GAE, GRPO, REINFORCE++, etc.
    The advantage estimates are used to guide policy optimization in RL algorithms.

    Args:
        data (DataProto): The data containing batched model outputs and inputs.
        adv_estimator: The advantage estimator to use (e.g., GAE, GRPO, REINFORCE++).
        gamma (float, optional): Discount factor for future rewards. Defaults to 0.0. (note we changed it to 0.0 for tok-level opd)
        lam (float, optional): Lambda parameter for GAE. Defaults to 1.0.
        num_repeat (int, optional): Number of times to repeat the computation. Defaults to 1.
        multi_turn (bool, optional): Whether the data is from a multi-turn conversation. Defaults to False.
        norm_adv_by_std_in_grpo (bool, optional): Whether to normalize advantages by standard deviation in GRPO. Defaults to True.

    Returns:
        DataProto: The updated data with computed advantages and returns.
    """
    # Back-compatible with trainers that do not compute response mask in fit
    if "response_mask" not in data.batch:
        data.batch["response_mask"] = compute_response_mask(data)
    # prepare response group
    # TODO: add other ways to estimate advantages
    if adv_estimator == AdvantageEstimator.GAE:
        advantages, returns = core_algos.compute_gae_advantage_return(
            token_level_rewards=data.batch["token_level_rewards"],
            values=data.batch["values"],
            response_mask=data.batch["response_mask"],
            gamma=gamma,
            lam=lam,
        )
        data.batch["advantages"] = advantages
        data.batch["returns"] = returns
        if kwargs.get("use_pf_ppo", False):
            data = core_algos.compute_pf_ppo_reweight_data(
                data,
                kwargs.get("pf_ppo_reweight_method", "pow"),
                kwargs.get("pf_ppo_weight_pow", 2.0),
            )
    elif adv_estimator == AdvantageEstimator.GRPO:
        # TODO: test on more adv estimator type
        grpo_calculation_mask = data.batch["response_mask"]
        if multi_turn:
            # If multi-turn, replace the mask with the relevant part of loss_mask
            response_length = grpo_calculation_mask.size(1)  # Get length from the initial response mask
            grpo_calculation_mask = data.batch["loss_mask"][:, -response_length:]  # This mask is the one intended for GRPO
        # Call compute_grpo_outcome_advantage with parameters matching its definition
        advantages, returns = core_algos.compute_grpo_outcome_advantage(
            token_level_rewards=data.batch["token_level_rewards"],
            response_mask=grpo_calculation_mask,
            index=data.non_tensor_batch["uid"],
            traj_index=data.non_tensor_batch['traj_uid'],
            norm_adv_by_std_in_grpo=norm_adv_by_std_in_grpo,
        )
        data.batch["advantages"] = advantages
        data.batch["returns"] = returns
    elif adv_estimator == AdvantageEstimator.GRPO_PASSK:
        advantages, returns = core_algos.compute_grpo_passk_outcome_advantage(
            token_level_rewards=data.batch["token_level_rewards"],
            response_mask=data.batch["response_mask"],
            index=data.non_tensor_batch["uid"],
            traj_index=data.non_tensor_batch['traj_uid'],
            norm_adv_by_std_in_grpo=norm_adv_by_std_in_grpo,
        )
        data.batch["advantages"] = advantages
        data.batch["returns"] = returns
    elif adv_estimator == AdvantageEstimator.REINFORCE_PLUS_PLUS_BASELINE:
        advantages, returns = core_algos.compute_reinforce_plus_plus_baseline_outcome_advantage(
            token_level_rewards=data.batch["token_level_rewards"],
            response_mask=data.batch["response_mask"],
            index=data.non_tensor_batch["uid"],
            traj_index=data.non_tensor_batch['traj_uid'],
        )
        data.batch["advantages"] = advantages
        data.batch["returns"] = returns
    elif adv_estimator == AdvantageEstimator.REINFORCE_PLUS_PLUS:
        advantages, returns = core_algos.compute_reinforce_plus_plus_outcome_advantage(
            token_level_rewards=data.batch["token_level_rewards"],
            response_mask=data.batch["response_mask"],
            gamma=gamma,
        )
        data.batch["advantages"] = advantages
        data.batch["returns"] = returns
    elif adv_estimator == AdvantageEstimator.REMAX:
        advantages, returns = core_algos.compute_remax_outcome_advantage(
            token_level_rewards=data.batch["token_level_rewards"],
            reward_baselines=data.batch["reward_baselines"],
            response_mask=data.batch["response_mask"],
        )

        data.batch["advantages"] = advantages
        data.batch["returns"] = returns
    elif adv_estimator == AdvantageEstimator.RLOO:
        advantages, returns = core_algos.compute_rloo_outcome_advantage(
            token_level_rewards=data.batch["token_level_rewards"],
            response_mask=data.batch["response_mask"],
            index=data.non_tensor_batch["uid"],
            traj_index=data.non_tensor_batch['traj_uid'],
        )
        data.batch["advantages"] = advantages
        data.batch["returns"] = returns
    elif adv_estimator == AdvantageEstimator.GiGPO:
        advantages, returns = core_gigpo.compute_gigpo_outcome_advantage(
            token_level_rewards=data.batch['token_level_rewards'], # for episode group reward computing
            step_rewards=data.batch['step_rewards'], # for step group reward computing
            response_mask=data.batch['response_mask'],
            anchor_obs=data.non_tensor_batch['anchor_obs'],
            index=data.non_tensor_batch['uid'],
            traj_index=data.non_tensor_batch['traj_uid'],
            step_advantage_w=step_advantage_w,
            mode=gigpo_mode,
            enable_similarity=gigpo_enable_similarity,
            similarity_thresh=gigpo_similarity_thresh,
            )
        data.batch['advantages'] = advantages
        data.batch['returns'] = returns

    elif adv_estimator == AdvantageEstimator.OPD:
        # raise NotImplementedError(f"OPD not implemented yet")
        advantages, returns = core_algos.compute_opd_advantage(
            data=data,
            gamma=gamma, # discount factor for future rewards, used in seq-level opd(set to 0.0 for tok-level typical opd)
            reward_weight=reward_weight, # weight for outcome reward
            multi_turn=multi_turn, # whether multi-turn conversation
            use_topk_kl=use_opd_topk, # whether to use top-k KL divergence (requires teacher_topk_log_probs and student_topk_log_probs)
            clip_log_ratio=clip_log_ratio,
            )
        data.batch["advantages"] = advantages
        data.batch["returns"] = returns

    elif adv_estimator == AdvantageEstimator.PLACE_HOLDER:
        # for topk opd, we do not compute advantage at all, but still want to use the same code structure(and reserve for future combination with other adv estimator)
        data.batch["advantages"] = torch.zeros_like(data.batch["token_level_scores"])

        responses = data.batch["responses"]
        response_length = responses.size(1)

        if multi_turn:
            loss_mask = data.batch["loss_mask"]
            response_mask = loss_mask[:, -response_length:]
        else:
          attention_mask = data.batch["attention_mask"]
          response_mask = attention_mask[:, -response_length:]
    
        student_log_probs = data.batch["old_log_probs"]
        teacher_log_probs = data.batch["ref_log_prob"]
        kl_divergence = core_algos.kl_penalty(student_log_probs, teacher_log_probs, kl_penalty="k1")

        kl_divergence = kl_divergence * response_mask
        token_level_rewards = -kl_divergence
        returns = token_level_rewards * response_mask
        data.batch["token_level_rewards"] = token_level_rewards
        data.batch["returns"] = returns
    else:
        raise NotImplementedError
    return data


@contextmanager
def _timer(name: str, timing_raw: Dict[str, float]):
    """Context manager for timing code execution.

    This utility function measures the execution time of code within its context
    and accumulates the timing information in the provided dictionary.

    Args:
        name (str): The name/identifier for this timing measurement.
        timing_raw (Dict[str, float]): Dictionary to store timing information.

    Yields:
        None: This is a context manager that yields control back to the code block.
    """
    with Timer(name=name, logger=None) as timer:
        yield
    if name not in timing_raw:
        timing_raw[name] = 0
    timing_raw[name] += timer.last


class RayPPOTrainer:
    """
    Note that this trainer runs on the driver process on a single CPU/GPU node.
    """

    # TODO: support each role have individual ray_worker_group_cls,
    # i.e., support different backend of different role
    def __init__(
        self,
        config,
        tokenizer,
        role_worker_mapping: dict[Role, WorkerType],
        resource_pool_manager: ResourcePoolManager,
        ray_worker_group_cls: RayWorkerGroup = RayWorkerGroup,
        processor=None,
        reward_fn=None,
        val_reward_fn=None,
        train_dataset: Optional[Dataset] = None,
        val_dataset: Optional[Dataset] = None,
        collate_fn=None,
        train_sampler: Optional[Sampler] = None,
        device_name="cuda",
        traj_collector: TrajectoryCollector = None,
        envs=None,
        val_envs=None,
    ):
        """Initialize distributed PPO trainer with Ray backend."""

        self.tokenizer = tokenizer
        self.processor = processor
        self.config = config
        self.reward_fn = reward_fn
        self.val_reward_fn = val_reward_fn
        self.envs = envs
        self.val_envs = val_envs
        self.traj_collector = traj_collector

        self.hybrid_engine = config.actor_rollout_ref.hybrid_engine
        assert self.hybrid_engine, "Currently, only support hybrid engine"

        if self.hybrid_engine:
            assert Role.ActorRollout in role_worker_mapping, f"{role_worker_mapping.keys()=}"

        self.role_worker_mapping = role_worker_mapping
        self.resource_pool_manager = resource_pool_manager
        self.use_reference_policy = Role.RefPolicy in role_worker_mapping
        self.use_rm = Role.RewardModel in role_worker_mapping
        self.ray_worker_group_cls = ray_worker_group_cls
        self.device_name = device_name
        self.validation_generations_logger = ValidationGenerationsLogger()

        # if ref_in_actor is True, the reference policy will be actor without lora applied
        self.ref_in_actor = config.actor_rollout_ref.model.get('lora_rank', 0) > 0

        # define in-reward KL control
        # kl loss control currently not suppoorted
        if config.algorithm.use_kl_in_reward:
            self.kl_ctrl_in_reward = core_algos.get_kl_controller(config.algorithm.kl_ctrl)

        if self.config.algorithm.adv_estimator == AdvantageEstimator.GAE:
            self.use_critic = True
        elif self.config.algorithm.adv_estimator in [
            AdvantageEstimator.GRPO,
            AdvantageEstimator.GRPO_PASSK,
            AdvantageEstimator.REINFORCE_PLUS_PLUS,
            AdvantageEstimator.REMAX,
            AdvantageEstimator.RLOO,
            AdvantageEstimator.REINFORCE_PLUS_PLUS_BASELINE,
            AdvantageEstimator.GiGPO,
            AdvantageEstimator.OPD,
            AdvantageEstimator.PLACE_HOLDER,
        ]:
            self.use_critic = False
        else:
            raise NotImplementedError

        if OmegaConf.select(self.config, 'multitask'):
            with open_dict(self.config.actor_rollout_ref):
                self.config.actor_rollout_ref.multitask = self.config.multitask 

        self._validate_config()
        self._create_dataloader(train_dataset, val_dataset, collate_fn, train_sampler)

    def _validate_config(self):
        config = self.config
        # number of GPUs total
        n_gpus = config.trainer.n_gpus_per_node * config.trainer.nnodes

        # 1. Check total batch size for data correctness
        real_train_batch_size = config.data.train_batch_size * config.actor_rollout_ref.rollout.n
        assert real_train_batch_size % n_gpus == 0, f"real_train_batch_size ({real_train_batch_size}) must be divisible by total n_gpus ({n_gpus})."

        # A helper function to check "micro_batch_size" vs "micro_batch_size_per_gpu"
        # We throw an error if the user sets both. The new convention is "..._micro_batch_size_per_gpu".
        def check_mutually_exclusive(mbs, mbs_per_gpu, name: str):
            settings = {
                "actor_rollout_ref.actor": "micro_batch_size",
                "critic": "micro_batch_size",
                "reward_model": "micro_batch_size",
                "actor_rollout_ref.ref": "log_prob_micro_batch_size",
                "actor_rollout_ref.rollout": "log_prob_micro_batch_size",
            }

            if name in settings:
                param = settings[name]
                param_per_gpu = f"{param}_per_gpu"

                if mbs is None and mbs_per_gpu is None:
                    raise ValueError(f"[{name}] Please set at least one of '{name}.{param}' or '{name}.{param_per_gpu}'.")

                if mbs is not None and mbs_per_gpu is not None:
                    raise ValueError(f"[{name}] You have set both '{name}.{param}' AND '{name}.{param_per_gpu}'. Please remove '{name}.{param}' because only '*_{param_per_gpu}'" + "is supported (the former is deprecated).")

        if not config.actor_rollout_ref.actor.use_dynamic_bsz:
            # actor: ppo_micro_batch_size vs. ppo_micro_batch_size_per_gpu
            check_mutually_exclusive(
                config.actor_rollout_ref.actor.ppo_micro_batch_size,
                config.actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu,
                "actor_rollout_ref.actor",
            )

            if self.use_reference_policy:
                # reference: log_prob_micro_batch_size vs. log_prob_micro_batch_size_per_gpu
                check_mutually_exclusive(
                    config.actor_rollout_ref.ref.log_prob_micro_batch_size,
                    config.actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu,
                    "actor_rollout_ref.ref",
                )

            #  The rollout section also has log_prob_micro_batch_size vs. log_prob_micro_batch_size_per_gpu
            check_mutually_exclusive(
                config.actor_rollout_ref.rollout.log_prob_micro_batch_size,
                config.actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu,
                "actor_rollout_ref.rollout",
            )

        if self.use_critic and not config.critic.use_dynamic_bsz:
            # Check for critic micro-batch size conflicts
            check_mutually_exclusive(config.critic.ppo_micro_batch_size, config.critic.ppo_micro_batch_size_per_gpu, "critic")

        # Check for reward model micro-batch size conflicts
        if config.reward_model.enable and not config.reward_model.use_dynamic_bsz:
            check_mutually_exclusive(config.reward_model.micro_batch_size, config.reward_model.micro_batch_size_per_gpu, "reward_model")

        # Actor
        # check if train_batch_size is larger than ppo_mini_batch_size
        # if NOT dynamic_bsz, we must ensure:
        #    ppo_mini_batch_size is divisible by ppo_micro_batch_size
        #    ppo_micro_batch_size * sequence_parallel_size >= n_gpus
        if not config.actor_rollout_ref.actor.use_dynamic_bsz:
            # assert config.data.train_batch_size >= config.actor_rollout_ref.actor.ppo_mini_batch_size
            sp_size = config.actor_rollout_ref.actor.get("ulysses_sequence_parallel_size", 1)
            if config.actor_rollout_ref.actor.ppo_micro_batch_size is not None:
                assert config.actor_rollout_ref.actor.ppo_mini_batch_size % config.actor_rollout_ref.actor.ppo_micro_batch_size == 0
                assert config.actor_rollout_ref.actor.ppo_micro_batch_size * sp_size >= n_gpus

        assert config.actor_rollout_ref.actor.loss_agg_mode in [
            "token-mean",
            "seq-mean-token-sum",
            "seq-mean-token-mean",
            "seq-mean-token-sum-norm",
        ], f"Invalid loss_agg_mode: {config.actor_rollout_ref.actor.loss_agg_mode}"

        if config.algorithm.use_kl_in_reward and config.actor_rollout_ref.actor.use_kl_loss:
            print("NOTICE: You have both enabled in-reward kl and kl loss.")

        # critic
        if self.use_critic and not config.critic.use_dynamic_bsz:
            # assert config.data.train_batch_size >= config.critic.ppo_mini_batch_size
            sp_size = config.critic.get("ulysses_sequence_parallel_size", 1)
            if config.critic.ppo_micro_batch_size is not None:
                assert config.critic.ppo_mini_batch_size % config.critic.ppo_micro_batch_size == 0
                assert config.critic.ppo_micro_batch_size * sp_size >= n_gpus

        # Check if use_remove_padding is enabled when using sequence parallelism for fsdp
        if config.actor_rollout_ref.actor.strategy == "fsdp" and (config.actor_rollout_ref.actor.get("ulysses_sequence_parallel_size", 1) > 1 or config.actor_rollout_ref.ref.get("ulysses_sequence_parallel_size", 1) > 1):
            assert config.actor_rollout_ref.model.use_remove_padding, "When using sequence parallelism for actor/ref policy, you must enable `use_remove_padding`."

        if self.use_critic and config.critic.strategy == "fsdp":
            if config.critic.get("ulysses_sequence_parallel_size", 1) > 1:
                assert config.critic.model.use_remove_padding, "When using sequence parallelism for critic, you must enable `use_remove_padding`."

        if config.data.get("val_batch_size", None) is not None:
            print("WARNING: val_batch_size is deprecated." + " Validation datasets are sent to inference engines as a whole batch," + " which will schedule the memory themselves.")

        # check eval config
        if config.actor_rollout_ref.rollout.val_kwargs.do_sample:
            assert config.actor_rollout_ref.rollout.temperature > 0, "validation gen temperature should be greater than 0 when enabling do_sample"

        # check multi_turn with tool config
        if config.actor_rollout_ref.rollout.multi_turn.enable:
            assert config.actor_rollout_ref.rollout.multi_turn.tool_config_path is not None, "tool_config_path must be set when enabling multi_turn with tool, due to no role-playing support"
            assert config.algorithm.adv_estimator in [AdvantageEstimator.GRPO], "only GRPO is tested for multi-turn with tool"

        print("[validate_config] All configuration checks passed successfully!")

    def _create_dataloader(self, train_dataset, val_dataset, collate_fn, train_sampler):
        """
        Creates the train and validation dataloaders.
        """
        # TODO: we have to make sure the batch size is divisible by the dp size
        from verl.trainer.main_ppo import create_rl_dataset, create_rl_sampler

        if train_dataset is None:
            train_dataset = create_rl_dataset(self.config.data.train_files, self.config.data, self.tokenizer, self.processor)
        if val_dataset is None:
            val_dataset = create_rl_dataset(self.config.data.val_files, self.config.data, self.tokenizer, self.processor)
        self.train_dataset, self.val_dataset = train_dataset, val_dataset

        if train_sampler is None:
            train_sampler = create_rl_sampler(self.config.data, self.train_dataset)
        if collate_fn is None:
            from verl.utils.dataset.rl_dataset import collate_fn as default_collate_fn

            collate_fn = default_collate_fn

        self.train_dataloader = StatefulDataLoader(
            dataset=self.train_dataset,
            batch_size=self.config.data.get("gen_batch_size", self.config.data.train_batch_size),
            num_workers=self.config.data.get("dataloader_num_workers", 8),
            drop_last=True,
            collate_fn=collate_fn,
            sampler=train_sampler,
        )

        val_batch_size = self.config.data.val_batch_size  # Prefer config value if set
        if val_batch_size is None:
            val_batch_size = len(self.val_dataset)

        # check if we need a multi-task sampler
        batching_mode = self.config.data.get("batching_mode", None)
        if batching_mode == "sequential":
            from verl.utils.dataset.multitask_rl_dataset import (
                MultiTaskRLHFDataset,
                SequentialTaskSampler,
            )

            if isinstance(self.val_dataset, MultiTaskRLHFDataset):
                val_sampler = SequentialTaskSampler(
                    dataset=self.val_dataset,
                    batch_size=val_batch_size,
                    shuffle=False,
                    drop_last=False,
                    seed=self.config.data.get("seed", 42),
                )
            else:
                val_sampler = None
        else:
            val_sampler = None

        self.val_dataloader = StatefulDataLoader(
            dataset=self.val_dataset,
            batch_size=val_batch_size,
            num_workers=self.config.data.get("dataloader_num_workers", 8),
            shuffle=False,
            drop_last=False,
            collate_fn=collate_fn,
            sampler=val_sampler,
        )

        assert len(self.train_dataloader) >= 1, "Train dataloader is empty!"
        assert len(self.val_dataloader) >= 1, "Validation dataloader is empty!"

        print(f"Size of train dataloader: {len(self.train_dataloader)}, Size of val dataloader: {len(self.val_dataloader)}")

        total_training_steps = len(self.train_dataloader) * self.config.trainer.total_epochs

        if self.config.trainer.total_training_steps is not None:
            total_training_steps = self.config.trainer.total_training_steps

        self.total_training_steps = total_training_steps
        print(f"Total training steps: {self.total_training_steps}")

        try:
            OmegaConf.set_struct(self.config, True)
            with open_dict(self.config):
                if OmegaConf.select(self.config, "actor_rollout_ref.actor.optim"):
                    self.config.actor_rollout_ref.actor.optim.total_training_steps = total_training_steps
                if OmegaConf.select(self.config, "critic.optim"):
                    self.config.critic.optim.total_training_steps = total_training_steps
        except Exception as e:
            print(f"Warning: Could not set total_training_steps in config. Structure missing? Error: {e}")

    def _dump_generations(self, inputs, outputs, scores, reward_extra_infos_dict, dump_path, gts=None):
        """Dump rollout/validation samples as JSONL."""
        os.makedirs(dump_path, exist_ok=True)
        filename = os.path.join(dump_path, f"{self.global_steps}.jsonl")

        n = len(inputs)
        base_data = {
            "input": inputs,
            "output": outputs,
            "score": scores,
            "step": [self.global_steps] * n,
        }
        if gts is not None:
            base_data["gts"] = gts

        for k, v in reward_extra_infos_dict.items():
            if len(v) == n:
                base_data[k] = v

        with open(filename, "w") as f:
            for i in range(n):
                entry = {k: v[i] for k, v in base_data.items()}
                f.write(json.dumps(entry, ensure_ascii=False) + "\n")

        print(f"Dumped generations to {filename}")

    def _log_rollout_data(
        self, batch: DataProto, reward_extra_infos_dict: dict, timing_raw: dict, rollout_data_dir: str
    ):
        """Log rollout data to disk."""
        with _timer("dump_rollout_generations", timing_raw):
            inputs = self.tokenizer.batch_decode(batch.batch["prompts"], skip_special_tokens=True)
            outputs = self.tokenizer.batch_decode(batch.batch["responses"], skip_special_tokens=True)
            scores = batch.batch["token_level_scores"].sum(-1).cpu().tolist()
            sample_gts = [item.non_tensor_batch.get("reward_model", {}).get("ground_truth", None) for item in batch]

            reward_extra_infos_to_dump = {}
            for key, value in reward_extra_infos_dict.items():
                if isinstance(value, torch.Tensor):
                    if value.dim() == 1:
                        reward_extra_infos_to_dump[key] = value.detach().cpu().tolist()
                    continue
                reward_extra_infos_to_dump[key] = value

            if "request_id" in batch.non_tensor_batch:
                reward_extra_infos_to_dump.setdefault(
                    "request_id",
                    batch.non_tensor_batch["request_id"].tolist(),
                )

            self._dump_generations(
                inputs=inputs,
                outputs=outputs,
                gts=sample_gts,
                scores=scores,
                reward_extra_infos_dict=reward_extra_infos_to_dump,
                dump_path=rollout_data_dir,
            )

    def _attach_rollout_dump_infos(self, batch: DataProto, reward_extra_infos_dict: dict):
        """Attach scalar per-rollout diagnostics to the existing rollout JSONL dump."""
        if reward_extra_infos_dict is None:
            return

        response_mask = batch.batch.get("response_mask", None)

        def _to_list(value):
            if isinstance(value, torch.Tensor):
                return value.detach().cpu().tolist()
            if isinstance(value, np.ndarray):
                return value.tolist()
            return list(value)

        def _set_if_absent(key: str, value):
            if value is not None and key not in reward_extra_infos_dict:
                reward_extra_infos_dict[key] = value

        def _masked_reduce(value, reduce: str):
            if value is None:
                return None
            if not isinstance(value, torch.Tensor):
                value = torch.as_tensor(value)
            if value.dim() == 1:
                return value.detach().cpu().tolist()
            if response_mask is None:
                return None

            value = value.float()
            mask = response_mask.to(device=value.device, dtype=value.dtype)
            if value.dim() == mask.dim():
                expanded_mask = mask
            elif value.dim() == mask.dim() + 1:
                expanded_mask = mask.unsqueeze(-1).expand_as(value)
            else:
                return None

            dims = tuple(range(1, value.dim()))
            total = (value * expanded_mask).sum(dim=dims)
            if reduce == "sum":
                return total.detach().cpu().tolist()

            denom = expanded_mask.sum(dim=dims).clamp_min(1.0)
            return (total / denom).detach().cpu().tolist()

        if "uid" in batch.non_tensor_batch:
            _set_if_absent("uid", _to_list(batch.non_tensor_batch["uid"]))
        if "data_source" in batch.non_tensor_batch:
            _set_if_absent("data_source", _to_list(batch.non_tensor_batch["data_source"]))
        if "extra_info" in batch.non_tensor_batch:
            extra_infos = _to_list(batch.non_tensor_batch["extra_info"])
            _set_if_absent(
                "extra_info.index",
                [item.get("index") if isinstance(item, dict) else None for item in extra_infos],
            )

        if response_mask is not None:
            _set_if_absent("response_length", response_mask.sum(dim=-1).detach().cpu().tolist())

        _set_if_absent("actor/entropy_mean", _masked_reduce(batch.batch.get("entropys", None), "mean"))

        _set_if_absent("critic/score", _masked_reduce(batch.batch.get("token_level_scores", None), "sum"))
        _set_if_absent("critic/rewards", _masked_reduce(batch.batch.get("token_level_rewards", None), "sum"))
        _set_if_absent("critic/returns", _masked_reduce(batch.batch.get("returns", None), "mean"))

    def _maybe_log_val_generations(self, inputs, outputs, scores):
        """Log a table of validation samples to the configured logger (wandb or swanlab)"""

        generations_to_log = self.config.trainer.log_val_generations

        if generations_to_log == 0:
            return

        import numpy as np

        # Create tuples of (input, output, score) and sort by input text
        samples = list(zip(inputs, outputs, scores))
        samples.sort(key=lambda x: x[0])  # Sort by input text

        # Use fixed random seed for deterministic shuffling
        rng = np.random.RandomState(42)
        rng.shuffle(samples)

        # Take first N samples after shuffling
        samples = samples[:generations_to_log]

        # Log to each configured logger
        self.validation_generations_logger.log(self.config.trainer.logger, samples, self.global_steps)

    def _validate(self):
        reward_tensor_lst = []
        data_source_lst = []
        tool_calling_list = []
        traj_uid_list = []
        success_rate_dict = {}

        # Lists to collect samples for the table
        sample_inputs = []
        sample_outputs = []
        sample_scores = []
        sample_reward_extra_infos: dict[str, list] = {}
        sample_data_sources = []

        for test_data in self.val_dataloader:
            test_batch = DataProto.from_single_dict(test_data)

            # repeat test batch
            test_batch = test_batch.repeat(repeat_times=self.config.actor_rollout_ref.rollout.val_kwargs.n, interleave=True)

            # we only do validation on rule-based rm
            if self.config.reward_model.enable and test_batch[0].non_tensor_batch["reward_model"]["style"] == "model":
                return {}

            # Store original inputs
            input_ids = test_batch.batch["input_ids"]
            # TODO: Can we keep special tokens except for padding tokens?
            input_texts = [self.tokenizer.decode(ids, skip_special_tokens=True) for ids in input_ids]
            sample_inputs.extend(input_texts)

            batch_keys_to_pop = ["input_ids", "attention_mask", "position_ids"]
            non_tensor_batch_keys_to_pop = ["raw_prompt_ids", "data_source"]
            if "multi_modal_data" in test_batch.non_tensor_batch:
                non_tensor_batch_keys_to_pop.append("multi_modal_data")
            if "raw_prompt" in test_batch.non_tensor_batch:
                non_tensor_batch_keys_to_pop.append("raw_prompt")
            if "tools_kwargs" in test_batch.non_tensor_batch:
                non_tensor_batch_keys_to_pop.append("tools_kwargs")
            if "env_kwargs" in test_batch.non_tensor_batch:
                non_tensor_batch_keys_to_pop.append("env_kwargs")
            if "task_type" in test_batch.non_tensor_batch:
                non_tensor_batch_keys_to_pop.append("task_type")
            test_gen_batch = test_batch.pop(
                batch_keys=batch_keys_to_pop,
                non_tensor_batch_keys=non_tensor_batch_keys_to_pop,
            )

            test_gen_batch.meta_info = {
                "eos_token_id": self.tokenizer.eos_token_id,
                "pad_token_id": self.tokenizer.pad_token_id,
                "recompute_log_prob": False,
                "do_sample": self.config.actor_rollout_ref.rollout.val_kwargs.do_sample,
                "validate": True,
            }
            print(f"test_gen_batch meta info: {test_gen_batch.meta_info}")

            # # pad to be divisible by dp_size
            # test_gen_batch_padded, pad_size = pad_dataproto_to_divisor(test_gen_batch, self.actor_rollout_wg.world_size)
            # test_output_gen_batch_padded = self.actor_rollout_wg.generate_sequences(test_gen_batch_padded)

            # # unpad
            # test_output_gen_batch = unpad_dataproto(test_output_gen_batch_padded, pad_size=pad_size)

            ################ agent-environment loop ###############
            test_output_gen_batch = self.traj_collector.multi_turn_loop(
                                                    gen_batch=test_gen_batch,
                                                    actor_rollout_wg=self.actor_rollout_wg,
                                                    envs=self.val_envs,
                                                    is_train=False,
                                                    )
            print('validation generation end')
            del test_batch
            test_batch = test_output_gen_batch
            # Store generated outputs
            output_ids = test_output_gen_batch.batch["responses"]
            output_texts = [self.tokenizer.decode(ids, skip_special_tokens=True) for ids in output_ids]
            sample_outputs.extend(output_texts)

            # test_batch = test_batch.union(test_output_gen_batch)

            # evaluate using reward_function
            result = self.val_reward_fn(test_batch, return_dict=True)
            reward_tensor = result["reward_tensor"]
            scores = reward_tensor.sum(-1).cpu().tolist()
            sample_scores.extend(scores)

            batch_extra = result.get("reward_extra_info", {})
            for k, v in batch_extra.items():
                sample_reward_extra_infos.setdefault(k, []).extend(v if isinstance(v, list) else list(v))
            batch_ds = test_batch.non_tensor_batch.get('data_source', ['unknown'] * reward_tensor.shape[0])
            sample_data_sources.extend(batch_ds if isinstance(batch_ds, list) else list(batch_ds))

            reward_tensor_lst.append(reward_tensor)
            data_source_lst.append(batch_ds)
            tool_calling_list.append(test_output_gen_batch.non_tensor_batch['tool_callings'])
            traj_uid_list.append(test_output_gen_batch.non_tensor_batch['traj_uid'])
            # success rate
            for k in test_batch.non_tensor_batch.keys():
                if 'success_rate' in k:
                    if k not in success_rate_dict:
                        success_rate_dict[k] = []
                    success_rate_dict[k].append(test_batch.non_tensor_batch[k][0])
                    # all success_rate should be the same
                    for i in range(1, len(test_batch.non_tensor_batch[k])):
                        assert test_batch.non_tensor_batch[k][0] == test_batch.non_tensor_batch[k][i], f'not all success_rate are the same, 0: {test_batch.non_tensor_batch[k][0]}, {i}: {test_batch.non_tensor_batch[k][i]}'

        self._maybe_log_val_generations(inputs=sample_inputs, outputs=sample_outputs, scores=sample_scores)

        val_dump_dir = self.config.trainer.get("val_generation_dir", None)
        extra_with_ds = {**sample_reward_extra_infos, "data_source": sample_data_sources}
        if val_dump_dir:
            self._dump_generations(
                inputs=sample_inputs,
                outputs=sample_outputs,
                scores=sample_scores,
                reward_extra_infos_dict=extra_with_ds,
                dump_path=val_dump_dir,
            )

        # reward_tensor = torch.cat(reward_tensor_lst, dim=0).sum(-1).cpu()  # (batch_size,) # will lead to a bug if repo_len is not equal in the batch
        reward_tensor = torch.cat([r.sum(-1) for r in reward_tensor_lst], dim=0).cpu()  # (batch_size,)
        data_sources = np.concatenate(data_source_lst, axis=0)
        tool_callings = np.concatenate(tool_calling_list, axis=0)
        traj_uids = np.concatenate(traj_uid_list, axis=0)
        success_rate = {k: np.mean(v) for k, v in success_rate_dict.items()}

        # evaluate test_score based on data source
        data_source_reward = {}
        for i in range(reward_tensor.shape[0]):
            data_source = data_sources[i]
            if data_source not in data_source_reward:
                data_source_reward[data_source] = []
            data_source_reward[data_source].append(reward_tensor[i].item())

        # evaluate tool call based on data source
        # the values in tool_callings represent the tool call count for each trajectory; however, since the batch is expanded by step, we only need to take one value for each unique trajectories.
        data_source_tool_calling = {}
        unique_traj_uid, unique_idx = np.unique(traj_uids, return_index=True)
        unique_data_sources = data_sources[unique_idx]
        unique_tool_callings = tool_callings[unique_idx]

        for i in range(unique_tool_callings.shape[0]):
            data_source = unique_data_sources[i]
            if data_source not in data_source_tool_calling:
                data_source_tool_calling[data_source] = []
            data_source_tool_calling[data_source].append(unique_tool_callings[i].item())

        metric_dict = {}
        for data_source, rewards in data_source_reward.items():
            metric_dict[f'val/{data_source}/test_score'] = np.mean(rewards)

        for data_source, tool_calls in data_source_tool_calling.items():
            metric_dict[f'val/{data_source}/tool_call_count/mean'] = np.mean(tool_calls)
            # metric_dict[f'val/{data_source}/tool_call_count/max'] = np.max(tool_calls)
            # metric_dict[f'val/{data_source}/tool_call_count/min'] = np.min(tool_calls)

        for k, v in success_rate.items():
            metric_dict[f'val/{k}'] = v

        return metric_dict

    def init_workers(self):
        """Initialize distributed training workers using Ray backend.

        Creates:
        1. Ray resource pools from configuration
        2. Worker groups for each role (actor, critic, etc.)
        """
        self.resource_pool_manager.create_resource_pool()

        self.resource_pool_to_cls = {pool: {} for pool in self.resource_pool_manager.resource_pool_dict.values()}

        # create actor and rollout
        if self.hybrid_engine:
            resource_pool = self.resource_pool_manager.get_resource_pool(Role.ActorRollout)
            actor_rollout_cls = RayClassWithInitArgs(
                cls=self.role_worker_mapping[Role.ActorRollout],
                config=self.config.actor_rollout_ref,
                role="actor_rollout",
            )
            self.resource_pool_to_cls[resource_pool]["actor_rollout"] = actor_rollout_cls
        else:
            raise NotImplementedError

        # create critic
        if self.use_critic:
            resource_pool = self.resource_pool_manager.get_resource_pool(Role.Critic)
            critic_cls = RayClassWithInitArgs(cls=self.role_worker_mapping[Role.Critic], config=self.config.critic)
            self.resource_pool_to_cls[resource_pool]["critic"] = critic_cls

        # create reference policy if needed
        if self.use_reference_policy:
            resource_pool = self.resource_pool_manager.get_resource_pool(Role.RefPolicy)
            ref_policy_cls = RayClassWithInitArgs(self.role_worker_mapping[Role.RefPolicy], config=self.config.actor_rollout_ref, role="ref")
            self.resource_pool_to_cls[resource_pool]["ref"] = ref_policy_cls

        # create a reward model if reward_fn is None
        if self.use_rm:
            # we create a RM here
            resource_pool = self.resource_pool_manager.get_resource_pool(Role.RewardModel)
            rm_cls = RayClassWithInitArgs(self.role_worker_mapping[Role.RewardModel], config=self.config.reward_model)
            self.resource_pool_to_cls[resource_pool]["rm"] = rm_cls

        # initialize WorkerGroup
        # NOTE: if you want to use a different resource pool for each role, which can support different parallel size,
        # you should not use `create_colocated_worker_cls`.
        # Instead, directly pass different resource pool to different worker groups.
        # See https://github.com/volcengine/verl/blob/master/examples/ray/tutorial.ipynb for more information.
        all_wg = {}
        wg_kwargs = {}  # Setting up kwargs for RayWorkerGroup
        if OmegaConf.select(self.config.trainer, "ray_wait_register_center_timeout") is not None:
            wg_kwargs["ray_wait_register_center_timeout"] = self.config.trainer.ray_wait_register_center_timeout

        for resource_pool, class_dict in self.resource_pool_to_cls.items():
            worker_dict_cls = create_colocated_worker_cls(class_dict=class_dict)
            wg_dict = self.ray_worker_group_cls(resource_pool=resource_pool, ray_cls_with_init=worker_dict_cls, device_name=self.device_name, **wg_kwargs)
            spawn_wg = wg_dict.spawn(prefix_set=class_dict.keys())
            all_wg.update(spawn_wg)

        if self.use_critic:
            self.critic_wg = all_wg["critic"]
            self.critic_wg.init_model()

        if self.use_reference_policy and not self.ref_in_actor:
            self.ref_policy_wg = all_wg["ref"]
            self.ref_policy_wg.init_model()

        if self.use_rm:
            self.rm_wg = all_wg["rm"]
            self.rm_wg.init_model()

        # we should create rollout at the end so that vllm can have a better estimation of kv cache memory
        self.actor_rollout_wg = all_wg["actor_rollout"]
        self.actor_rollout_wg.init_model()

        # create async rollout manager and request scheduler
        self.async_rollout_mode = False
        if self.config.actor_rollout_ref.rollout.mode == "async":
            self.async_rollout_mode = True
            self.async_rollout_manager = AsyncLLMServerManager(
                config=self.config.actor_rollout_ref,
                worker_group=self.actor_rollout_wg,
            )

    def _save_checkpoint(self):
        # path: given_path + `/global_step_{global_steps}` + `/actor`
        local_global_step_folder = os.path.join(self.config.trainer.default_local_dir, f"global_step_{self.global_steps}")

        print(f"local_global_step_folder: {local_global_step_folder}")
        actor_local_path = os.path.join(local_global_step_folder, "actor")

        actor_remote_path = None if self.config.trainer.default_hdfs_dir is None else os.path.join(self.config.trainer.default_hdfs_dir, f"global_step_{self.global_steps}", "actor")

        remove_previous_ckpt_in_save = self.config.trainer.get("remove_previous_ckpt_in_save", False)
        if remove_previous_ckpt_in_save:
            print("Warning: remove_previous_ckpt_in_save is deprecated," + " set max_actor_ckpt_to_keep=1 and max_critic_ckpt_to_keep=1 instead")
        max_actor_ckpt_to_keep = self.config.trainer.get("max_actor_ckpt_to_keep", None) if not remove_previous_ckpt_in_save else 1
        max_critic_ckpt_to_keep = self.config.trainer.get("max_critic_ckpt_to_keep", None) if not remove_previous_ckpt_in_save else 1

        self.actor_rollout_wg.save_checkpoint(actor_local_path, actor_remote_path, self.global_steps, max_ckpt_to_keep=max_actor_ckpt_to_keep)

        if self.use_critic:
            critic_local_path = os.path.join(local_global_step_folder, "critic")
            critic_remote_path = None if self.config.trainer.default_hdfs_dir is None else os.path.join(self.config.trainer.default_hdfs_dir, f"global_step_{self.global_steps}", "critic")
            self.critic_wg.save_checkpoint(critic_local_path, critic_remote_path, self.global_steps, max_ckpt_to_keep=max_critic_ckpt_to_keep)

        # save dataloader
        dataloader_local_path = os.path.join(local_global_step_folder, "data.pt")
        dataloader_state_dict = self.train_dataloader.state_dict()
        torch.save(dataloader_state_dict, dataloader_local_path)

        # latest checkpointed iteration tracker (for atomic usage)
        local_latest_checkpointed_iteration = os.path.join(self.config.trainer.default_local_dir, "latest_checkpointed_iteration.txt")
        with open(local_latest_checkpointed_iteration, "w") as f:
            f.write(str(self.global_steps))

    def _load_checkpoint(self):
        if self.config.trainer.resume_mode == "disable":
            return 0

        # load from hdfs
        if self.config.trainer.default_hdfs_dir is not None:
            raise NotImplementedError("load from hdfs is not implemented yet")
        else:
            checkpoint_folder = self.config.trainer.default_local_dir  # TODO: check path
            if not os.path.isabs(checkpoint_folder):
                working_dir = os.getcwd()
                checkpoint_folder = os.path.join(working_dir, checkpoint_folder)
            global_step_folder = find_latest_ckpt_path(checkpoint_folder)  # None if no latest

        # find global_step_folder
        if self.config.trainer.resume_mode == "auto":
            if global_step_folder is None:
                print("Training from scratch")
                return 0
        else:
            if self.config.trainer.resume_mode == "resume_path":
                assert isinstance(self.config.trainer.resume_from_path, str), "resume ckpt must be str type"
                assert "global_step_" in self.config.trainer.resume_from_path, "resume ckpt must specify the global_steps"
                global_step_folder = self.config.trainer.resume_from_path
                if not os.path.isabs(global_step_folder):
                    working_dir = os.getcwd()
                    global_step_folder = os.path.join(working_dir, global_step_folder)
        print(f"Load from checkpoint folder: {global_step_folder}")
        # set global step
        self.global_steps = int(global_step_folder.split("global_step_")[-1])

        print(f"Setting global step to {self.global_steps}")
        print(f"Resuming from {global_step_folder}")

        actor_path = os.path.join(global_step_folder, "actor")
        critic_path = os.path.join(global_step_folder, "critic")
        # load actor
        self.actor_rollout_wg.load_checkpoint(actor_path, del_local_after_load=self.config.trainer.del_local_ckpt_after_load)
        # load critic
        if self.use_critic:
            self.critic_wg.load_checkpoint(critic_path, del_local_after_load=self.config.trainer.del_local_ckpt_after_load)

        # load dataloader,
        # TODO: from remote not implemented yet
        dataloader_local_path = os.path.join(global_step_folder, "data.pt")
        if os.path.exists(dataloader_local_path):
            dataloader_state_dict = torch.load(dataloader_local_path, weights_only=False)
            self.train_dataloader.load_state_dict(dataloader_state_dict)
        else:
            print(f"Warning: No dataloader state found at {dataloader_local_path}, will start from scratch")

    def _balance_batch(self, batch: DataProto, metrics, logging_prefix="global_seqlen"):
        """Reorder the data on single controller such that each dp rank gets similar total tokens"""
        attention_mask = batch.batch["attention_mask"]
        batch_size = attention_mask.shape[0]
        global_seqlen_lst = batch.batch["attention_mask"].view(batch_size, -1).sum(-1).tolist()  # (train_batch_size,)
        world_size = self.actor_rollout_wg.world_size
        global_partition_lst = get_seqlen_balanced_partitions(global_seqlen_lst, k_partitions=world_size, equal_size=True)
        # reorder based on index. The data will be automatically equally partitioned by dispatch function
        global_idx = torch.tensor([j for partition in global_partition_lst for j in partition])
        batch.reorder(global_idx)
        global_balance_stats = log_seqlen_unbalance(seqlen_list=global_seqlen_lst, partitions=global_partition_lst, prefix=logging_prefix)
        metrics.update(global_balance_stats)

    def run_analysis(self):
        """Analysis-only mode (no training). Captures per-token student & teacher
        signals under privileged-context conditions and dumps a parquet.

        Stage A: one rollout pass (env.rollout.n = N trajectories/question) via the
                 existing traj_collector.multi_turn_loop. Each returned row is one
                 *turn* (math: 1 turn; alfworld: many turns, same traj_uid).
        Stage B: for each (trajectory-turn, enabled condition), build the teacher
                 forced-decode input (privileged prefix + student prompt + student
                 response, response tokens unchanged for per-token alignment) and run
                 the teacher compute_analysis_signals (self-teacher via actor_rollout_wg,
                 strong-teacher via ref_policy_wg). Pack per-token logprob/topK+decoded
                 text/entropy/topK-intersection + correctness into a parquet row.

        NOTE (verl-coupled, statically verified only): field names follow the
        post-rollout DataProto layout (input_ids = prompt+response, responses =
        response tokens at tail, attention_mask[:, -response_length:] = response
        mask, rollout_log_probs present, episode_rewards / success per traj_uid).
        Real validation requires the GPU/ray env.
        """
        from collections import defaultdict
        import numpy as np
        import torch

        from verl.utils.analysis_orchestration import (
            assemble_row,
            build_teacher_input_for_condition,
            pack_condition,
            pack_student_tokens,
            sample_ref_trajectory,
            truncate_ref_text,
        )
        from verl.utils.analysis_io import write_analysis_parquet
        from verl.utils.privileged_prefix import applicable_conditions
        from verl.utils.teacher_input import build_teacher_dataproto_fields

        def _make_dataproto(fields, task_type, k, temperature):
            """Wrap a build_teacher_dataproto_fields() output into a 1-row DataProto
            ready for compute_analysis_signals (sets kl_topk_k + temperature)."""
            tensors = {
                "input_ids": torch.tensor([fields["input_ids"]], dtype=torch.long),
                "attention_mask": torch.tensor([fields["attention_mask"]], dtype=torch.long),
                "position_ids": torch.tensor([fields["position_ids"]], dtype=torch.long),
                "responses": torch.tensor([fields["responses"]], dtype=torch.long),
            }
            return DataProto.from_dict(
                tensors=tensors,
                non_tensor_batch={"task_type": [task_type]},
                meta_info={"kl_topk_k": k, "temperature": temperature},
            )

        def _student_fields(prompt_ids, response_ids):
            return build_teacher_dataproto_fields("", prompt_ids, response_ids, tokenizer=None)

        def _rec_full_text(rec):
            return rec.get("full_text", "")

        cfg = self.config.analysis
        teacher_type = cfg.teacher_type
        conds = list(cfg.privileged_context)
        K = cfg.topk_k
        N = cfg.rollout_n
        out_dir = cfg.output_dir
        seed = cfg.get("seed", 42)
        max_q = cfg.get("max_questions", None)
        self.global_steps = 0

        # override group size for the rollout
        with open_dict(self.config):
            self.config.env.rollout.n = N

        # traj_uid -> per-trajectory record (for stage-B reference sampling)
        by_traj = defaultdict(dict)  # traj_uid -> {question_uid, task_type, ground_truth, correctness, full_text, turns:[...]}
        all_turn_rows = []  # one entry per (trajectory, turn) to be scored
        n_questions = 0

        for batch_dict in self.train_dataloader:
            if max_q is not None and n_questions >= max_q:
                break
            batch = DataProto.from_single_dict(batch_dict)

            # capture per-row metadata BEFORE env_kwargs is popped by the rollout.
            # NOTE: `uid` in the post-rollout batch is a per-question UUID string (not a
            # row index), so we cannot recover ground_truth from it. Instead we inject
            # these as non_tensor fields carried through the rollout (they survive
            # preprocess_batch -> repeat -> gather_rollout_data, like task_type does).
            extra_infos = batch.non_tensor_batch.get("extra_info", [{} for _ in range(len(batch.batch))])
            question_uids = [ei.get("index", i) if isinstance(ei, dict) else i for i, ei in enumerate(extra_infos)]
            task_types = list(batch.non_tensor_batch.get("task_type", ["math"] * len(question_uids)))
            env_kwargs_list = batch.non_tensor_batch.get("env_kwargs", [{} for _ in range(len(question_uids))])
            ground_truths = [ek.get("ground_truth") if isinstance(ek, dict) else None for ek in env_kwargs_list]

            # build gen_batch exactly like fit() (pop keys the rollout consumes)
            batch_keys_to_pop = ["input_ids", "attention_mask", "position_ids"]
            non_tensor_batch_keys_to_pop = ["raw_prompt_ids", "data_source"]
            for k in ["multi_modal_data", "raw_prompt", "tools_kwargs", "env_kwargs", "task_type"]:
                if k in batch.non_tensor_batch:
                    non_tensor_batch_keys_to_pop.append(k)
            gen_batch = batch.pop(batch_keys=batch_keys_to_pop,
                                  non_tensor_batch_keys=non_tensor_batch_keys_to_pop)
            gen_batch.meta_info = gen_batch.meta_info or {}
            gen_batch.meta_info["do_sample"] = True
            # carry question metadata through the rollout (mirrors how task_type is
            # carried); repeated N times inside multi_turn_loop along with the batch.
            gen_batch.non_tensor_batch["__analysis_gt__"] = np.array(ground_truths, dtype=object)
            gen_batch.non_tensor_batch["__analysis_qid__"] = np.array(question_uids, dtype=object)
            gen_batch.non_tensor_batch["__analysis_ttype__"] = np.array(task_types, dtype=object)

            # ---- Stage A: rollout ----
            gen_batch_output = self.traj_collector.multi_turn_loop(
                gen_batch=gen_batch,
                actor_rollout_wg=self.actor_rollout_wg,
                envs=self.envs,
                is_train=True,
            )

            # ---- split gen_batch_output by trajectory (traj_uid) ----
            traj_uids = list(gen_batch_output.non_tensor_batch["traj_uid"])
            episode_rewards = gen_batch_output.non_tensor_batch.get("episode_rewards",
                                                                   np.zeros(len(traj_uids)))
            input_ids_all = gen_batch_output.batch["input_ids"]          # (R, T) full prompt+response
            responses_all = gen_batch_output.batch["responses"]          # (R, L) response tokens
            attn_all = gen_batch_output.batch["attention_mask"]          # (R, T)

            # group turn-rows by traj_uid
            per_traj_turns = defaultdict(list)
            for r in range(len(traj_uids)):
                per_traj_turns[traj_uids[r]].append(r)

            for tuid, row_idxs in per_traj_turns.items():
                r0 = row_idxs[0]
                # recover question metadata from the carried non_tensor fields
                # (uid is a UUID string, not a row index — do NOT index row_meta by it).
                ttype = gen_batch_output.non_tensor_batch.get(
                    "__analysis_ttype__", gen_batch_output.non_tensor_batch.get("task_type", ["math"] * len(traj_uids))
                )[r0]
                if ttype is None:
                    ttype = "math"
                gt = gen_batch_output.non_tensor_batch.get("__analysis_gt__", [None] * len(traj_uids))[r0]
                qid = gen_batch_output.non_tensor_batch.get("__analysis_qid__", [str(tuid)] * len(traj_uids))[r0]
                correctness = int(float(episode_rewards[r0]) > 0.0)
                # full trajectory text = decoded prompt+response of all turns concatenated
                full_text_parts = []
                for r in row_idxs:
                    nonpad = attn_all[r].bool()
                    full_text_parts.append(self.tokenizer.decode(input_ids_all[r][nonpad], skip_special_tokens=True))
                full_text = "\n---turn---\n".join(full_text_parts)

                rec = by_traj[tuid]
                rec.update({"question_uid": qid,
                            "task_type": ttype, "ground_truth": gt,
                            "correctness": correctness, "full_text": full_text,
                            "turns": []})
                # each turn becomes a scoring unit
                for turn_i, r in enumerate(row_idxs):
                    resp = responses_all[r]
                    resp_window = resp.shape[0]
                    resp_len = int((attn_all[r][-resp_window:] > 0).sum().item())
                    # verl uses LEFT padding, so input_ids[r] = [PAD...][prompt][response].
                    # Strip the left padding from the prompt portion using attention_mask,
                    # so the teacher forward (built via build_teacher_dataproto_fields with
                    # all-ones attention_mask) never attends to pad tokens.
                    pre_resp_mask = attn_all[r][:-resp_window].bool()  # True on real prompt tokens
                    prompt_ids = input_ids_all[r][:-resp_window][pre_resp_mask].tolist()
                    response_ids = resp.tolist()[:resp_len]
                    rec["turns"].append({"turn": turn_i, "prompt_ids": prompt_ids,
                                         "response_ids": response_ids})
                    all_turn_rows.append({"traj_uid": tuid, "turn": turn_i,
                                          "prompt_ids": prompt_ids, "response_ids": response_ids,
                                          "response_length": resp_len})

            n_questions += len(set(question_uids))

        # ---- Stage A2: student own signals (one compute_analysis_signals per turn) ----
        # Self-teacher 'none' reuses this same forward (sanity: teacher==student logprob).
        for tr in all_turn_rows:
            tuid = tr["traj_uid"]
            rec = by_traj[tuid]
            ttype = rec["task_type"]
            s_fields = _student_fields(tr["prompt_ids"], tr["response_ids"])
            sdata = _make_dataproto(s_fields, ttype, K, self.config.actor_rollout_ref.rollout.temperature)
            s_out = self.actor_rollout_wg.compute_analysis_signals(sdata)
            tr["student_out"] = {
                "log_probs": s_out.batch["log_probs"][0, :tr["response_length"]],
                "entropys": s_out.batch["entropys"][0, :tr["response_length"]],
                "topk_indices": s_out.batch["topk_indices"][0, :tr["response_length"]],
                "topk_logprobs": s_out.batch["topk_logprobs"][0, :tr["response_length"]],
            }

        # ---- Stage B: teacher scoring per (turn, condition) ----
        rows = []
        for tr in all_turn_rows:
            tuid = tr["traj_uid"]
            rec = by_traj[tuid]
            ttype = rec["task_type"]
            gt = rec["ground_truth"]
            qid = rec["question_uid"]
            L = tr["response_length"]
            s_out = tr["student_out"]
            s_idx = s_out["topk_indices"]
            student_tokens = pack_student_tokens(
                s_out["log_probs"], s_out["entropys"], s_out["topk_indices"],
                s_out["topk_logprobs"], self.tokenizer,
            )

            conditions = {}
            for cond in conds:
                if cond not in applicable_conditions(ttype):
                    continue
                ref_uid, ref_correct, ref_text = None, None, None
                ref_truncated = False
                if cond in ("success_traj", "failure_traj"):
                    want_correct = (cond == "success_traj")
                    # pool = same-question trajectories (by_traj is keyed globally; filter to
                    # this question's trajectories via question_uid). Each pool entry carries
                    # the keys sample_ref_trajectory expects.
                    pool = [
                        {"traj_uid": tu, "correctness": v["correctness"],
                         "student_full_traj": v["full_text"]}
                        for tu, v in by_traj.items()
                        if v["question_uid"] == qid
                    ]
                    ref = sample_ref_trajectory(tuid, pool, want_correct,
                                                str(qid), tuid, cond, seed)
                    if ref is None:
                        conditions[cond] = {"defined": False}
                        continue
                    ref_uid = ref.get("traj_uid")
                    ref_correct = bool(ref.get("correctness", 0))
                    ref_text, ref_truncated = truncate_ref_text(ref.get("student_full_traj", ""))

                # self-teacher 'none': reuse student signals, intersection = K (sanity)
                if teacher_type == "self" and cond == "none":
                    conditions[cond] = pack_condition(
                        s_out["log_probs"], s_out["entropys"], s_out["topk_indices"],
                        s_out["topk_logprobs"], s_out["topk_indices"], self.tokenizer, K,
                        ref_traj_uid=None, ref_traj_correct=None, ref_traj_truncated=False,
                    )
                    continue

                t_fields = build_teacher_input_for_condition(
                    cond, ttype, gt, ref_text, tr["prompt_ids"], tr["response_ids"], self.tokenizer,
                )
                if t_fields is None:
                    conditions[cond] = {"defined": False}
                    continue
                tdata = _make_dataproto(t_fields, ttype, K, self.config.actor_rollout_ref.rollout.temperature)
                if teacher_type == "strong":
                    t_out = self.ref_policy_wg.compute_analysis_signals(tdata)
                else:
                    t_out = self.actor_rollout_wg.compute_analysis_signals(tdata)
                conditions[cond] = pack_condition(
                    t_out.batch["log_probs"][0, :L], t_out.batch["entropys"][0, :L],
                    t_out.batch["topk_indices"][0, :L], t_out.batch["topk_logprobs"][0, :L],
                    s_idx[:L], self.tokenizer, K,
                    ref_traj_uid=ref_uid, ref_traj_correct=ref_correct,
                    ref_traj_truncated=ref_truncated,
                )

            rows.append(assemble_row(
                task_type=ttype, question_uid=qid, traj_uid=tuid,
                correctness=rec["correctness"], student_full_traj=rec["full_text"],
                response_length=L, teacher_type=teacher_type,
                student_tokens=student_tokens, conditions=conditions,
                config_snapshot={"teacher_type": teacher_type, "privileged_context": conds,
                                 "topk_k": K, "rollout_n": N, "seed": seed},
                ground_truth=gt,
            ))

        priv_flags = ",".join(conds)
        path = f"{out_dir}/{teacher_type}__{priv_flags}.parquet"
        write_analysis_parquet(rows, path)
        print(f"[analysis] wrote {len(rows)} turn-rows ({len(by_traj)} trajectories) -> {path}")

    def fit(self):
        """
        The training loop of PPO.
        The driver process only need to call the compute functions of the worker group through RPC
        to construct the PPO dataflow.
        The light-weight advantage computation is done on the driver process.
        """
        from omegaconf import OmegaConf

        from verl.utils.tracking import Tracking

        logger = Tracking(
            project_name=self.config.trainer.project_name,
            experiment_name=self.config.trainer.experiment_name,
            default_backend=self.config.trainer.logger,
            config=OmegaConf.to_container(self.config, resolve=True),
        )

        self.global_steps = 0

        # load checkpoint before doing anything
        self._load_checkpoint()

        # analysis-only mode: capture student/teacher per-token signals and dump
        # parquet, then exit (no validation, no training). Mirrors val_only's
        # early-return pattern. Enabled via +analysis.enabled=true.
        if self.config.get("analysis", {}).get("enabled", False):
            self.run_analysis()
            return

        # perform validation before training
        # currently, we only support validation using the reward_function.
        if self.val_reward_fn is not None and self.config.trainer.get("val_before_train", True):
            val_metrics = self._validate()
            assert val_metrics, f"{val_metrics=}"
            pprint(f"Initial validation metrics: {val_metrics}")
            logger.log(data=val_metrics, step=self.global_steps)
            if self.config.trainer.get("val_only", False):
                return

        # add tqdm
        progress_bar = tqdm(total=self.total_training_steps, initial=self.global_steps, desc="Training Progress")

        # we start from step 1
        self.global_steps += 1
        last_val_metrics = None

        for epoch in range(self.config.trainer.total_epochs):
            for batch_dict in self.train_dataloader:
                metrics = {}
                timing_raw = {}
                batch: DataProto = DataProto.from_single_dict(batch_dict)

                # pop those keys for generation
                batch_keys_to_pop = ["input_ids", "attention_mask", "position_ids"]
                non_tensor_batch_keys_to_pop = ["raw_prompt_ids", "data_source"]
                # print(f"[DBG] {batch.non_tensor_batch.keys()=}") # [DBG] batch.non_tensor_batch.keys()=dict_keys(['task_type', 'data_source', 'env_kwargs', 'extra_info', 'ability', 'reward_model', 'raw_prompt_ids', 'raw_prompt', 'index', 'tools_kwargs'])
                if "multi_modal_data" in batch.non_tensor_batch:
                    non_tensor_batch_keys_to_pop.append("multi_modal_data")
                if "raw_prompt" in batch.non_tensor_batch:
                    non_tensor_batch_keys_to_pop.append("raw_prompt")
                if "tools_kwargs" in batch.non_tensor_batch:
                    non_tensor_batch_keys_to_pop.append("tools_kwargs")
                if "env_kwargs" in batch.non_tensor_batch:
                    non_tensor_batch_keys_to_pop.append("env_kwargs")
                if "task_type" in batch.non_tensor_batch:
                    non_tensor_batch_keys_to_pop.append("task_type")
                gen_batch = batch.pop(
                    batch_keys=batch_keys_to_pop,
                    non_tensor_batch_keys=non_tensor_batch_keys_to_pop,
                )

                is_last_step = self.global_steps >= self.total_training_steps

                with _timer("step", timing_raw):
                    # generate a batch
                    with _timer("gen", timing_raw):
                        # if not self.async_rollout_mode:
                        #     gen_batch_output = self.actor_rollout_wg.generate_sequences(gen_batch)
                        # else:
                        #     self.async_rollout_manager.wake_up()
                        #     gen_batch_output = self.async_rollout_manager.generate_sequences(gen_batch)
                        #     self.async_rollout_manager.sleep()

                        ################ agent-environment loop ###############
                        gen_batch_output = self.traj_collector.multi_turn_loop(
                                                                gen_batch=gen_batch,
                                                                actor_rollout_wg=self.actor_rollout_wg,
                                                                envs=self.envs,
                                                                is_train=True,
                                                                )
                    if self.config.algorithm.adv_estimator == AdvantageEstimator.REMAX:
                        with _timer("gen_max", timing_raw):
                            gen_baseline_batch = deepcopy(gen_batch)
                            gen_baseline_batch.meta_info["do_sample"] = False
                            gen_baseline_output = self.actor_rollout_wg.generate_sequences(gen_baseline_batch)

                            batch = batch.union(gen_baseline_output)
                            reward_baseline_tensor = self.reward_fn(batch)
                            reward_baseline_tensor = reward_baseline_tensor.sum(dim=-1)

                            batch.pop(batch_keys=list(gen_baseline_output.batch.keys()))

                            batch.batch["reward_baselines"] = reward_baseline_tensor

                            del gen_baseline_batch, gen_baseline_output

                    # batch.non_tensor_batch["uid"] = np.array([str(uuid.uuid4()) for _ in range(len(batch.batch))], dtype=object)
                    # # repeat to align with repeated responses in rollout
                    # batch = batch.repeat(repeat_times=self.config.actor_rollout_ref.rollout.n, interleave=True)
                    # batch = batch.union(gen_batch_output)
                    del batch
                    batch = gen_batch_output

                    if self.config.algorithm.adv_estimator == AdvantageEstimator.GiGPO:
                        step_rewards_tensor = core_gigpo.compute_step_discounted_returns(
                            batch=batch,
                            gamma=self.config.algorithm.gamma
                        )
                        batch.batch['step_rewards'] = step_rewards_tensor
                    
                    batch = adjust_batch(self.config, batch)

                    batch.batch["response_mask"] = compute_response_mask(batch)
                    # balance the number of valid tokens on each dp rank.
                    # Note that this breaks the order of data inside the batch.
                    # Please take care when you implement group based adv computation such as GRPO and rloo
                    if self.config.trainer.balance_batch:
                        self._balance_batch(batch, metrics=metrics)

                    # compute global_valid tokens
                    batch.meta_info["global_token_num"] = torch.sum(batch.batch["attention_mask"], dim=-1).tolist()

                    reward_extra_infos_dict = None
                    rollout_dump_extra_infos = {}
                    with _timer("reward", timing_raw):
                        # compute reward model score
                        if self.use_rm:
                            reward_tensor = self.rm_wg.compute_rm_score(batch)
                            batch = batch.union(reward_tensor)

                        if self.config.reward_model.launch_reward_fn_async:
                            future_reward = compute_reward_async.remote(batch, self.config, self.tokenizer)
                        else:
                            reward_tensor, reward_extra_infos_dict = compute_reward(batch, self.reward_fn)

                    # recompute old_log_probs
                    kl_topk_source = self.config.actor_rollout_ref.actor.get("kl_topk_source", "ref")
                    kl_loss_type = self.config.actor_rollout_ref.actor.kl_loss_type
                    kl_topk_k = self.config.actor_rollout_ref.actor.get('kl_topk_tokens', None)
                    use_full_kl = kl_loss_type in ("full_forward", "full_reverse")
                    use_actor_topk = (
                        use_full_kl and kl_topk_source == "actor"
                        and kl_topk_k is not None and kl_topk_k > 0
                    )

                    with _timer("old_log_prob", timing_raw):
                        if use_actor_topk:
                            batch.meta_info["kl_topk_k"] = kl_topk_k
                            old_log_prob = self.actor_rollout_wg.compute_log_prob_with_logits(batch)
                        else:
                            old_log_prob = self.actor_rollout_wg.compute_log_prob(batch)
                        entropys = old_log_prob.batch["entropys"]
                        response_masks = batch.batch["response_mask"]
                        loss_agg_mode = self.config.actor_rollout_ref.actor.loss_agg_mode
                        entropy_loss = agg_loss(loss_mat=entropys, loss_mask=response_masks, loss_agg_mode=loss_agg_mode)
                        old_log_prob_metrics = {"actor/entropy_loss": entropy_loss.detach().item()}
                        metrics.update(old_log_prob_metrics)

                        # Entropy top-k masking: only train on the highest-entropy tokens (注意我们按sample实现)
                        entropy_top_ratio = self.config.actor_rollout_ref.actor.get("entropy_top_ratio", None)
                        if entropy_top_ratio is not None and entropy_top_ratio < 1.0:
                            entropy_mask = _compute_entropy_top_mask(entropys, response_masks, entropy_top_ratio)
                            batch.batch["entropy_mask"] = entropy_mask
                            kept = entropy_mask.sum().item()
                            total = response_masks.sum().item()
                            metrics.update({
                                "actor/entropy_mask_kept_ratio": kept / max(total, 1.0),
                                "actor/entropy_mask_kept_tokens": kept,
                            })

                        if self.config.trainer.get("rollout_data_dir", None):
                            had_batch_entropys = "entropys" in batch.batch
                            if not had_batch_entropys:
                                batch.batch["entropys"] = entropys
                            self._attach_rollout_dump_infos(batch, rollout_dump_extra_infos)
                            if not had_batch_entropys:
                                batch.batch.pop("entropys", None)

                        old_log_prob.batch.pop("entropys")
                        batch = batch.union(old_log_prob)

                        if "rollout_log_probs" in batch.batch.keys():
                            # TODO: we may want to add diff of probs too.
                            rollout_old_log_probs = batch.batch["rollout_log_probs"]
                            actor_old_log_probs = batch.batch["old_log_probs"]
                            attention_mask = batch.batch["attention_mask"]
                            responses = batch.batch["responses"]
                            response_length = responses.size(1)
                            response_mask = attention_mask[:, -response_length:]

                            rollout_probs = torch.exp(rollout_old_log_probs)
                            actor_probs = torch.exp(actor_old_log_probs)
                            rollout_probs_diff = torch.abs(rollout_probs - actor_probs)
                            rollout_probs_diff = torch.masked_select(rollout_probs_diff, response_mask.bool())
                            rollout_probs_diff_max = torch.max(rollout_probs_diff)
                            rollout_probs_diff_mean = torch.mean(rollout_probs_diff)
                            rollout_probs_diff_std = torch.std(rollout_probs_diff)
                            metrics.update(
                                {
                                    "training/rollout_probs_diff_max": rollout_probs_diff_max.detach().item(),
                                    "training/rollout_probs_diff_mean": rollout_probs_diff_mean.detach().item(),
                                    "training/rollout_probs_diff_std": rollout_probs_diff_std.detach().item(),
                                }
                            )

                    if self.use_reference_policy:
                        # Check if using OPD with top-k KL divergence
                        use_opd_topk = (
                            self.config.algorithm.adv_estimator == AdvantageEstimator.OPD and
                            self.config.algorithm.get("opd", {}).get("topk", False)
                        )
                        opd_k = self.config.algorithm.get("opd", {}).get("k", 50)
                        
                        if use_opd_topk is True and kl_topk_k is not None:
                            raise ValueError("algorithm.opd.topk and actor_rollout_ref.actor.kl_topk_tokens cannot be set together.")

                        # compute reference log_prob
                        with _timer("ref", timing_raw):
                            if use_full_kl:
                                if kl_loss_type == "full_reverse":
                                    if use_actor_topk:
                                        # Actor top-k: ref gathers at actor's top-k indices
                                        batch.batch["kl_topk_indices"] = batch.batch["actor_topk_indices"]
                                        if not self.ref_in_actor:
                                            ref_log_prob = self.ref_policy_wg.compute_ref_log_prob_at_indices(batch)
                                        else:
                                            ref_log_prob = self.actor_rollout_wg.compute_ref_log_prob_at_indices(batch)
                                    else:
                                        # Ref top-k (default): ref computes its own top-k indices
                                        batch.meta_info["kl_topk_k"] = kl_topk_k
                                        if not self.ref_in_actor:
                                            ref_log_prob = self.ref_policy_wg.compute_ref_log_prob_with_logits(batch)
                                        else:
                                            ref_log_prob = self.actor_rollout_wg.compute_ref_log_prob_with_logits(batch)
                                else:
                                    raise ValueError(f"Unsupported KL loss type: {kl_loss_type}. We only consider full_reverse KL loss type for now.")

                            else: # fall into original implementation (use_opd_topk: topk KLD as advantage)
                                if use_opd_topk:
                                    # Compute ref log prob with top-k for true KL divergence
                                    # Pass topk_k via meta_info (DP_COMPUTE_PROTO only accepts DataProto args)
                                    batch.meta_info["topk_k"] = opd_k
                                    if not self.ref_in_actor:
                                        ref_log_prob = self.ref_policy_wg.compute_ref_log_prob_with_topk(batch)
                                    else:
                                        ref_log_prob = self.actor_rollout_wg.compute_ref_log_prob_with_topk(batch)
                                else:
                                    if not self.ref_in_actor:
                                        ref_log_prob = self.ref_policy_wg.compute_ref_log_prob(batch)
                                    else:
                                        ref_log_prob = self.actor_rollout_wg.compute_ref_log_prob(batch)
                            batch = batch.union(ref_log_prob)
                        
                        # Compute student's log probs for teacher's top-k indices if using OPD topk
                        if use_opd_topk and "teacher_topk_indices" in batch.batch:
                            with _timer("student_topk", timing_raw):
                                # Pass topk_indices via batch tensor (will be split by dispatcher)
                                # The indices are already in batch.batch from ref_log_prob union
                                student_topk_output = self.actor_rollout_wg.compute_log_prob_for_topk_indices(batch)
                                batch.batch["student_topk_log_probs"] = student_topk_output.batch["student_topk_log_probs"]
                        
                        # Visualize teacher vs student distributions
                        if self.config.trainer.get("visualize_distribution", False):
                            visualize_freq = self.config.trainer.get("visualize_distribution_freq", 100)
                            if self.global_steps % visualize_freq == 0:
                                try:
                                    from verl.utils.visualize_distribution import visualize_teacher_student_batch
                                    
                                    # Extract task_type for filename
                                    task_type = None
                                    if 'task_type' in batch.non_tensor_batch:
                                        task_type = str(batch.non_tensor_batch['task_type'][0])
                                    
                                    output_dir = self.config.trainer.get(
                                        "visualize_distribution_dir",
                                        f"{self.config.trainer.default_hdfs_dir}/visualizations"
                                    )
                                    
                                    visualize_teacher_student_batch(
                                        batch=batch,
                                        teacher_log_probs=batch.batch['ref_log_prob'],
                                        student_log_probs=batch.batch['old_log_probs'],
                                        tokenizer=self.tokenizer,
                                        global_step=self.global_steps,
                                        output_dir=output_dir,
                                        num_samples=self.config.trainer.get("visualize_distribution_samples", 2),
                                        task_type=task_type,
                                        num_tokens=self.config.trainer.get("visualize_distribution_ref_tokens", 1),
                                    )
                                except Exception as e:
                                    print(f"[Warning] Failed to generate distribution visualization: {e}")
                                    import traceback
                                    traceback.print_exc()
                        if self.config.trainer.get("visualize_tea_stu_diff", False):
                            try:
                                from verl.utils.visualize_distribution import visualize_teacher_student_diff
                                output_dir = self.config.trainer.get(
                                    "visualize_distribution_dir",
                                    f"{self.config.trainer.default_hdfs_dir}/visualizations"
                                )
                                visualize_teacher_student_diff(
                                    batch=batch,
                                    teacher_log_probs=batch.batch['ref_log_prob'],
                                    student_log_probs=batch.batch['old_log_probs'],
                                    global_step=self.global_steps,
                                    output_dir=output_dir,
                                )
                            except Exception as e:
                                print(f"[Warning] Failed to generate teacher-student difference visualization: {e}")
                                import traceback
                                traceback.print_exc()

                    # compute values
                    if self.use_critic:
                        with _timer("values", timing_raw):
                            values = self.critic_wg.compute_values(batch)
                            batch = batch.union(values)

                    with _timer("adv", timing_raw):
                        # we combine with rule-based rm
                        reward_extra_infos_dict: dict[str, list]
                        if self.config.reward_model.launch_reward_fn_async:
                            reward_tensor, reward_extra_infos_dict = ray.get(future_reward)
                        if reward_extra_infos_dict is None:
                            reward_extra_infos_dict = {}
                        batch.batch["token_level_scores"] = reward_tensor

                        print(f"{list(reward_extra_infos_dict.keys())=}")
                        if reward_extra_infos_dict:
                            batch.non_tensor_batch.update({k: np.array(v) for k, v in reward_extra_infos_dict.items()})
                        for key, value in rollout_dump_extra_infos.items():
                            reward_extra_infos_dict.setdefault(key, value)

                        # compute rewards. apply_invalid_action_penalty if available
                        if self.config.actor_rollout_ref.actor.get('use_invalid_action_penalty', False):
                            batch, invalid_metrics = apply_invalid_action_penalty(batch,
                                                                                  invalid_action_penalty_coef=self.config.actor_rollout_ref.actor.invalid_action_penalty_coef,
                                                                                  )
                            metrics.update(invalid_metrics)

                        if self.config.algorithm.adv_estimator != AdvantageEstimator.OPD:
                            # compute rewards. apply_kl_penalty if available
                            if self.config.algorithm.use_kl_in_reward:
                                batch, kl_metrics = apply_kl_penalty(batch, kl_ctrl=self.kl_ctrl_in_reward, kl_penalty=self.config.algorithm.kl_penalty)
                                metrics.update(kl_metrics)
                            else:
                                batch.batch["token_level_rewards"] = batch.batch["token_level_scores"]
                        
                            # compute advantages, executed on the driver process
                            norm_adv_by_std_in_grpo = self.config.algorithm.get("norm_adv_by_std_in_grpo", True)  # GRPO adv normalization factor

                            batch = compute_advantage(
                                batch,
                                adv_estimator=self.config.algorithm.adv_estimator,
                                gamma=self.config.algorithm.gamma,
                                lam=self.config.algorithm.lam,
                                num_repeat=self.config.actor_rollout_ref.rollout.n,
                                norm_adv_by_std_in_grpo=norm_adv_by_std_in_grpo,
                                multi_turn=self.config.actor_rollout_ref.rollout.multi_turn.enable,
                                use_pf_ppo=self.config.algorithm.use_pf_ppo,
                                pf_ppo_reweight_method=self.config.algorithm.pf_ppo.reweight_method,
                                pf_ppo_weight_pow=self.config.algorithm.pf_ppo.weight_pow,
                                step_advantage_w=self.config.algorithm.gigpo.step_advantage_w,
                                gigpo_mode=self.config.algorithm.gigpo.mode,
                                gigpo_enable_similarity= self.config.algorithm.gigpo.enable_similarity,
                                gigpo_similarity_thresh=self.config.algorithm.gigpo.similarity_thresh,
                            )
                        else: # OPD method
                            batch = compute_advantage(
                                batch,
                                adv_estimator=self.config.algorithm.adv_estimator,
                                gamma=self.config.algorithm.get("opd", {}).get("gamma", 0.0),
                                reward_weight=self.config.algorithm.get("opd", {}).get("reward_weight", 0.0),
                                use_opd_topk=self.config.algorithm.get("opd", {}).get("topk", False),
                                clip_log_ratio=self.config.actor_rollout_ref.actor.get("clip_log_ratio", False), # this config is not that naturally related to OPD, but we keep it here for compatibility
                            )

                        if self.config.trainer.get("rollout_data_dir", None):
                            self._attach_rollout_dump_infos(batch, reward_extra_infos_dict)

                    # update critic
                    if self.use_critic:
                        with _timer("update_critic", timing_raw):
                            critic_output = self.critic_wg.update_critic(batch)
                        critic_output_metrics = reduce_metrics(critic_output.meta_info["metrics"])
                        metrics.update(critic_output_metrics)

                    # implement critic warmup
                    if self.config.trainer.critic_warmup <= self.global_steps:
                        # update actor
                        with _timer("update_actor", timing_raw):
                            batch.meta_info["multi_turn"] = self.config.actor_rollout_ref.rollout.multi_turn.enable
                            actor_output = self.actor_rollout_wg.update_actor(batch)
                        actor_output_metrics = reduce_metrics(actor_output.meta_info["metrics"])
                        metrics.update(actor_output_metrics)

                    # Log rollout generations if enabled
                    rollout_data_dir = self.config.trainer.get("rollout_data_dir", None)
                    if rollout_data_dir and (self.global_steps == 1 or self.global_steps % self.config.trainer.get("log_rollout_freq", 50) == 0):
                        self._log_rollout_data(batch, reward_extra_infos_dict, timing_raw, rollout_data_dir)

                    # validate
                    if self.val_reward_fn is not None and self.config.trainer.test_freq > 0 and (is_last_step or self.global_steps % self.config.trainer.test_freq == 0):
                        with _timer("testing", timing_raw):
                            val_metrics: dict = self._validate()
                            if is_last_step:
                                last_val_metrics = val_metrics
                        metrics.update(val_metrics)

                    if self.config.trainer.save_freq > 0 and (is_last_step or self.global_steps % self.config.trainer.save_freq == 0):
                        with _timer("save_checkpoint", timing_raw):
                            self._save_checkpoint()

                # training metrics
                metrics.update(
                    {
                        "training/global_step": self.global_steps,
                        "training/epoch": epoch,
                    }
                )
                # collect metrics
                metrics.update(compute_data_metrics(batch=batch, use_critic=self.use_critic))
                metrics.update(compute_timing_metrics(batch=batch, timing_raw=timing_raw))
                # TODO: implement actual tflpo and theoretical tflpo
                n_gpus = self.resource_pool_manager.get_n_gpus()
                metrics.update(compute_throughout_metrics(batch=batch, timing_raw=timing_raw, n_gpus=n_gpus))

                # TODO: make a canonical logger that supports various backend
                logger.log(data=metrics, step=self.global_steps)

                progress_bar.update(1)
                self.global_steps += 1
                if is_last_step:
                    pprint(f"Final validation metrics: {last_val_metrics}")
                    progress_bar.close()
                    return
