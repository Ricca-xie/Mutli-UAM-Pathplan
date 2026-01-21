import os
import json
import tqdm
import time
import torch
# import argparse
# from loguru import logger
import sys
sys.path.append('../')
sys.path.append('../TransSimHub')
sys.path.append('../TransSimHub/tshub')

from tshub.utils.get_abs_path import get_abs_path
from tshub.utils.init_log import set_logger

# env
from env_utils.make_multi_ac_env import make_multi_envs, make_parallel_env
from env_utils.vis_snir import render_map
from torchrl.envs.utils import ExplorationType, set_exploration_type

# actor & critic
from train_utils.make_log import log_training
from train_utils.make_actor_module import policy_module
from train_utils.make_critic_module import critic_module

path_convert = get_abs_path(__file__)
set_logger(path_convert('./'), file_log_level="INFO", terminal_log_level="ERROR")

def load_environment_config(env_config_path):
    env_config_path = path_convert(f'./configs/env_configs/{env_config_path}')
    with open(env_config_path, 'r') as file:
        config = json.load(file)
    return config

def build_aircraft_inits(cfg):
    aircraft_inits = {}

    for aid, raw in cfg["aircraft_inits"].items():
        aircraft_inits[aid] = {
            "aircraft_type": raw["aircraft_type"],
            "action_type": raw["action_type"],
            "position": tuple(raw["position"]),
            "speed": raw["speed"],
            "heading": tuple(raw["heading"]),
            "communication_range": raw["communication_range"],
            "if_sumo_visualization": raw["if_sumo_visualization"],
            "img_file": path_convert(raw["img_file"]),
        }

    return aircraft_inits


if __name__ == "__main__":
    scenario_name = "beijing"
    model_name = "local_all_mlp" # local_all_mlp
    exp_config_path = path_convert(f'./configs/exp_configs/{model_name}.json')

    with open(exp_config_path, 'r') as file:
        exp_config = json.load(file)
    env_config = load_environment_config(exp_config['environment_json'])
    device = f'cuda:{env_config["cuda_id"]}' if torch.cuda.is_available() else 'cpu'

    # 超参数设置

    env_name = exp_config["environment_name"]  # 环境名称
    model_name = exp_config["model_name"]  # 模型结构

    aircraft_inits = build_aircraft_inits(env_config)
    passenger_info = env_config["passenger_info"]
    action_space = env_config["action_space"]
    num_seconds = env_config["num_seconds"]  # 仿真时间

    # create env
    sumo_cfg = path_convert(f"./sumo_envs/{env_name}/{env_name}.sumocfg")
    net_file = path_convert(f"./sumo_envs/{env_name}/{env_name}.net.xml")
    log_file = path_convert(f"./check_log/{env_name}")
    #
    param_name = f'explore_{num_seconds}_n_steps_{env_config["n_steps"]}_lr_{str(env_config["lr"])}_batch_size_{env_config["batch_size"]}'
    log_path = path_convert(
        f'real_time/{env_name}/P{env_config["passenger_len"]}/speed_{env_config["speed"]}/snir_{env_config["snir_min"]}/{model_name}/{param_name}/logs/')
    model_path = path_convert(
        f'real_time/{env_name}/P{env_config["passenger_len"]}/speed_{env_config["speed"]}/snir_{env_config["snir_min"]}/{model_name}/{param_name}/models/')
    # tensorboard_path = path_convert(
    #     f'real_time/{env_name}/P{env_config["passenger_len"]}/speed_{env_config["speed"]}/snir_{env_config["snir_min"]}/{model_name}/{param_name}/tensorboard/')
    snir_files = {
        '100': path_convert(f"./sumo_envs/{env_name}/{env_name}_SNIR_100.txt"),
    }

    # 1. Create Env
    env = make_multi_envs(
        ac_ids=env_config['ac_ids'],
        sumo_cfg=sumo_cfg,
        net_file=net_file,
        num_seconds=199, # num_seconds < rollouts里的max_steps，就可以得到最后的actru_trajectory
        use_gui=False,
        action_space=action_space,
        passenger_info=passenger_info,
        aircraft_inits=aircraft_inits,
        radio_map_files=snir_files,
        snir_min=env_config['snir_min'],
        log_file=log_file,
        device=device,
    )

    # 2. Load Model Dict
    action_spec = env.action_spec
    policy_gen = policy_module(model_name, action_spec, device)
    policy_gen.load_model(os.path.join(model_path, "95_actor.pkl"))
    policy = policy_gen.make_policy_module()

    # 3. Simulation with environment using the policy, ExplorationType.MODE, ExplorationType.RANDOM
    with torch.no_grad(), set_exploration_type(ExplorationType.MODE):
        rollouts = env.rollout(
            policy=policy,
            auto_reset=True,
            auto_cast_to_device=True,
            break_when_any_done=False,
            max_steps=200
        )
    
    # Eval reward summary
    reward_key = env.reward_key
    reward_path = ("next",) + reward_key if isinstance(reward_key, tuple) else ("next", reward_key)
    rewards = rollouts.get(reward_path)
    print(f"total reward: {rewards.sum().item():.4f}")
    print(f"mean reward per step: {rewards.mean().item():.4f}")

    print(f'actru_trajectory: {len(env.actru_trajectory["drone_1"])}')
    
    # 进行可视化
    render_map(
        x_min=env.x_min,
        y_min=env.y_min,
        x_max=env.x_max,
        y_max=env.y_max,
        resolution=env.resolution,
        grid_z=env.grid_z, # env.grid_z env.noise_grid_z
        trajectories=env.actru_trajectory,
        goal_points=env.goal_seq,
        speed=env_config['speed'],  # 60: 50*50, 100: 30*30 aircraft_inits["drone_1"]["speed"]
        snir_threshold=env_config['snir_min'],
        img_path=path_convert(f'./eval_image/{env_name}_P{env_config["passenger_len"]}_speed_{env_config["speed"]}_snir_{env_config["snir_min"]}_{model_name}_{param_name}.jpg')
    )
