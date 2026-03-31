import os
import json
import tqdm
import time
import torch
import numpy as np
import argparse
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
from plot_utils.plot_gif import render_trajectory_gif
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


def unwrap_multi_env(env):
    current_env = env
    visited = set()

    for _ in range(10):
        if current_env is None:
            return None

        if hasattr(current_env, "padded_passen_attr"):
            return current_env

        visited.add(id(current_env))

        next_env = None
        for attr_name in ["env", "base_env", "_env"]:
            if hasattr(current_env, attr_name):
                candidate = getattr(current_env, attr_name)
                if candidate is not None and id(candidate) not in visited:
                    next_env = candidate
                    break

        if next_env is None:
            return None

        current_env = next_env

    return None


def trim_trajectories_with_manual_goals(trajectories, manual_goal_points):
    """按手动指定终点对轨迹截断；仅当轨迹中第一次精确出现该点时才截断。"""
    if not trajectories:
        return trajectories, {}

    if not manual_goal_points:
        return trajectories, {}

    trimmed_trajectories = {}
    trim_debug_info = {}

    for drone_id, path in trajectories.items():
        if not path:
            trimmed_trajectories[drone_id] = path
            continue

        # 若未给该UAM设置终点，不截断
        if drone_id not in manual_goal_points:
            trimmed_trajectories[drone_id] = path
            trim_debug_info[drone_id] = {
                "reached": False,
                "reach_idx": None,
                "orig_len": int(len(path)),
                "trimmed_len": int(len(path)),
                "reason": "manual_goal_not_set",
            }
            continue

        # 手动设置为None时，不截断
        if manual_goal_points[drone_id] is None:
            trimmed_trajectories[drone_id] = path
            trim_debug_info[drone_id] = {
                "reached": False,
                "reach_idx": None,
                "orig_len": int(len(path)),
                "trimmed_len": int(len(path)),
                "reason": "manual_goal_is_none",
            }
            continue

        manual_goal_xy = tuple(manual_goal_points[drone_id][:2])

        first_reach_idx = None
        for idx, pos in enumerate(path):
            pos_xy = tuple(pos[:2])
            if pos_xy == manual_goal_xy:
                first_reach_idx = idx
                break

        # 若reach_idx==0，不截断（按你的要求）
        if first_reach_idx == 0:
            trimmed_trajectories[drone_id] = path
            trim_debug_info[drone_id] = {
                "reached": True,
                "reach_idx": 0,
                "orig_len": int(len(path)),
                "trimmed_len": int(len(path)),
                "reason": "reach_idx_is_zero_no_trim",
            }
        elif first_reach_idx is not None:
            # 命中到达阈值后，确保截断轨迹最后一个点严格等于手动终点
            snapped_path = list(path[:first_reach_idx + 1])
            snapped_path[-1] = manual_goal_xy
            trimmed_trajectories[drone_id] = snapped_path
            trim_debug_info[drone_id] = {
                "reached": True,
                "reach_idx": int(first_reach_idx),
                "orig_len": int(len(path)),
                "trimmed_len": int(len(snapped_path)),
                "reason": "trimmed_on_first_reach_and_snap_to_manual_goal",
            }
        else:
            trimmed_trajectories[drone_id] = path
            trim_debug_info[drone_id] = {
                "reached": first_reach_idx is not None,
                "reach_idx": int(first_reach_idx) if first_reach_idx is not None else None,
                "orig_len": int(len(path)),
                "trimmed_len": int(len(path)),
                "reason": "no_reach_or_reach_at_last_step",
            }

    return trimmed_trajectories, trim_debug_info


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--scenario_name",
        type=str,
        default="danmark",
        choices=["beijing", "danmark", "detroit","Hamburg", "Hatay","Silicon"],
        help="Scenario name used to select exp config",
    )
    args = parser.parse_args()

    scenario_name = args.scenario_name

    scenario_to_model = {
        "beijing": "local_all_mlp_beijing", # Mode
        "danmark": "local_all_mlp_danmark", # random
        "detroit": "local_all_mlp_detroit", # Mode
        "Hamburg": "local_all_mlp_Hamburg", # Mode
        "Hatay": "local_all_mlp_Hatay",     # random
        "Silicon": "local_all_mlp_Silicon", # random
    }

    if scenario_name not in scenario_to_model:
        raise ValueError(
            f"Unknown scenario_name: {scenario_name}. "
            f"Available scenarios: {list(scenario_to_model.keys())}"
        )

    model_name = scenario_to_model[scenario_name] # local_all_mlp_wait_0.03
    exp_config_path = path_convert(f'./configs/exp_configs/{model_name}.json')

    with open(exp_config_path, 'r') as file:
        exp_config = json.load(file)
    env_config = load_environment_config(exp_config['environment_json'])
    passen_config = load_environment_config(exp_config['passenger_json'])
    device = f'cuda:{env_config["cuda_id"]}' if torch.cuda.is_available() else 'cpu'

    # 1. 超参数设置

    env_name = exp_config["environment_name"]  # 环境名称
    model_name = exp_config["model_name"]  # 模型结构

    aircraft_inits = build_aircraft_inits(env_config)

    passenger_info = passen_config["passenger_info"]
    action_space = env_config["action_space"]
    num_seconds = env_config["num_seconds"]  # 仿真时间

    sumo_cfg = path_convert(f"./sumo_envs/{env_name}/{env_name}.sumocfg")
    net_file = path_convert(f"./sumo_envs/{env_name}/{env_name}.net.xml")
    log_file = path_convert(f"./eval_log/log/{env_name}")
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

    # 2. Create Env
    env = make_multi_envs(
        ac_ids=env_config['ac_ids'],
        sumo_cfg=sumo_cfg,
        net_file=net_file,
        num_seconds=499, # num_seconds < rollouts里的max_steps，就可以得到最后的actru_trajectory
        use_gui=False,
        action_space=action_space,
        passenger_info=passenger_info,
        aircraft_inits=aircraft_inits,
        radio_map_files=snir_files,
        snir_min=env_config['snir_min'],
        min_safe_ac_distance=env_config.get("min_safe_ac_distance", 300.0),
        reach_dist_multiplier=env_config.get("reach_dist_multiplier", 3.0),
        log_file=log_file,
        device=device,
    )

    # 3. Load Model Dict
    action_spec = env.action_spec
    policy_gen = policy_module(model_name, action_spec, device)
    policy_gen.load_model(os.path.join(model_path, "best_actor.pkl"))
    policy = policy_gen.make_policy_module()

    # 4. Simulation with environment using the policy, ExplorationType.MODE, ExplorationType.RANDOM
    with torch.no_grad(), set_exploration_type(ExplorationType.RANDOM):
        rollouts = env.rollout(
            policy=policy,
            auto_reset=True,
            auto_cast_to_device=True,
            break_when_any_done=True,  # 任何agent done就停止
            max_steps=500
        )

    print(f'actru_trajectory length for drone_1: {len(env.actru_trajectory["drone_1"])}')
    print(f'actru_trajectory length for drone_2: {len(env.actru_trajectory["drone_2"])}')
    # print(f'actru_trajectory for drone_1: {env.actru_trajectory["drone_1"]}')
    # print(f'actru_trajectory for drone_2: {env.actru_trajectory["drone_2"]}')
    print(f'goal_seq: {env.goal_seq}')

    # 手动设置每个UAM的终点（不设置或置空 dict 时，不截断轨迹）
    # 示例：
    # manual_goal_points = {
    #     "drone_1": (x1, y1),
    #     "drone_2": (x2, y2),
    # }
    # goal_point和scenario_name对应
    goal_points_to_scenario = {
        "Hamburg": {
            "drone_1": None,
            "drone_2": (2800, 1500),
        },
        "beijing": {
            "drone_1": None,
            "drone_2": (7500, 2000),
        },          
        "danmark": {
            "drone_1": None,
            "drone_2": (9200, 6200),
        },
        "detroit": {
            "drone_1": (4500, 7200),
            "drone_2": None,
        },
        "Hatay":{
            "drone_1": (2600, 2300),
            "drone_2": (8100, 9300),
            "drone_3": None
        },
        "Silicon":{
            "drone_1": None,
            "drone_2": (6600, 2200),    
        }
    }
    manual_goal_points = goal_points_to_scenario[scenario_name]

    # 仅当手动设置终点后，才对对应UAM进行轨迹截断
    trajectories_for_plot, trim_debug_info = trim_trajectories_with_manual_goals(
        trajectories=env.actru_trajectory,
        manual_goal_points=manual_goal_points,
    )

    print(
        "trajectory lengths after optional manual trim:",
        {k: len(v) for k, v in trajectories_for_plot.items()}
    )
    print("trajectory trim debug:", trim_debug_info)

    # 额外调试：检查截断后最后一个点是否与手动终点一致（或在阈值内）
    for drone_id, path in trajectories_for_plot.items():
        manual_goal = manual_goal_points.get(drone_id, None) if manual_goal_points else None
        if not path:
            print(f"[trim-check] {drone_id}: empty trajectory, manual_goal={manual_goal}")
            continue

        last_point = tuple(path[-1][:2])
        if manual_goal is None:
            print(f"[trim-check] {drone_id}: manual_goal=None, last_point={last_point}, no_trim_expected")
            continue

        manual_goal_xy = tuple(manual_goal[:2])
        dist_to_goal = float(np.linalg.norm(np.array(last_point, dtype=np.float32) - np.array(manual_goal_xy, dtype=np.float32)))
        print(
            f"[trim-check] {drone_id}: manual_goal={manual_goal_xy}, "
            f"last_point={last_point}, dist_to_goal={dist_to_goal:.3f}"
        )

        # 计算每架UAM完成任务所用的步数（轨迹长度）以及所有飞行器都完成任务时的总步数
        # 此时 trajectories_for_plot 已经根据 manual_goal_points（goal_points_to_scenario）进行过截断，
        # 对于设置了终点的飞行器，其轨迹最后一个点就是对应的终点，轨迹长度即可视为完成任务所需步数
        steps_per_drone = {drone_id: len(path) for drone_id, path in trajectories_for_plot.items() if path}
        total_steps_all_done = sum(steps_per_drone.values())

        print("steps_per_drone:", steps_per_drone)
        print("total_steps_all_done:", total_steps_all_done)

    # 5. 进行可视化
    # test_path = path_convert(f'./eval_log/image/path_image/{env_name}/test.png') 
    # background_img_path = path_convert(f'./sumo_envs/{env_name}/sumo_osm.png')
    # render_map(
    #     x_min=env.x_min,
    #     y_min=env.y_min,
    #     x_max=env.x_max,
    #     y_max=env.y_max,
    #     resolution=env.resolution,
    #     grid_z=env.grid_z, # env.grid_z env.noise_grid_z
    #     trajectories=trajectories_for_plot,
    #     goal_points=env.goal_seq,
    #     speed=env_config['speed'],  # 60: 50*50, 100: 30*30 aircraft_inits["drone_1"]["speed"]
    #     snir_threshold=env_config['snir_min'], # env_config['snir_min']
    #     img_path=path_convert(f'./eval_log/image/path_image/{env_name}/P{env_config["passenger_len"]}_speed_{env_config["speed"]}_snir_{env_config["snir_min"]}_{model_name}_{param_name}_osm.png'),
    #     background_img_path=path_convert(f'./sumo_envs/{env_name}/sumo_osm.png')
    #     # img_path=test_path,
    #     # background_img_path=None
    # )

    # # 6. 生成轨迹动图 GIF（仅当全部乘客服务完成时）
    # all_passengers_served = False
    # core_env = unwrap_multi_env(env)
    # if core_env is not None and core_env.padded_passen_attr is not None:
    #     all_passengers_served = np.all(core_env.padded_passen_attr[:, -1] == 1)

    # if all_passengers_served:
    #     print("all passengers have been served!")
    #     print("开始生成轨迹动图 GIF...")

    #     # 提取乘客出现的时间步：从passen_mask中找出每个乘客第一次可用(mask==0)的步骤
    #     goal_step_times = []
    #     if core_env is not None and core_env.passen_mask is not None:
    #         passen_mask = core_env.passen_mask  # shape: (total_steps, max_passengers)
    #         for passenger_idx in range(len(env.goal_seq)):
    #             # 找出该乘客第一次出现(mask为0)的步骤
    #             appear_step = np.where(passen_mask[:, passenger_idx] == 0)[0]
    #             if len(appear_step) > 0:
    #                 goal_step_times.append(int(appear_step[0]))  # S出现的时间
    #             else:
    #                 goal_step_times.append(0)  # 默认step 0出现
    #     else:
    #         # 如果无法获取，默认所有乘客在step 0出现
    #         goal_step_times = [0] * len(env.goal_seq)

    #     print(f"Passenger appearance steps: {goal_step_times}")

    #     render_trajectory_gif(
    #         x_min=env.x_min,
    #         y_min=env.y_min,
    #         x_max=env.x_max,
    #         y_max=env.y_max,
    #         resolution=env.resolution,
    #         grid_z=env.grid_z,
    #         trajectories=trajectories_for_plot,
    #         goal_points=env.goal_seq,
    #         goal_step_times=goal_step_times,
    #         speed=env_config['speed'],
    #         snir_threshold=env_config['snir_min'],
    #         gif_path=path_convert(f'./eval_log/image/path_image/{env_name}/P{env_config["passenger_len"]}_speed_{env_config["speed"]}_snir_{env_config["snir_min"]}_{model_name}_{param_name}.gif'),
    #         duration=0.5  # 每帧间隔 1.5 秒
    #     )
    # else:
    #     print("not all passengers have been served, skip trajectory gif generation")
