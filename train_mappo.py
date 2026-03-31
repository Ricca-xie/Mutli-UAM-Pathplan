import os
import json
import tqdm
import time
import torch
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
from env_utils.make_multi_ac_env import make_parallel_env

from torchrl.collectors import SyncDataCollector
from torchrl.data import TensorDictReplayBuffer
from torchrl.data.replay_buffers.samplers import SamplerWithoutReplacement
from torchrl.data.replay_buffers.storages import LazyTensorStorage
from torchrl.objectives import ClipPPOLoss, ValueEstimators
from torchrl.record.loggers import generate_exp_name, get_logger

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


def train(exp_config_path:str, num_envs:int=1):

    with open(exp_config_path, 'r') as file:
        exp_config = json.load(file)
    env_config = load_environment_config(exp_config['environment_json'])
    passenger_info = load_environment_config(exp_config['passenger_json'])
    device = f'cuda:{env_config["cuda_id"]}' if torch.cuda.is_available() else 'cpu'
    print(f'device: {device}')

    # 超参数设置
    num_envs = num_envs # 同时开启的环境个数
    n_iters = 100

    env_name = exp_config["environment_name"]  # 环境名称
    model_name = exp_config["model_name"]  # 模型结构

    aircraft_inits = build_aircraft_inits(env_config)
    passenger_info = passenger_info["passenger_info"]
    action_space = env_config["action_space"]
    num_seconds = env_config["num_seconds"]  # 仿真时间
    frames_per_batch = num_envs*env_config["num_seconds"]*2 # 差不多是 2 轮游戏
    memory_size = frames_per_batch
    collector_total_frames = frames_per_batch*n_iters
    minibatch_size = num_envs*(env_config["num_seconds"]//2) # multi-agent 这个参数稍微大一些, 至少包含一半的数据# multi-agent 这个参数稍微大一些, 至少包含一半的数据
    num_epochs = 10 # optimization steps per batch of data collected, 10-15 即可

    # create env
    sumo_cfg = path_convert(f"./sumo_envs/{env_name}/{env_name}.sumocfg")
    net_file = path_convert(f"./sumo_envs/{env_name}/{env_name}.net.xml")
    # log_file = path_convert(f"./check_log/{env_name}")

    param_name = f'explore_{num_seconds}_n_steps_{env_config["n_steps"]}_lr_{str(env_config["lr"])}_batch_size_{env_config["batch_size"]}'
    log_path = path_convert(
        f'real_time/{env_name}/P{env_config["passenger_len"]}/speed_{env_config["speed"]}/snir_{env_config["snir_min"]}/{model_name}/{param_name}/logs/')
    model_path = path_convert(
        f'real_time/{env_name}/P{env_config["passenger_len"]}/speed_{env_config["speed"]}/snir_{env_config["snir_min"]}/{model_name}/{param_name}/models/')
    tensorboard_path = path_convert(
        f'real_time/{env_name}/P{env_config["passenger_len"]}/speed_{env_config["speed"]}/snir_{env_config["snir_min"]}/{model_name}/{param_name}/tensorboard/')
    snir_files = {
        '100': path_convert(f"./sumo_envs/{env_name}/{env_name}_SNIR_100.txt"),
    }

    os.makedirs(log_path, exist_ok=True)
    os.makedirs(model_path, exist_ok=True)
    os.makedirs(tensorboard_path, exist_ok=True)

    env = make_parallel_env(
        num_envs=num_envs,
        ac_ids=env_config["ac_ids"],
        sumo_cfg=sumo_cfg,
        net_file=net_file,
        passenger_info=passenger_info,
        aircraft_inits=aircraft_inits,
        radio_map_files=snir_files,
        snir_min=env_config["snir_min"],
        num_seconds=num_seconds,
        action_space=action_space,
        use_gui=False,
        log_file=log_path,
        reach_dist_multiplier=env_config.get("reach_dist_multiplier", 3.0)
    )


    # #################
    # Policy and Critic
    # #################
    action_spec = env.action_spec
    policy_gen = policy_module(model_name, action_spec, device)
    policy = policy_gen.make_policy_module()

    value_gen = critic_module(model_name, device)
    value_module = value_gen.make_critic_module()

    # Data Collector
    collector = SyncDataCollector(
        env,  # 收集数据的环境
        policy,  # 收集的策略
        device=device,
        storing_device=device,
        frames_per_batch=frames_per_batch,
        total_frames=collector_total_frames,
    )

    # Reply Buffer
    replay_buffer = TensorDictReplayBuffer(
        storage=LazyTensorStorage(memory_size, device=device),
        sampler=SamplerWithoutReplacement(),
        batch_size=minibatch_size,
    )

    # Loss
    loss_module = ClipPPOLoss(
        actor=policy,
        critic=value_module,
        clip_epsilon=0.2,
        entropy_coef=0.03, # 0.01已试过
        normalize_advantage=False,
    )
    loss_module.set_keys(
        reward=env.reward_key,
        action=env.action_key,
        done=("agents", "done"),
        terminated=("agents", "terminated"),
    )
    loss_module.make_value_estimator(
        ValueEstimators.GAE, gamma=0.9, lmbda=0.9
    )
    optim = torch.optim.Adam(loss_module.parameters(), 5e-5)

    # Create Logger
    # tensorboard_dir = f'D:\\主机全部文件\\RA_419\\UAV_Path_planing\\code\\Multi-UAM-Path\\real_time\\{env_name}\\P{env_config["passenger_len"]}\\speed_{env_config["speed"]}\\snir_{env_config["snir_min"]}\\{model_name}\\{param_name}\\tensorboard'
    tb_model_dir = f'{env_name}_P{env_config["passenger_len"]}_speed_{env_config["speed"]}_snir_{env_config["snir_min"]}_{model_name}_{param_name}'
    exp_name = generate_exp_name(tb_model_dir, "UAM")
    tb_logger = get_logger(
        'tensorboard',
        logger_name="tensorboard_mappo",
        experiment_name=exp_name
    )

    # Start Training
    pbar = tqdm.tqdm(total=collector_total_frames)
    total_time = 0
    total_frames = 0  # 当前训练的 frames
    sampling_start = time.time()
    last_k_iters = 10
    best_reward_last_k = float('-inf')
    best_iter_last_k = None

    for i, tensordict_data in enumerate(collector):
        pbar.update(tensordict_data.numel())

        sampling_time = time.time() - sampling_start

        with torch.no_grad():
            loss_module.value_estimator(
                tensordict_data,
                params=loss_module.critic_network_params,
                target_params=loss_module.target_critic_network_params,
            )
        current_frames = tensordict_data.numel()
        total_frames += current_frames
        data_view = tensordict_data.reshape(-1)
        replay_buffer.extend(data_view)

        training_tds = []
        training_start = time.time()
        for _ in range(num_epochs):  # optimization steps per batch of data collected
            for _ in range(frames_per_batch // minibatch_size):
                subdata = replay_buffer.sample()
                loss_vals = loss_module(subdata)
                training_tds.append(loss_vals.detach())

                loss_value = (
                        loss_vals["loss_objective"]
                        + loss_vals["loss_critic"]
                        + loss_vals["loss_entropy"]
                )

                loss_value.backward()

                total_norm = torch.nn.utils.clip_grad_norm_(
                    loss_module.parameters(), max_norm=40
                )
                training_tds[-1].set("grad_norm", total_norm.mean())

                optim.step()
                optim.zero_grad()

        collector.update_policy_weights_()

        training_time = time.time() - training_start

        iteration_time = sampling_time + training_time
        total_time += iteration_time
        training_tds = torch.stack(training_tds)

        # More logs
        log_info = log_training(
            tb_logger,
            training_tds,
            tensordict_data,
            sampling_time,
            training_time,
            total_time,
            i,
            current_frames,
            total_frames,
            step=i,
        )
        # 每10个迭代保存一次模型
        # if (i+1) % 10 == 0:
        #     policy_gen.save_model(os.path.join(model_path, f'actor_iter_{i+1}.pkl'))
        #     value_gen.save_model(os.path.join(model_path, f'critic_iter_{i+1}.pkl'))
        #     # print(f"Saved model at iteration {i+1}, episode_reward_mean={log_info['train/reward/episode_reward_mean']:.6f}")

        # 最后 10 个迭代中保存最优模型
        if i >= n_iters - last_k_iters:
            current_reward = log_info["train/reward/episode_reward_mean"]
            # 保存该模型
            policy_gen.save_model(os.path.join(model_path, f'actor_iter_{i+1}.pkl'))
            value_gen.save_model(os.path.join(model_path, f'critic_iter_{i+1}.pkl'))
            if current_reward > best_reward_last_k:
                best_reward_last_k = current_reward
                best_iter_last_k = i
                policy_gen.save_model(os.path.join(model_path, 'best_actor.pkl'))
                value_gen.save_model(os.path.join(model_path, 'best_critic.pkl'))
                print(f"Update best model in last {last_k_iters} iters: iter={best_iter_last_k}, episode_reward_mean={best_reward_last_k:.6f}")

        sampling_start = time.time()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--scenario_name",
        type=str,
        default="danmark",
        choices=["beijing", "danmark", "detroit","Hamburg","Hatay","Silicon"],
        help="Scenario name used to select exp config",
    )
    args = parser.parse_args()

    scenario_name = args.scenario_name
    scenario_to_model = {
        "beijing": "local_all_mlp_beijing",
        "danmark": "local_all_mlp_danmark",
        "detroit": "local_all_mlp_detroit",
        "Hamburg": "local_all_mlp_Hamburg",
        "Hatay": "local_all_mlp_Hatay",
        "Silicon": "local_all_mlp_Silicon",
    }

    if scenario_name not in scenario_to_model:
        raise ValueError(
            f"Unknown scenario_name: {scenario_name}. "
            f"Available scenarios: {list(scenario_to_model.keys())}"
        )

    model_name = scenario_to_model[scenario_name]  
    train(
        num_envs=5, # 同时开启的环境数
        exp_config_path=path_convert(f'./configs/exp_configs/{model_name}.json')
    )
