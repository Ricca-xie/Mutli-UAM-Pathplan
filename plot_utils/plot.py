import sys
sys.path.append('../')
sys.path.append('../TransSimHub')
sys.path.append('../TransSimHub/tshub')
from tshub.utils.plot_reward_curves import plot_reward_curve, plot_multi_reward_curves
from tshub.utils.get_abs_path import get_abs_path
import json
path_convert = get_abs_path(__file__)
# set_logger(path_convert('./'), file_log_level="INFO", terminal_log_level="ERROR")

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
    model_name = "local_all_mlp"  # local_all_mlp
    exp_config_path = path_convert(f'./configs/exp_configs/{model_name}.json')

    with open(exp_config_path, 'r') as file:
        exp_config = json.load(file)
    env_config = load_environment_config(exp_config['environment_json'])
    # device = f'cuda:{env_config["cuda_id"]}' if torch.cuda.is_available() else 'cpu'

    param_name = f'explore_{env_config["num_seconds"]}_n_steps_{env_config["n_steps"]}_lr_{str(env_config["lr"])}_batch_size_{env_config["batch_size"]}'

    log_files = [
        path_convert
            (f'real_time/{exp_config["environment_name"]}/P{env_config["passenger_len"]}/speed_{env_config["speed"]}/snir_{env_config["snir_min"]}/{model_name}/{param_name}/logs/{i}.monitor.csv')
        for i in range(5) # 环境数不在config里
    ]
    plot_reward_curve(log_files, fill_outliers=False, output_file=path_convert(f'./eval_log/image/converge/{exp_config["environment_name"]}/P{env_config["passenger_len"]}_speed_{env_config["speed"]}_S{env_config["snir_min"]}_{model_name}_{param_name}_reward_curve.png'))

    #####Berlin######
    # multi_log_files = {
    #     "SINR Threshold=-7": [path_convert(f'./multi_logfile/logs_-7/{i}.monitor.csv') for i in range(args.num_envs)],
    #     "SINR Threshold=-3": [path_convert(f'./multi_logfile/logs_-3/{i}.monitor.csv') for i in range(args.num_envs)],
    # }
    # plot_multi_reward_curves(multi_log_files, output_file='multi_reward_curve.png')

    #####Detroit######
    # multi_log_files = {
    #     "SINR Threshold=-21": [path_convert(f'./D_multi_logfile/logs_-21/{i}.monitor.csv') for i in range(args.num_envs)],
    #     "SINR Threshold=-17": [path_convert(f'./D_multi_logfile/logs_-17/{i}.monitor.csv') for i in
    #                            range(args.num_envs)],
    # }
    # plot_multi_reward_curves(multi_log_files, output_file='D_multi_reward_curve.png')