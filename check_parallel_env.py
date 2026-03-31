from loguru import logger
import sys
sys.path.append('../')
sys.path.append('../TransSimHub')
sys.path.append('../TransSimHub/tshub')
from tshub.utils.get_abs_path import get_abs_path
from tshub.utils.init_log import set_logger
from env_utils.make_multi_ac_env import make_parallel_env

path_convert = get_abs_path(__file__)
set_logger(path_convert('./'), file_log_level="INFO", terminal_log_level="WARNING")

if __name__ == '__main__':
    # env_name = "berlin_UAM"
    env_name = "detroit_UAM"
    sumo_cfg = path_convert(f"./sumo_envs/{env_name}/{env_name}.sumocfg")
    net_file = path_convert(f"./sumo_envs/{env_name}/{env_name}.net.xml")
    log_file = path_convert(f'./check_log/{env_name}')
    snir_files = {
        '100': path_convert(f"./sumo_envs/{env_name}/{env_name}_SNIR_100.txt"),
        # xxx, 这里可以添加不同高度的文件
    }
    aircraft_inits = {
        'drone_1': {
            "aircraft_type": "drone",
            "action_type": "horizontal_multi_movement",
            "position": (8260, 9650, 100), "speed": 160, "heading": (1, 1, 0), "communication_range": 60,
            "if_sumo_visualization": True, "img_file": path_convert('./asset/drone.png'),
            # "custom_update_cover_radius":custom_update_cover_radius # 使用自定义覆盖范围的计算
        },
        'drone_2': {
            "aircraft_type": "drone",
            "action_type": "horizontal_multi_movement",
            "position": (8260, 9650, 100), "speed": 160, "heading": (1, 1, 0), "communication_range": 60,
            "if_sumo_visualization": True, "img_file": path_convert('./asset/drone.png'),
            # "custom_update_cover_radius":custom_update_cover_radius # 使用自定义覆盖范围的计算
        },
    }
    passenger_seq = {
        'num_seconds': 2500 + 10,
        "passenger_seq": {  # 5 users
            # "step_0": [[(2220, 1400), (2000, 1100)], [(1400, 1680), (1270, 450)], [(650, 1000), (1700, 620)]], # models_4
            "step_0": [[(9710, 8100), (6594, 7563)], [(8894, 7055), (3400, 5720)]],
            "step_5": [[(4951, 6238), (934, 4850)]],  # (4951, 6238), (934, 4850)
            "step_8": [[(2175, 6506), (5100, 2500)]],  # (2175, 6906), (5100, 2500)
            "step_15": [[(2234, 3850), (7900, 2430)]],  # (2234, 3850), (7900, 2430)
            # "step_93": [[(9570, 6210), (6900, 4430)]], # (2234, 3850), (7900, 2430)
        }  # 新的坐标
    }
    action_space = 8
    tsc_env = make_parallel_env(
        num_envs=1,
        ac_ids=['drone_1', 'drone_2'],
        sumo_cfg=sumo_cfg,
        net_file=net_file,
        passenger_info=passenger_seq,
        aircraft_inits=aircraft_inits,
        radio_map_files=snir_files,
        num_seconds=500,
        action_space=action_space,
        use_gui=False,
        log_file=log_file,
        snir_min=-15,
        reach_dist_multiplier=3.0
    )
    rollouts = tsc_env.rollout(1_000, break_when_any_done=False)
    for r in rollouts:
        logger.info(f'RL: {r}')