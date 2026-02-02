# import sys
# sys.path.append('../')
# sys.path.append('../TransSimHub')
# sys.path.append('../TransSimHub/tshub')
import numpy as np
from typing import List

from torchrl.data.llm import reward

# from prompt_toolkit.shortcuts import radiolist_dialog

# from pettingzoo.test import parallel_api_test

from env_utils.aircraft_snir_env import ACSNIREnvironment
from env_utils.ac_multi_wrapper import ACMultiWrapper
from env_utils.pz_env import ACEnvironmentPZ

from tshub.utils.get_abs_path import get_abs_path
from tshub.utils.init_log import set_logger

from env_utils.vis_snir import render_map

path_convert = get_abs_path(__file__)
set_logger(path_convert('./'))

def make_pz_envs(
        ac_ids:List[str],
        sumo_cfg:str, net_file:str,aircraft_inits:dict,
        passenger_seq:dict, snir_files:dict,snir_min:int,
        num_seconds:int, use_gui:bool,log_file:str
    ):
    ac_env = ACSNIREnvironment(
        sumo_cfg=sumo_cfg,
        ac_ids=ac_ids,
        num_seconds=num_seconds,
        net_file=net_file,
        radio_map_files=snir_files,
        aircraft_inits=aircraft_inits,
        use_gui=use_gui
    )
    ac_env = ACMultiWrapper(ac_env, aircraft_inits, passenger_seq, snir_min=snir_min, filepath=log_file)
    ac_env = ACEnvironmentPZ(ac_env, action_space={"drone_1": 8, "drone_2": 8})

    return ac_env

if __name__ == '__main__':
    # env_name = "berlin_UAM"
    env_name = "beijing_UAM"
    speed = 300 # 60: 50*50, 100: 30*30 # 160:70*70 # 220：50*50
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
            "position":(11200, 11563, 100), "speed":speed, "heading":(1,1,0), "communication_range":60,
            "if_sumo_visualization": True, "img_file": path_convert('./asset/drone.png'),
            # "custom_update_cover_radius":custom_update_cover_radius # 使用自定义覆盖范围的计算
        },
        'drone_2': {
            "aircraft_type": "drone",
            "action_type": "horizontal_multi_movement",
            "position":(5000, 3500, 100), "speed":speed, "heading":(1,1,0), "communication_range":60,
            "if_sumo_visualization": True, "img_file": path_convert('./asset/drone.png'),
            # "custom_update_cover_radius":custom_update_cover_radius # 使用自定义覆盖范围的计算
        },
    }
    passenger_seq = {
        'num_seconds': 500,
        "passenger_seq": {  # 5 users
            # "step_0": [[(2220, 1400), (2000, 1100)], [(1400, 1680), (1270, 450)], [(650, 1000), (1700, 620)]], # models_4
            # "step_0": [[(8960, 9650), (10320, 9650)], [(9560, 9650), (11320, 9650)], [(10000, 9650), (10160, 9650)]], # test reward setting
            # "step_0": [[(11900, 11563), (12500, 11563)],  [(8000, 3500), (9160, 3500)]], # test reward setting
            "step_0": [[(13500, 8563), (8894, 7055)], [(3400, 5720), (5500, 9600)]],
            # "step_5": [[(4951, 6238), (934, 4850)]],  # (4951, 6238), (934, 4850)
            # "step_8": [[(2175, 6506), (5100, 2500)]],  # (2175, 6906), (5100, 2500)
            # "step_15": [[(2234, 3850), (7900, 2430)]],  # (2234, 3850), (7900, 2430)
            # # "step_93": [[(9570, 6210), (6900, 4430)]], # (2234, 3850), (7900, 2430)
        }  # 新的坐标
    }
    env = make_pz_envs(
        ac_ids=['drone_1', 'drone_2'],  # ac_ids=['drone_1', 'drone_2'],  # 2个UAM
        sumo_cfg=sumo_cfg,
        net_file=net_file,
        snir_files=snir_files,
        snir_min=-20,
        aircraft_inits=aircraft_inits,
        passenger_seq=passenger_seq,
        num_seconds=500,
        log_file=log_file,
        use_gui=False,
    )

    # parallel_api_test(env, num_cycles=1_000_000) # 这种 agent 变化会导致无法通过 test, 但是可以在 torchrl 里面使用
    for _ in range(1): # 完整运行2次仿真, 查看是否有出错
        state, info = env.reset()
        done = False
        cumulative_reward = {ac_id: 0.0 for ac_id in ['drone_1', 'drone_2']}
        while not done:
            # random_action = {
            #     _ac_ids:np.random.randint(7) for _ac_ids in ['drone_1', 'drone_2']
            # }
            random_action = {
                _ac_ids:0 for _ac_ids in ['drone_1', 'drone_2']
            }
            observations, rewards, terminations, truncations, infos = env.step(random_action)
            for ac_id in cumulative_reward:
                cumulative_reward[ac_id] += rewards.get(ac_id, 0.0)
            done = all(terminations.values())
        print("Cumulative Reward:", cumulative_reward)

    # print(env.actru_trajectory)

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
        speed=speed,  # 60: 50*50, 100: 30*30 aircraft_inits["drone_1"]["speed"]
        snir_threshold=-17,
        img_path=path_convert("./check_log/snir_ori.jpg")
    )
    env.close()

