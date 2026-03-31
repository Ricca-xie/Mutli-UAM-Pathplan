# import sys
# sys.path.append('../')
# sys.path.append('../TransSimHub')
# sys.path.append('../TransSimHub/tshub')
import json
import os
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
    ac_env = ACMultiWrapper(ac_env, aircraft_inits, passenger_seq, snir_min=snir_min, filepath=log_file, reach_dist_multiplier=3.0)
    action_space = {_ac_id: 8 for _ac_id in ac_ids}
    ac_env = ACEnvironmentPZ(ac_env, action_space=action_space)

    return ac_env

if __name__ == '__main__':
    # env_name = "beijing_UAM"
    # env_name = "danmark_UAM"
    # env_name = "detroit_UAM"
    # env_name = "Hamburg_UAM"
    # env_name = "Hatay_UAM"
    env_name = "Silicon_UAM"
    speed = 300 # 60: 50*50, 100: 30*30 # 160:70*70 # 220：50*50
    snir_min = -2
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
            "position":(1700, 2000, 100), "speed":speed, "heading":(1,1,0), "communication_range":60,
            "if_sumo_visualization": True, "img_file": path_convert('./asset/drone.png'),
            # "custom_update_cover_radius":custom_update_cover_radius # 使用自定义覆盖范围的计算
        },
        'drone_2': {
            "aircraft_type": "drone",
            "action_type": "horizontal_multi_movement",
            "position":(6300, 7000, 100), "speed":speed, "heading":(1,1,0), "communication_range":60,
            "if_sumo_visualization": True, "img_file": path_convert('./asset/drone.png'),
            # "custom_update_cover_radius":custom_update_cover_radius # 使用自定义覆盖范围的计算
        },
        #     'drone_3': {
        #     "aircraft_type": "drone",
        #     "action_type": "horizontal_multi_movement",
        #     "position":(7800, 9300, 100), "speed":speed, "heading":(1,1,0), "communication_range":60,
        #     "if_sumo_visualization": True, "img_file": path_convert('./asset/drone.png'),
        #     # "custom_update_cover_radius":custom_update_cover_radius # 使用自定义覆盖范围的计算
        # },
    }
    # passenger_seq = {
    #     'num_seconds': 500,
    #     "passenger_seq": {  # 5 users
    #         # "step_0": [[(2220, 1400), (2000, 1100)], [(1400, 1680), (1270, 450)], [(650, 1000), (1700, 620)]], # models_4
    #         # "step_0": [[(8960, 9650), (10320, 9650)], [(9560, 9650), (11320, 9650)], [(10000, 9650), (10160, 9650)]], # test reward setting
    #         # "step_0": [[(11900, 11563), (12500, 11563)],  [(8000, 3500), (9160, 3500)]], # test reward setting
    #         "step_0": [[(13500, 8563), (8894, 7055)], [(3400, 5720), (5500, 9600)]],
    #     }  
    # }
    
    # passenger_seq 路径与 env_name 保持一致（例如 Hatay_UAM -> passenger_info_Hatay.json）
    env_prefix = env_name.replace('_UAM', '')
    passenger_cfg_path = path_convert(f'./configs/env_configs/passenger_info_{env_prefix}.json')
    # 若不存在对应文件，则回退到 Hatay 配置
    if not os.path.exists(passenger_cfg_path):
        print(f"Warning: {passenger_cfg_path} not found")

    with open(passenger_cfg_path, 'r') as file:
        passenger_seq = json.load(file)["passenger_info"]
    
    ac_ids = list(aircraft_inits.keys())

    env = make_pz_envs(
        ac_ids=ac_ids,
        sumo_cfg=sumo_cfg,
        net_file=net_file,
        snir_files=snir_files,
        snir_min=snir_min,
        aircraft_inits=aircraft_inits,
        passenger_seq=passenger_seq,
        num_seconds=passenger_seq['num_seconds'],
        log_file=log_file,
        use_gui=False,
    )

    # parallel_api_test(env, num_cycles=1_000_000) # 这种 agent 变化会导致无法通过 test, 但是可以在 torchrl 里面使用
    for _ in range(1): # 完整运行2次仿真, 查看是否有出错
        state, info = env.reset()
        core_env = env.env  # ACEnvironmentPZ -> ACMultiWrapper

        # 调试：打印前15步乘客出现情况（可见乘客索引与id）
        debug_max_step = 15
        if core_env.passen_mask is not None:
            visible_idx = np.where(core_env.passen_mask[0] == 0)[0].tolist()
            visible_ids = [core_env.passen_id_list[i] for i in visible_idx] if core_env.passen_id_list is not None else []
            print(f"[PassengerDebug] step=0 visible_idx={visible_idx} visible_ids={visible_ids}")

        done = False
        cumulative_reward = {ac_id: 0.0 for ac_id in ac_ids}
        while not done:
            # random_action = {
            #     _ac_ids:np.random.randint(7) for _ac_ids in ac_ids
            # }
            random_action = {
                _ac_ids:0 for _ac_ids in ac_ids
            }
            observations, rewards, terminations, truncations, infos = env.step(random_action)

            # 调试：打印 step 1~14 乘客出现情况
            step_time = int(infos[ac_ids[0]]["step_time"])
            if step_time < debug_max_step and core_env.passen_mask is not None:
                visible_idx = np.where(core_env.passen_mask[step_time] == 0)[0].tolist()
                visible_ids = [core_env.passen_id_list[i] for i in visible_idx] if core_env.passen_id_list is not None else []
                print(f"[PassengerDebug] step={step_time} visible_idx={visible_idx} visible_ids={visible_ids}")

            for ac_id in cumulative_reward:
                cumulative_reward[ac_id] += rewards.get(ac_id, 0.0)
            done = all(terminations.values())
        print("Cumulative Reward:", cumulative_reward)

    # print(env.actru_trajectory)

    # 使用完整 passenger_config 构造目标点，确保所有乘客起终点都可视化
    all_goal_points = [
        [
            (p["start_center"][0], p["start_center"][1]),
            (p["end_center"][0], p["end_center"][1]),
        ]
        for p in passenger_seq.get("passenger_config", [])
    ]


    # 进行可视化
    render_map(
        x_min=env.x_min,
        y_min=env.y_min,
        x_max=env.x_max,
        y_max=env.y_max,
        resolution=env.resolution,
        grid_z=env.grid_z, # env.grid_z env.noise_grid_z
        trajectories=env.actru_trajectory,
        goal_points=all_goal_points,
        speed=speed,  # 60: 50*50, 100: 30*30 aircraft_inits["drone_1"]["speed"]
        snir_threshold=snir_min,
        img_path=path_convert("./check_log/snir_ori.jpg")
    )
    env.close()

