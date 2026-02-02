'''
@Author: Ricca
@Date: 2024-07-16
@Description: 处理 ACEnvironment，and multiple agents
+ state wrapper: 获得每个 aircraft 在覆盖范围内车辆的信息, 只有 aircraft与车辆进行通信
+ reward wrapper: aircraft 覆盖车辆个数
@LastEditTime:
'''
import numpy as np
import gymnasium as gym
from collections import deque
import time
import math
import random

from gymnasium.core import Env
from typing import Any, SupportsFloat, Tuple, Dict, List
from stable_baselines3.common.monitor import ResultsWriter

class ACMultiWrapper(gym.Wrapper):
    """Aircraft Env Wrapper for single junction with tls_id
    """

    def __init__(self, env: Env, aircraft_inits, passenger_info: Dict, snir_min: int, filepath:str, max_states: int = 3) -> None:
        super().__init__(env)
        self.max_states = max_states
        self.filepath = filepath  # 日志文件路径
        self.initial_points = {
            _ac_id: ac_value["position"]
            for _ac_id, ac_value in self.env.tsc_env.aircraft_inits.items()
        }
        self.agent_num = len(aircraft_inits.keys())
        self.agent_id = list(aircraft_inits.keys()) # ['drone_1', 'drone_2']
        self._pos_set = {
            _ac_id:deque([self._get_initial_state()] * max_states, maxlen=max_states)
            for _ac_id in self.agent_id
        }  # max state : 3
        self.speed = aircraft_inits["drone_1"]["speed"]
        # reset 的时候会获得的静态信息
        self.x_min, self.y_min, self.x_max, self.y_max, self.resolution = 0, 0, None, None, None
        self.grid_z = None # 原始snir map
        self.scaled_snir_grid = None # 以速度为边长scaled的map，加入state
        self.noise_grid_z = None # 加入了噪声的map
        self.noise_scaled_grid = []  # 以噪声map为基础，scaled后的map，不加入state
        self.noise_coarse_grid = []  # 以噪声map为基础，coarse，加入state
        self.noi_sinr_num = 3 # 噪声sinr图的数量
        self.ac_history_pos = None  # 记录 aircraft 的历史轨迹, 用于绘图, 需要在 reset 的时候初始化
        self.actru_trajectory = None  # 记录ac的最后一个点，防止reset后，记录被清除，用于绘图
        self.ac_sit_flag = None  # 飞机是否有剩余座位
        self.uncertainty_matrix = None  # 记录整体的飞机飞过的次数的不确定性矩阵
        self.uncertainty_agent = None # 记录每个飞机的飞行的记录
        self.side_length = None  # 地图边长
        self.uncertainty_x_max, self.uncertainty_y_max = None, None  # 不确定性矩阵的大小
        self.no_progress_steps = None # 无进展步数
        self.progress_flag = False  # 进展标志

        # snir threshold
        self.snir_min = snir_min

        # passenger attributes 初始化用户信息
        self.total_step = passenger_info["num_seconds"] + 10  # 总步数
        self.passenger_step_dict = passenger_info["passenger_seq"]  # 对应时间的乘客列表字典
        self.passenger_step_num = {}  # 对应时间的乘客数量字典
        self.goal_seq = []
        max_passen_num = 0
        for key, _seq in self.passenger_step_dict.items():
            max_passen_num += len(_seq)
            self.goal_seq += self.passenger_step_dict[key]
            self.passenger_step_num[int(key.split("_")[-1])] = max_passen_num

        self.max_passen_num = int(max_passen_num)  # 最大乘客数
        self.passen_mask = np.zeros((self.total_step, self.max_passen_num))  # 创建mask
        # passen_step_num_array = self.passenger_step_num[0]*np.zeros((self.total_step,1))
        self.passen_mask = np.ones((self.total_step, self.max_passen_num))  # 创建mask

        for i in range(self.total_step):
            if i in self.passenger_step_num.keys():
                passen_len = self.passenger_step_num[i]
                self.passen_mask[i:, :passen_len] = 0

        # 乘客信息矩阵，第1，2列为乘客起点相对飞行器的坐标，
        # 第3，4列为乘客终点相对飞行器的坐标，第5列为乘客与飞行器的距离，第6列为乘客与起点的距离，
        # 第7列为乘客与终点的距离，第8列为乘客是否在飞行器上，第9列为乘客是否被服务过
        self.padded_passen_attr = np.zeros((self.max_passen_num, 8+self.agent_num))

        # action 转换
        speed = self.speed

        # # 8个方向
        self.air_actions = {
            0: (speed, 0), # -> 右
            1: (speed, 2), # ↗ 右上
            2: (speed, 4), # ↑ 正上
            3: (speed, 6), # ↖ 左上
            4: (speed, 8), # ← 左
            5: (speed, 10),# ↙ 左下
            6: (speed, 12), # ↓ 正下
            7: (speed, 14), # ↘ 右下
        }
        self.opsite_actions = {
            0: self.air_actions[4],  # → 右  -> ← 左
            1: self.air_actions[5],  # ↗ 右上 -> ↙ 左下
            2: self.air_actions[6],  # ↑ 正上 -> ↓ 正下
            3: self.air_actions[7],  # ↖ 左上 -> ↘ 右下
            4: self.air_actions[0],  # ← 左  -> → 右
            5: self.air_actions[1],  # ↙ 左下 -> ↗ 右上
            6: self.air_actions[2],  # ↓ 正下 -> ↑ 正上
            7: self.air_actions[3],  # ↘ 右下 -> ↖ 左上
        }
        self.re_step_count = 0 # 记录回退次数
        self.last_feature_set = None # 记录上一次的feature set
        self.consecutive_reverse_count = None  # 记录每个飞机的连续回退次数，防止无限循环
        self.max_consecutive_reverse = 0  # 最大连续回退次数
        self.last_legal_pos = None  # 记录每个飞机最后一次合法状态时的坐标

        # #######
        # Writer
        # #######
        if self.filepath is not None:
            self.t_start = time.time()
            self.results_writer = ResultsWriter(
                filepath,
                header={"t_start": self.t_start},
            )
            self.rewards_writer = list()

    def _get_initial_state(self) -> List[int]:
        return [0, 0, 2]  # x,y,seat_num

    def get_state_set(self):
        return np.array(self.state_set, dtype=np.float32)

    def get_distance(self, p1: List, p2: List) -> float:
        dist = np.sqrt((round(p1[0]) - round(p2[0])) ** 2 + (round(p1[1]) - round(p2[1])) ** 2)
        return round(dist)

    def arrive_goal(self, p1: List[int], p2: List[int], dist):
        if self.get_distance(p1, p2) <= dist: # self.speed * 1.5
            return True
        else:
            return False

    def all_passenger_arrive(self):
        return np.all(np.array(self.passen_flag_list) == 1)

    def get_relative_pos(self, aircraft_id, pos) -> List:
        _init_points = self.initial_points[aircraft_id]
        pos_new = [pos[0] - _init_points[0], pos[1] - _init_points[1]]
        return pos_new

    def get_relative_gridpos(self, aircraft_id, pos_idx) -> List:
        _init_points = self.initial_points[aircraft_id]
        _init_points_x, _init_points_y = _init_points[0]//int(self.speed), _init_points[1]//int(self.speed)
        pos_new_idx = [pos_idx[1] - _init_points_y, pos_idx[0] - _init_points_x]  #地理坐标系 (m, n) -> 矩阵坐标 (n, m)
        return pos_new_idx

    def get_scaled_snir(self, scale, noise_grid=None):  # 获取每个大格的均值，形成新的snir矩阵
        _x_max, _y_max = int(self.side_length // self.resolution), int(
            self.side_length // self.resolution)  # 每个小格的边长是resolution，长和宽分别有多少格小格
        scale_grid_num = int(scale / self.resolution)  # scale_grid_num=一个大格里包含多少个小格。（大格的边长scale可以是速度，需要是resolution的倍数）
        scaled_x_max, scaled_y_max = int(math.ceil(self.side_length / scale)), int(
            math.ceil(self.side_length / scale))  # 长和宽总分别有多少大格。（用总的边长除以大格的边长scale）
        new_grid_z = np.zeros((scaled_x_max, scaled_y_max))  # (30*30)
        if noise_grid is None:
            grid_map = self.grid_z.copy() # 使用原始grid map
        else:
            grid_map = noise_grid.copy() # 使用加过噪声的grid map
        # 生成大格的snir矩阵
        for x in range(0, _x_max, scale_grid_num):
            for y in range(0, _y_max, scale_grid_num):
                snir = []
                for k in range(x, x + scale_grid_num):
                    for l in range(y, y + scale_grid_num):
                        if k < _x_max and l < _y_max:
                            snir.append(grid_map[k, l])
                mean_snir = np.nanmean(snir)
                new_grid_z[int(x // scale_grid_num), int(y // scale_grid_num)] = mean_snir

        return new_grid_z

    def get_around_snir(self, x, y, dim=3): # 提取3*3的snir的矩阵
        _x_max, _y_max = self.scaled_snir_grid.shape
        snir_now = self.scaled_snir_grid[x, y]
        around_snir_matrix = []
        for i in range(x - dim//2, x + dim//2+1):
            for j in range(y - dim//2, y + dim//2+1):
                if 0 <= i < _x_max and 0 <= j < _y_max:
                    around_snir_matrix.append(self.scaled_snir_grid[i, j])
                else:
                    around_snir_matrix.append(snir_now)
        return np.array(around_snir_matrix).reshape(dim, dim)

    def get_around_uncertainty(self,agent_id, x, y, dim=3): # 提取3*3的uncertainty矩阵 ,agent_id : ["drone_1"]
        _x_max, _y_max = self.uncertainty_matrix.shape
        uncertainty_now = self.uncertainty_agent[agent_id][x, y]
        around_uncertainty_matrix = []
        for i in range(x - dim//2, x + dim//2+1):
            for j in range(y - dim//2, y + dim//2+1):
                if 0 <= i < _x_max and 0 <= j < _y_max:
                    around_uncertainty_matrix.append(self.uncertainty_agent[agent_id][i, j])
                else:
                    around_uncertainty_matrix.append(uncertainty_now)
        return np.array(around_uncertainty_matrix).reshape(dim, dim)

    # self.get_around_target(ac_grid_idx=(x_scale, y_scale))

    def get_around_target(self, ac_pos, target_pos, dim=3): # 提取3*3的uncertainty矩阵
        _x_max, _y_max = self.uncertainty_matrix.shape
        x_ac, y_ac = ac_pos[0], ac_pos[1]
        # uncertainty_now = self.uncertainty_matrix[x, y]
        around_target_matrix = []
        for i in range(x_ac - dim//2, x_ac + dim//2+1):
            for j in range(y_ac - dim//2, y_ac + dim//2+1):
                if 0 <= i < _x_max and 0 <= j < _y_max:
                    if (i, j) in target_pos:
                        around_target_matrix.append(1)
                    else:
                        around_target_matrix.append(0)
                else:
                    around_target_matrix.append(0)
        return np.array(around_target_matrix).reshape(dim, dim)

    def get_noise_grid(self, snir_ori, mean=-0.5, std_dev=2, noi_num=5):
        rows, cols = snir_ori.shape
        noise_z = np.random.normal(mean, 2, size=(noi_num, int(rows), int(cols)))# 创建基础噪声数组
        special_noise = np.random.normal(mean, 1, size=(noi_num, int(rows), int(cols)))# 一次性生成所有特殊区域的噪声

        # 特殊区域噪声
        mask = np.zeros_like(snir_ori, dtype=bool)
        mask[625:, :645] = True
        mask[:205, 350:700] = True
        mask[:550, 1000:] = True
        mask[900:, 1020:] = True

        # 应用特殊噪声到指定区域
        noise_z[:,mask] = special_noise[:,mask]

        output = noise_z + snir_ori
        return output

    # Wrapper
    def state_wrapper(self, state, forbid_pos, infos, dones):
        """自定义 state 的处理, 只找出与 aircraft 通信范围内的 vehicle
        """
        processed_local_attr = {}

        aircraft = state['aircraft']
        grid = state['grid']["100"]
        _step = int(infos[list(infos.keys())[0]]['step_time'])

        ###Local Attributes ###
        for ac_idx, (aircraft_id, aircraft_info) in enumerate(aircraft.items()):
            aircraft_pos = aircraft_info["position"]
            # action = actions[aircraft_id][-1]
            aircraft_x, aircraft_y, aircraft_h = aircraft_pos[0], aircraft_pos[1], aircraft_pos[2]
            scaled_grid_len = self.speed
            x_scale, y_scale = aircraft_x // scaled_grid_len, aircraft_y // scaled_grid_len
            # aircraft_pos_new = self.get_relative_pos(aircraft_id, aircraft_pos)
            aircraft_posidx_new = self.get_relative_gridpos(aircraft_id, (x_scale, y_scale))

            # Map attributes: snir
            scaled_x_max, scaled_y_max = self.scaled_snir_grid.shape
            x_scale = np.clip(x_scale, 0, scaled_x_max - 1)
            y_scale = np.clip(y_scale, 0, scaled_y_max - 1)

            # SINR attributes: around static sinr + historical complete sinr
            snir_value = self.scaled_snir_grid[int(y_scale), int(x_scale)]# 地理坐标系 (m, n) -> 矩阵坐标 (n, m)
            around_snir_matrix = self.get_around_snir(int(y_scale), int(x_scale), dim=5)  # local sinr with high resolution

            # AC attributes:
            if not dones.get(aircraft_id, False):
                self.ac_history_pos[aircraft_id].append(aircraft_pos[:2])  # 维护ac的轨迹

            ac_state = aircraft_posidx_new + [self.ac_seat_flag[aircraft_id]]
            self._pos_set[aircraft_id].append(ac_state)  # ac时序
            position_set = np.array(self._pos_set[aircraft_id]).reshape(1, -1)

            # Uncertainty matrix
            around_uncertainty_matrix = self.get_around_uncertainty(aircraft_id, int(y_scale), int(x_scale),dim=5)

            processed_local_attr[aircraft_id] = {
                    "ac_attr": position_set.copy()/70,
                    "snir_attr": around_snir_matrix.copy() / 28,
                    "uncertainty_attr": around_uncertainty_matrix.copy() / 500,
            }
            # Passenger attributes
            passen_mask = self.passen_mask[_step].copy()
            passen_num = np.sum(passen_mask == 0)
            passen_target_list = []  # 当前目标点的列表
            for i in range(int(passen_num)):
                on_ac_flag = self.padded_passen_attr[i, -2]  # 是否在飞行器上, 在几号飞行器上
                is_served_flag = self.padded_passen_attr[i, -1]  # 是否被服务过
                if not on_ac_flag and not is_served_flag:  # 乘客在起点
                    self.padded_passen_attr[i, int(4+ac_idx)] = self.get_distance(self.goal_seq[i][0],
                                                                      [aircraft_x, aircraft_y])  # 乘客与飞行器ac_idx的距离

                    self.padded_passen_attr[i, 5] = 0  # 乘客与起点的距离
                    self.padded_passen_attr[i, 6] = self.get_distance(self.goal_seq[i][0],
                                                                      self.goal_seq[i][1])  # 乘客与终点的距离
                    passen_target_list.append((self.goal_seq[i][0][1] // scaled_grid_len,
                                               self.goal_seq[i][0][0] // scaled_grid_len))  # 乘客在起点，则目标点加入乘客起点
                elif on_ac_flag and not is_served_flag:  # 乘客在飞机上
                    if on_ac_flag == int(ac_idx+1): # 乘客在ac_idx号飞行器上
                        self.padded_passen_attr[i, int(4+ac_idx)] = 0  # 乘客与飞行器的距离
                    else: # 该乘客对于别的飞行器的距离没有意义
                        self.padded_passen_attr[i, int(4 + ac_idx)] = -1
                    self.padded_passen_attr[i, 5] = -1  # 乘客与起点的距离
                    self.padded_passen_attr[i, 6] = self.get_distance([aircraft_x, aircraft_y],
                                                                      self.goal_seq[i][1])  # 乘客与终点的距离
                    passen_target_list.append((self.goal_seq[i][1][1] // scaled_grid_len,
                                               self.goal_seq[i][1][0] // scaled_grid_len))  # 乘客在飞机上，则目标点加入乘客终点
                else:  # 乘客在终点 is_served_flag == 1
                    self.padded_passen_attr[i, int(4+ac_idx)] = -1  # 乘客与飞行器的距离
                    self.padded_passen_attr[i, 5] = -1  # 乘客与起点的距离
                    self.padded_passen_attr[i, 6] = 0  # 乘客与终点的距离

            passen_attr = self.padded_passen_attr.copy()
            passen_attr[passen_mask == 1] = 0

        ###Global attributes###: complete sinr, comlete uncertainty, passenger
        # Complete sinr
        random_idx_0 = random.choice(range(self.noi_sinr_num))  # 从3个随机地图中选择一个
        complete_snir = self.noise_coarse_grid[random_idx_0]  # sample一个地图，即historical数据  # complete sinr with low resolution


        # complte uncertainty
        complete_uncertainty = self.uncertainty_matrix.copy()

        processed_global_attr ={
            "passen_attr": passen_attr/11000,
            "passen_mask": passen_mask.reshape(-1),
            "complete_snir": complete_snir / 28,  # complete sinr with low resolution
            "complete_uncertainty": complete_uncertainty/500
        }

        return processed_local_attr, processed_global_attr

    def reward_wrapper(self, states, infos, done, actions) -> Tuple[dict, dict, dict, dict]:
        """自定义 reward 的计算，返回 (rewards_dict, dones_dict, opsite_actions_dict, illegal_states_dict)
        illegal_states_dict: 记录每个飞机在本步是否仍然处于不合法状态（越界或SNIR过低）
        """
        total_reward = 0  # 汇总所有飞机的本步奖励
        time_done = done
        rewards_dict, dones_dict, opsite_actions_dict, illegal_states_dict = {}, {}, {}, {}
        # 构建action到key的映射
        action_to_key = {v: k for k, v in self.air_actions.items()}
        aircraft = states['aircraft']
        grid = states['grid']["100"]
        _step = int(infos[list(infos.keys())[0]]['step_time'])
        passen_mask = self.passen_mask[_step]
        passen_num = np.sum(passen_mask == 0)

        for ac_idx, (aircraft_id, aircraft_info) in enumerate(aircraft.items()):
            ac_reward = 0  # 仅记录该飞机的增量奖励
            ac_done=False
            aircraft_pos = aircraft_info["position"]
            action = actions[aircraft_id]  # (speed, heading)
            _x, _y, _h = aircraft_pos[0], aircraft_pos[1], aircraft_pos[2]
            scaled_grid_len = self.speed  # 使用固定的速度值作为scaled的边长
            scaled_x_max, scaled_y_max = self.scaled_snir_grid.shape
            x_scale, y_scale = int(_x // scaled_grid_len), int(_y // scaled_grid_len)
            x_scale = np.clip(x_scale, 0, scaled_x_max - 1)
            y_scale = np.clip(y_scale, 0, scaled_y_max - 1)

            step_reward = -1  # 每步惩罚
            ac_reward += step_reward

            # 惩罚ac飞出边界，执行相反方向的动作而不是停止
            out_of_bound = False
            if _x < 0 or _x > self.x_max:
                bound_reward = -10
                ac_reward += bound_reward
                out_of_bound = True
            
            if _y < 0 or _y > self.y_max:
                bound_reward = -10
                ac_reward += bound_reward
                out_of_bound = True
            
            # 惩罚ac飞到snir较低的区域
            penalty_param = 0.1
            # 选择随机的noise_scaled_grid
            random_idx_1 = random.choice(range(self.noi_sinr_num)) # 从3个随机地图中选择一个
            snir_value = self.noise_scaled_grid[random_idx_1][y_scale, x_scale]# 地理坐标系 (m, n) -> 矩阵坐标 (n, m)

            # 检查SNIR是否低于阈值
            low_snir = False
            if snir_value < self.snir_min:
                snir_penalty = -10
                ac_reward += snir_penalty
                low_snir = True
            
            # 如果飞出边界或SNIR过低，记录需要执行的相反方向动作
            if out_of_bound or low_snir:
                current_action_key = action_to_key.get(action, 0)  # 获取当前动作对应的key
                opsite_action_tuple = self.opsite_actions.get(current_action_key, self.air_actions[0])  # 获取相反方向动作
                opsite_actions_dict[aircraft_id] = opsite_action_tuple
                illegal_states_dict[aircraft_id] = True  # 标记该飞机处于不合法状态
            else:
                opsite_actions_dict[aircraft_id] = None
                illegal_states_dict[aircraft_id] = False  # 标记该飞机处于合法状态

            # 只有飞机没有飞出边界且SNIR合格时才更新uncertainty和计算探索奖励
            # 如果飞出边界或SNIR过低，会执行反向动作，在反向动作后再更新uncertainty
            if not out_of_bound and not low_snir:
                # 重复飞行有惩罚，探索新区域有奖励
                # uncertainty matrix 地理坐标系 (m, n) -> 矩阵坐标 (n, m)
                self.uncertainty_matrix[y_scale, x_scale] += 1
                self.uncertainty_agent[aircraft_id][y_scale, x_scale] += 1

                if self.uncertainty_agent[aircraft_id][y_scale, x_scale] - 1 == 0:
                    new_area_reward = 0.5
                else: # 重复区域的惩罚
                    repeat_num = self.uncertainty_agent[aircraft_id][y_scale, x_scale] - 1
                    new_area_reward =  - penalty_param * repeat_num # -math.exp(repeat_num / 20) + 1

                ac_reward += new_area_reward

            # 记录当前位置用于下一步
            current_pos = [_x, _y]
            
            # 到达乘客目标点，且完成一次接送
            # 乘客在等车时： on_ac_flag = 0, is_served_flag = 0
            # 乘客在飞机上时： on_ac_flag = 1, is_served_flag = 0
            # 乘客到达终点时： on_ac_flag = 0, is_served_flag = 1
            ac_seat_flag = self.ac_seat_flag[aircraft_id] # 该飞机的可用座位数
            for passen_idx, goal_points in enumerate(self.goal_seq[:int(passen_num)]):
                on_ac_flag = self.padded_passen_attr[passen_idx, -2]
                is_served_flag = self.padded_passen_attr[passen_idx, -1]
                
                # ac到达乘客起点，该乘客没有在飞机上，该乘客没有结束服务, 且ac有空位
                if self.arrive_goal([_x, _y], goal_points[0], dist=self.speed*3) and not on_ac_flag and not is_served_flag and ac_seat_flag > 0:
                    start_reward = 50
                    ac_reward += start_reward
                    on_ac_flag = int(ac_idx+1)
                    ac_seat_flag -= 1  # ac座位数量-1
                    self.ac_history_pos[aircraft_id].append(goal_points[0])
                    self.progress_flag = True
                    
                # ac_idx号飞机到达乘客终点，且该ac正载着该乘客
                if self.arrive_goal([_x, _y], goal_points[1], dist=self.speed*3) and on_ac_flag == int(ac_idx+1):
                    end_reward = 100
                    ac_reward += end_reward
                    on_ac_flag = 0
                    ac_seat_flag += 1  # ac释放一个空位
                    is_served_flag = 1
                    self.ac_history_pos[aircraft_id].append(goal_points[1])
                    self.progress_flag = True

                self.padded_passen_attr[passen_idx, -2] = on_ac_flag
                self.padded_passen_attr[passen_idx, -1] = is_served_flag
            
            self.ac_seat_flag[aircraft_id] = ac_seat_flag # 更新飞机的座位数量

            total_reward += ac_reward
            rewards_dict[aircraft_id] = ac_reward
            ac_done = ac_done or time_done
            dones_dict[aircraft_id] = ac_done
        
        # 检查是否全部服务完成 / 是否长期无进展
        # 如果所有乘客已服务完成，游戏结束
        all_passen_serve = self.padded_passen_attr[:, -1]

        if np.all(all_passen_serve == 1):
            # 全部完成的时间效率奖励：越早完成，奖励越高
            print(f'step {_step}: all passengers have been served!')
            completion_bonus = max(10, 50 * (1 - _step / self.total_step))
            for _ac_id in rewards_dict: 
                rewards_dict[_ac_id] += completion_bonus
            for _ac_id in dones_dict: 
                dones_dict[_ac_id] = True   # dones_dict全都置为True   

        # 设置只要reward为正都算进展
        if total_reward >= -0.5:
            self.progress_flag = True

        # 检查是否有进展
        if self.progress_flag:
            self.no_progress_steps = 0
        else:
            self.no_progress_steps += 1
        self.progress_flag = False

        # 惩罚1000以后一直未有进展
        if self.no_progress_steps >= 100 and _step > 500:
            for _ac_id in rewards_dict: rewards_dict[_ac_id] -= 50
            for _ac_id in dones_dict: dones_dict[_ac_id] = True   # dones_dict全都置为True   

        return rewards_dict, dones_dict, opsite_actions_dict, illegal_states_dict

    def reset(self, seed=1) -> Tuple[Any, Dict[str, Any]]:
        """reset 时初始化 (1) 静态信息; (2) 动态信息
        """
        state = self.env.reset()

        self.side_length = min(state['grid']['100'].x_max - state['grid']['100'].x_min, state['grid']['100'].y_max - state['grid']['100'].y_min)

        self.x_max = self.side_length  # side_length = min(x_max - x_min, y_max - y_min)
        self.y_max = self.side_length # 11130 self.side_length
        self.re_step_count = 0
        self.resolution = state['grid']['100'].resolution

        self.grid_z = state['grid']['100'].grid_z # (1187, 1114)
        self.grid_z[np.isnan(self.grid_z)] = np.nanmin(self.grid_z)

        # 以self.grid_z为基准生成的
        self.scaled_snir_grid = self.get_scaled_snir(self.speed) # 生成以speed为一个格子边长的original map,边长需为resolution的倍数 (35,35)

        # 生成5组包含区域噪声的sinr map
        # self.noi_sinr_num = 5
        self.noise_grid_z = self.get_noise_grid(self.grid_z, noi_num=self.noi_sinr_num)  # 生成5组包含区域噪声的sinr map
        for i in range(self.noi_sinr_num):
            self.noise_scaled_grid.append(self.get_scaled_snir(self.speed, noise_grid=self.noise_grid_z[i])) # 以speed为一个格子边长，生成fined map

        for i in range(self.noi_sinr_num):
            self.noise_coarse_grid.append(self.get_scaled_snir(self.speed*1.5, noise_grid=self.noise_grid_z[i])) # 以speed*1.5为一个格子边长，生成coarse map


        self.ac_history_pos = {
            _ac_id: list()
            for _ac_id in self.agent_id
        }  # 初始化 aircraft 的历史轨迹, 用于绘图

        self.ac_seat_flag = {
            _ac_id:2
            for _ac_id in self.agent_id
        }  # 初始化飞机座位数量

        # 初始化乘客信息
        # 乘客信息矩阵，第1，2列为乘客起点相对飞行器的坐标，第3，4列为乘客终点相对飞行器的坐标，第5列为乘客与飞行器的距离，第6列为乘客与起点的距离，第7列为乘客与终点的距离，第8列为乘客是否在飞行器上，第9列为乘客是否被服务过
        for s in range(self.max_passen_num):
            # self.padded_passen_attr[s, :2] = self.get_relative_pos("drone_1", self.goal_seq[s][0])  # 初始化乘客的起点
            # self.padded_passen_attr[s, 2:4] = self.get_relative_pos("drone_1", self.goal_seq[s][1])  # 初始化乘客的终点
            start_x_idx, start_y_idx = self.goal_seq[s][0][0]//self.speed, self.goal_seq[s][0][1]//self.speed
            end_x_idx, end_y_idx = self.goal_seq[s][1][0]//self.speed, self.goal_seq[s][1][1]//self.speed
            self.padded_passen_attr[s, :2] = self.get_relative_gridpos("drone_1", (start_x_idx, start_y_idx))  # 初始化乘客的起点
            self.padded_passen_attr[s, 2:4] = self.get_relative_gridpos("drone_1", (end_x_idx, end_y_idx))  # 初始化乘客的终点

            self.padded_passen_attr[s, -2] = 0  # 初始化用户是否在飞行器上，在哪个飞行器上(0:不在，1: drone_1, 2:drone_2)
            self.padded_passen_attr[s, -1] = 0  # 初始化用户被服务的状态：0未被服务，1已被服务

        # 初始化uncertainty matrix 以飞机一步飞行的格子数为一个大格，建立matrix
        # _x_length, _y_length = self.grid_z.shape
        _x_length, _y_length = self.x_max // self.resolution, self.y_max // self.resolution
        grid_length = int(self.speed / self.resolution)  # 一个大格包含的格子数
        self.uncertainty_x_max = math.ceil(_x_length / grid_length)  # 计算x方向大格子数
        self.uncertainty_y_max = math.ceil(_y_length / grid_length)  # 计算y方向大格子数
        self.uncertainty_matrix = np.zeros((self.uncertainty_x_max, self.uncertainty_y_max))

        self.uncertainty_agent = {
            _ac_id:np.zeros((self.uncertainty_x_max, self.uncertainty_y_max))
            for _ac_id in self.agent_id
        }

        self.no_progress_steps = 0
        self.progress_flag = False # 任意的aircraft是否有进展

        # 初始化连续回退计数器
        self.consecutive_reverse_count = {_ac_id: 0 for _ac_id in self.agent_id}
        
        # 初始化最后合法状态坐标
        self.last_legal_pos = {_ac_id: None for _ac_id in self.agent_id}

        time_info = {_ac_id: {'step_time': 0} for _ac_id in self.agent_id}

        processed_local_attr, processed_global_attr = self.state_wrapper(state=state, forbid_pos=None, dones={_ac_id: False for _ac_id in self.agent_id}, infos=time_info)

        return processed_local_attr, processed_global_attr, time_info

    def _apply_reverse_actions(self, opsite_actions_dict):
        # 如果有飞机飞出边界或SNIR不合格，执行相反方向的动作
        if not any(v is not None for v in opsite_actions_dict.values()):
            # 没有任何飞机需要回退，重置所有飞机的回退计数器
            for ac_id in self.agent_id:
                self.consecutive_reverse_count[ac_id] = 0
            return None, None, None, None

        reverse_actions = {ac_id: action for ac_id, action in opsite_actions_dict.items() if action is not None}
        if not reverse_actions:
            return None, None, None, None

        # 为所有drone提供完整的action：飞出边界的drone执行反向动作，其他drone停在原地
        full_reverse_actions = {}
        for ac_id in self.agent_id:
            if ac_id in reverse_actions:
                # 无条件执行反向动作，不检查done状态
                # 因为done状态是在reward_wrapper中因违反约束而设置的，我们需要先尝试回退
                full_reverse_actions[ac_id] = reverse_actions[ac_id]
            else:
                # 未飞出边界的drone：停在原地（speed=0, heading无所谓）
                full_reverse_actions[ac_id] = (0, 0)

        states, rewards, truncated, done, infos = super().step(full_reverse_actions)  # 执行反向动作
        print(f"[ROLLBACK] step={int(infos[self.agent_id[0]]['step_time'])} reverse_actions={reverse_actions}")
        infos = {_ac_id: infos for _ac_id in self.agent_id}
        # 为reward_wrapper提供完整的action信息
        # 重新处理reward和state
        new_rewards, new_dones, _, illegal_states_after = self.reward_wrapper(states=states, infos=infos, done=done, actions=full_reverse_actions)
        processed_local_attr, processed_global_attr = self.state_wrapper(state=states, forbid_pos=None, infos=infos, dones=new_dones)

        # 根据回退后的状态更新连续回退计数器
        for ac_id in self.agent_id:
            if ac_id in reverse_actions:
                if illegal_states_after[ac_id]:
                    # 回退后仍然不合法，递增计数器
                    self.consecutive_reverse_count[ac_id] += 1
                    # 检查是否超过最大连续回退次数
                    if self.consecutive_reverse_count[ac_id] > self.max_consecutive_reverse:
                        # 超过限制，强制结束该飞机的episode并给予严厉惩罚
                        new_rewards[ac_id] -= 100
                        new_dones[ac_id] = True
                else:
                    # 回退后恢复正常，重置计数器
                    self.consecutive_reverse_count[ac_id] = 0
            else:
                # 正常飞行的飞机，重置其回退计数器
                self.consecutive_reverse_count[ac_id] = 0

        return new_rewards, new_dones, processed_local_attr, processed_global_attr

    def step(self, actions: Dict[str, int]) -> Tuple[Any, SupportsFloat, bool, bool, Dict[str, Any]]:
        # {"d1":1, "d2": 2} --> {"d1":(5,1), "d2":(5,2)}
        new_actions = {}
        for key, value in actions.items():
            new_actions[key] = self.air_actions[value]

        states, rewards, truncated, done, infos = super().step(new_actions)
        infos = {_ac_id: infos for _ac_id in self.agent_id}

        new_rewards, new_dones, opsite_actions_dict, illegal_states_dict = self.reward_wrapper(states=states, infos=infos, done=done,actions=new_actions)  # 处理 reward
        processed_local_attr, processed_global_attr= self.state_wrapper(state=states, forbid_pos=None, infos=infos, dones=new_dones)  # 处理 state

        rollback_result = self._apply_reverse_actions(opsite_actions_dict)
        if rollback_result[0] is not None:
            new_rewards, new_dones, processed_local_attr, processed_global_attr = rollback_result

        if any(new_dones.values()):
            for _id, _val in new_dones.items():
                new_dones[_id] = True
            self.actru_trajectory = self.ac_history_pos.copy()

        # Writer
        if self.filepath is not None:
            self.rewards_writer.append(float(sum(new_rewards.values())))
            if any(new_dones.values()):
                ep_rew = sum(self.rewards_writer)
                ep_len = len(self.rewards_writer)
                ep_info = {"r": round(ep_rew, 6), "l": ep_len, "t": round(time.time() - self.t_start, 6)}
                self.results_writer.write_row(ep_info)
                self.rewards_writer = list()

        return processed_local_attr, processed_global_attr, new_rewards, new_dones, infos

    def close(self) -> None:
        return super().close()
