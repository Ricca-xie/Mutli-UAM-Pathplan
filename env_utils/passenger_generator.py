"""
乘客信息生成器：生成泊松分布的乘客出现时间和圆形区域内的随机位置
"""
import numpy as np
from typing import List, Dict, Tuple


def generate_poisson_passengers(
    passenger_config: List[Dict], 
    total_steps: int, 
    speed: int
) -> Tuple[Dict, int]:
    """生成泊松分布的乘客出现时间和圆形区域内的随机位置
    
    Args:
        passenger_config: 乘客配置列表，每个元素为：
            {
                "start_center": (x, y),  # 起点圆心坐标
                "end_center": (x, y),    # 终点圆心坐标
                "radius_multiplier": 3,  # 半径为 radius_multiplier * speed
                "arrival_mean": 10,      # 泊松分布的mean
            }
        total_steps: 总步数
        speed: 飞机速度
    
    Returns:
        (passenger_step_dict, max_passenger_num) 其中：
        - passenger_step_dict: {"step_X": [[(start_x, start_y), (end_x, end_y)], ...], ...}
        - max_passenger_num: 最大乘客数
    """
    passenger_step_dict = {}
    arrival_times = []
    
    # 为每个乘客生成泊松分布的到达时间
    for passenger in passenger_config:
        arrival_mean = passenger.get("arrival_mean", 0)
        # 从泊松分布生成到达时间
        arrival_time = int(np.random.poisson(arrival_mean))
        # 确保在有效范围内 [0, arrival_mean + 10]
        arrival_time = np.clip(arrival_time, 0, int(arrival_mean+ 10))
        arrival_time = min(arrival_time, total_steps - 1)  # 确保不超过总步数
        arrival_times.append(arrival_time)
    
    # 为每个乘客生成圆形区域内的起点和终点
    for idx, passenger in enumerate(passenger_config):
        start_center = passenger["start_center"]
        end_center = passenger["end_center"]
        radius = passenger.get("radius_multiplier", 3) * speed
        
        # 生成起点：以start_center为圆心的圆形区域内的随机点
        angle_start = np.random.uniform(0, 2 * np.pi)
        r_start = np.random.uniform(0, radius)
        start_x = start_center[0] + r_start * np.cos(angle_start)
        start_y = start_center[1] + r_start * np.sin(angle_start)
        start_pos = (int(start_x), int(start_y))
        
        # 生成终点：以end_center为圆心的圆形区域内的随机点
        angle_end = np.random.uniform(0, 2 * np.pi)
        r_end = np.random.uniform(0, radius)
        end_x = end_center[0] + r_end * np.cos(angle_end)
        end_y = end_center[1] + r_end * np.sin(angle_end)
        end_pos = (int(end_x), int(end_y))
        
        step_key = f"step_{arrival_times[idx]}"
        if step_key not in passenger_step_dict:
            passenger_step_dict[step_key] = []
        passenger_step_dict[step_key].append([start_pos, end_pos])
    
    max_passenger_num = len(passenger_config)
    return passenger_step_dict, max_passenger_num

if __name__ == "__main__":
    # 测试代码
    passenger_config = [
        {
            "start_center": (13500, 8563),
            "end_center": (8894, 7055),
            "radius_multiplier": 3,
            "arrival_mean": 0
        },
        {
            "start_center": (3400, 5720),
            "end_center": (5500, 9600),
            "radius_multiplier": 3,
            "arrival_mean": 10
        }
    ]
    total_steps = 500
    speed = 300

    # 生成4组乘客
    for _ in range(4):
        passenger_dict, max_num = generate_poisson_passengers(
            passenger_config, total_steps, speed)
        print("Generated Passenger Dictionary:")
        for step, passengers in passenger_dict.items():
            print(f"  {step}: {passengers}")
        print(f"Max Passenger Num: {max_num}\n")
    

