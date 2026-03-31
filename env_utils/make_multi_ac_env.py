from typing import List, Dict
from env_utils.aircraft_snir_env import ACSNIREnvironment
from env_utils.ac_multi_wrapper import ACMultiWrapper
from env_utils.pz_env import ACEnvironmentPZ

from torchrl.envs import (
    ParallelEnv,
    TransformedEnv,
    RewardSum,
    VecNorm,
    PettingZooWrapper
)
# from env_utils.torchrl_pz_wrapper import PettingZooWrapper # 对原始的 torchrl 的 wrapper 进行了修改


def make_multi_envs(
        ac_ids:List[str],
        sumo_cfg:str,
        net_file:str,
        num_seconds:int,
        use_gui:bool,
        action_space:Dict[str, int],
        passenger_info,
        aircraft_inits:Dict[str, Dict],
        radio_map_files:Dict[str, str],
        snir_min:int,
        log_file:str,
        min_safe_ac_distance: float = 300.0,
        reach_dist_multiplier: float = 3.0,
        device:str='cpu',
    ):
    ac_env = ACSNIREnvironment(
        # **output_files,
        sumo_cfg=sumo_cfg,
        net_file=net_file,
        aircraft_inits=aircraft_inits,
        radio_map_files=radio_map_files,
        num_seconds=num_seconds,
        ac_ids=ac_ids,
        use_gui=use_gui,
    )
    ac_env = ACMultiWrapper(
        ac_env,
        aircraft_inits=aircraft_inits,
        passenger_info=passenger_info,
        snir_min=snir_min,
        filepath=log_file,
        min_safe_ac_distance=min_safe_ac_distance,
        reach_dist_multiplier=reach_dist_multiplier,
    )
    
    # Detect actual grid sizes by doing a single reset
    _, processed_global_obs, _ = ac_env.reset()
    actual_snir_size = processed_global_obs["complete_snir"].shape[0]
    actual_uncertainty_size = processed_global_obs["complete_uncertainty"].shape[0]
    
    # Create PZ environment with correct grid sizes
    ac_env = ACEnvironmentPZ(ac_env, action_space, 
                            snir_size=actual_snir_size, 
                            uncertainty_size=actual_uncertainty_size)
    ac_env = PettingZooWrapper(
        ac_env,
        group_map={'agents':ac_ids}, # agent 可以分类, 例如不同动作空间大小
        categorical_actions=False,
        use_mask=False, # 智能体数量动态变化, 手动将 obs 和 reward 设置为 0
        device=device,
        done_on_any=False # 所有都结束才结束
    )
    ac_env = TransformedEnv(ac_env)
    ac_env.append_transform(RewardSum(in_keys=[ac_env.reward_key]))
    ac_env.append_transform(VecNorm(in_keys=[ac_env.reward_key]))

    return ac_env

def make_parallel_env(
        num_envs:int,
        ac_ids:List[str],
        sumo_cfg:str, net_file:str,
        num_seconds:int, use_gui:bool,
        action_space:Dict[str, int],
        passenger_info:Dict[str, Dict],
        aircraft_inits:Dict[str, Dict],
        radio_map_files:Dict[str, str],
        snir_min:int,
        log_file:str,
        min_safe_ac_distance: float = 300.0,
        reach_dist_multiplier: float = 3.0,
        device:str='cpu'
    ):
    env = ParallelEnv(
        num_workers=num_envs,
        create_env_fn=make_multi_envs,
        create_env_kwargs=[{
            "ac_ids": ac_ids,
            "sumo_cfg": sumo_cfg,
            "net_file": net_file,
            "num_seconds": num_seconds,
            "use_gui": use_gui,
            "action_space": action_space,
            "passenger_info":passenger_info,
            "aircraft_inits":aircraft_inits,
            "radio_map_files":radio_map_files,
            "snir_min":snir_min,
            "min_safe_ac_distance": min_safe_ac_distance,
            "reach_dist_multiplier": reach_dist_multiplier,
            "log_file": log_file+f'/{i}',
            "device": device,
        }
        for i in range(num_envs)]
    )

    return env