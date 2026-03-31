import gymnasium as gym
import functools

from typing import Dict

import numpy as np
from pettingzoo import ParallelEnv


class ACEnvironmentPZ(ParallelEnv):
    def __init__(self, env, action_space, snir_size=None, uncertainty_size=None, env_name=None):
        super().__init__()
        self.env = env  # ACMultiWrapper
        
        # agent id == ac_ids
        self.possible_agents = self.env.agent_id
        self.agents = self.possible_agents.copy()
        
        # 在init时提前计算最大乘客数（reset后会获得精确值，但这里用于定义observation space）
        passenger_config = self.env.passenger_info.get("passenger_config", [])
        initial_passengers = passenger_config[:2]  # 前两个为初始乘客
        queue_passengers = passenger_config[2:]     # 剩余为队列乘客
        self.passen_num = len(initial_passengers) + len(queue_passengers)  # 2 + queue_size

        # spaces
        action_space_size = list(action_space.values())[0]
        self.action_spaces = {
            _ac_id: gym.spaces.Discrete(action_space_size)
            for _ac_id in self.env.agent_id
        }
        
        # Use provided grid sizes or defaults
        if snir_size is None:
            snir_size = 50
        if uncertainty_size is None:
            uncertainty_size = 75
            
        self.snir_size = snir_size
        self.uncertainty_size = uncertainty_size
        
        # Initialize observation spaces with correct sizes
        self.observation_spaces = {
            _ac_id:gym.spaces.Dict({
                "agent_id":gym.spaces.Box(low=0, high=len(self.agents)),
                "local_ac_attr":gym.spaces.Box(low=np.zeros((1,9)), high=np.ones((1,9)), shape=(1,9)),
                "local_other_ac_attr":gym.spaces.Box(low=np.zeros((len(self.agents)-1,9)), high=np.ones((len(self.agents)-1,9)), shape=(len(self.agents)-1,9)),
                "local_snir_attr":gym.spaces.Box(low=np.zeros((5,5)), high=np.ones((5,5)), shape=(5,5)),
                "local_uncertainty_attr":gym.spaces.Box(low=np.zeros((5,5)), high=np.ones((5,5)), shape=(5,5)),
                "global_passen_attr":gym.spaces.Box(low=np.zeros((self.passen_num,len(self.agents)+8)), 
                                                    high=np.ones((self.passen_num,len(self.agents)+8)), shape=(self.passen_num,len(self.agents)+8)),
                "global_passen_mask":gym.spaces.Box(low=0, high=1, shape=(self.passen_num,), dtype=np.int32),
                "global_complete_snir":gym.spaces.Box(low=np.zeros((snir_size,snir_size)), high=np.ones((snir_size,snir_size)), shape=(snir_size,snir_size)),
                "global_complete_uncertainty":gym.spaces.Box(low=np.zeros((uncertainty_size,uncertainty_size)), high=np.ones((uncertainty_size,uncertainty_size)), shape=(uncertainty_size,uncertainty_size)),
            })
            for _ac_id in self.env.agent_id
        }

    @functools.lru_cache(maxsize=None)
    def observation_space(self, agent):
        """Return the observation space for the agent.
        """
        return self.observation_spaces[agent]

    @functools.lru_cache(maxsize=None)
    def action_space(self, agent):
        """Return the action space for the agent.
        """
        return self.action_spaces[agent]

    @property
    def actru_trajectory(self):
        """Return trajectory for the agent.
        """
        return self.env.actru_trajectory
    
    @property
    def grid_z(self):
        return self.env.grid_z
    
    @property
    def goal_seq(self):
        return self.env.goal_seq
    
    def close(self):
        """Close the environment and stop the SUMO simulation.
        """
        self.env.close()

    def reset(self, seed=None, options=None):
        """Reset the environment
        """
        processed_local_obs, processed_global_obs, infos = self.env.reset()
        self.x_min = self.env.x_min
        self.y_min = self.env.y_min
        self.x_max = self.env.x_max
        self.y_max = self.env.y_max
        self.resolution = self.env.resolution
        self.agents = self.possible_agents[:]
        self.num_moves = 0

        observations = {
            _ac_id:{
                'agent_id': _ac_index,
                'local_ac_attr': processed_local_obs[_ac_id]["ac_attr"],
                'local_snir_attr': processed_local_obs[_ac_id]["snir_attr"],
                'local_uncertainty_attr': processed_local_obs[_ac_id]["uncertainty_attr"],
                'global_passen_attr': processed_global_obs["passen_attr"],
                'global_passen_mask': processed_global_obs["passen_mask"],
                'global_complete_snir': processed_global_obs["complete_snir"],
                "global_complete_uncertainty": processed_global_obs["complete_uncertainty"],
            }
            for _ac_index, _ac_id in enumerate(self.agents)
        }

        return observations, infos

    def step(self, actions: Dict[str, int]):
        """Step the environment.
        """
        self.num_moves += 1
        processed_local_obs, processed_global_obs, rewards, terminations, infos = self.env.step(actions)
        truncations = terminations.copy()

        # 处理 observation
        pz_observations = {}
        pz_rewards = {}
        for _ac_index, _ac_id in enumerate(self.possible_agents):
            pz_observations[_ac_id] = {
                'agent_id': _ac_index,
                'local_ac_attr': processed_local_obs[_ac_id]["ac_attr"],
                'local_snir_attr': processed_local_obs[_ac_id]["snir_attr"],
                'local_uncertainty_attr': processed_local_obs[_ac_id]["uncertainty_attr"],
                'global_passen_attr': processed_global_obs["passen_attr"],
                'global_passen_mask': processed_global_obs["passen_mask"],
                'global_complete_snir': processed_global_obs["complete_snir"],
                "global_complete_uncertainty": processed_global_obs["complete_uncertainty"],
            }
            pz_rewards[_ac_id] = rewards[_ac_id]
        return pz_observations, pz_rewards, terminations,truncations, infos