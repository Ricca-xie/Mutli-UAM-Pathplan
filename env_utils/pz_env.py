import gymnasium as gym
import functools

from typing import Dict

import numpy as np
from pettingzoo import ParallelEnv


class ACEnvironmentPZ(ParallelEnv):
    def __init__(self, env, action_space):
        super().__init__()
        self.env = env  # ACEnvironment

        # agent id == ac_ids
        self.possible_agents = self.env.agent_id
        self.agents = self.possible_agents.copy()

        # spaces
        action_space_size = list(action_space.values())[0]
        self.action_spaces = {
            _ac_id: gym.spaces.Discrete(action_space_size)
            for _ac_id in self.env.agent_id
        }

        self.observation_spaces = {
            _ac_id:gym.spaces.Dict({
                "agent_id":gym.spaces.Box(low=0, high=len(self.agents)),
                "local_ac_attr":gym.spaces.Box(low=np.zeros((1,9)), high=np.ones((1,9)), shape=(1,9)),
                "local_snir_attr":gym.spaces.Box(low=np.zeros((5,5)), high=np.ones((5,5)), shape=(5,5)),
                "local_uncertainty_attr":gym.spaces.Box(low=np.zeros((5,5)), high=np.ones((5,5)), shape=(5,5)),
                "global_passen_attr":gym.spaces.Box(low=np.zeros((len(self.agents),len(self.agents)+8)), high=np.ones((len(self.agents),len(self.agents)+8)), shape=(len(self.agents),len(self.agents)+8)),
                "global_passen_mask":gym.spaces.Box(low=0, high=1, shape=(len(self.agents),), dtype=np.int32),
                "global_complete_snir":gym.spaces.Box(low=np.zeros((36,36)), high=np.ones((36,36)), shape=(36,36)), # beijing:67(speed=160), 36(speed=300)
                "global_complete_uncertainty":gym.spaces.Box(low=np.zeros((54,54)), high=np.ones((54,54)), shape=(54,54)), # beijing:100(speed=160), 54(speed=300)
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