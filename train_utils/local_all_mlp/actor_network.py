import torch
from torch import nn
import torch.nn.functional as F

class ActorNetwork(nn.Module):
    def __init__(self, action_size):
        super(ActorNetwork, self).__init__()
        self.input_dim = 80  # 1 + 9 + 25 + 25+ 20
        self.action_size = action_size
        self.mlp = nn.Sequential(
            nn.Linear(self.input_dim, 256),
            nn.LayerNorm(256),
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.LayerNorm(128),
            nn.ReLU(),
            nn.Linear(128, action_size)
        )

    def forward(self, x):
        # x = x["local"]
        agent_id, local_ac_attr, local_snir_attr, local_uncertainty_attr = x["agent_id"], x["local_ac_attr"], x["local_snir_attr"], x["local_uncertainty_attr"]
        global_passen_attr, global_passen_mask, global_complete_snir = x["global_passen_attr"], x["global_passen_mask"], x["global_complete_snir"]

        # 前三个维度包含 n_envs, batchsize 和 n_agents，数量可能有变化(可能有三个维度，可能有四个维度)
        # 保存前置维度
        env_batch_nagents = agent_id.shape[:-1]

        # -------- flatten feature dims --------
        agent_id = agent_id.view(*env_batch_nagents, -1)
        local_ac_attr = local_ac_attr.view(*env_batch_nagents, -1)
        local_snir_attr = local_snir_attr.view(*env_batch_nagents, -1)
        local_uncertainty_attr = local_uncertainty_attr.view(*env_batch_nagents, -1)
        global_passen_attr = global_passen_attr.view(*env_batch_nagents, -1)

        # concat features
        features = torch.cat(
            [
                agent_id,
                local_ac_attr,
                local_snir_attr,
                local_uncertainty_attr,
                global_passen_attr,
            ],
            dim=-1
        )  # (..., 120)

        # -------- flatten leading dims for MLP --------
        features = features.view(-1, self.input_dim)

        # MLP
        action_logits = self.mlp(features)  # (N, action_size)
        # print("agent_id shape:", agent_id.shape)
        # print("action_logits shape:", action_logits.shape)

        # -------- reshape back --------
        action_logits = action_logits.view(*env_batch_nagents, self.action_size)

        return action_logits