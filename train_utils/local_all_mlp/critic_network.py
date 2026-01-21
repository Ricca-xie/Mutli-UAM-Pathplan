import torch
from torch import nn
import torch.nn.functional as F

class CriticNetwork(nn.Module):
    def __init__(self):
        super(CriticNetwork, self).__init__()
        self.input_dim = 80  # 1 + 9 + 25 + 25 + 20
        self.value_dim = 1

        self.mlp = nn.Sequential(
            nn.Linear(self.input_dim, 256),
            nn.LayerNorm(256),
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.LayerNorm(128),
            nn.ReLU(),
            nn.Linear(128, self.value_dim)
        )
        # self.layer_norm = nn.LayerNorm(128)

    def forward(self, x):
        agent_id, local_ac_attr, local_snir_attr, local_uncertainty_attr = x["agent_id"], x["local_ac_attr"], x[
            "local_snir_attr"], x["local_uncertainty_attr"]
        global_passen_attr, global_passen_mask, global_complete_snir = x["global_passen_attr"], x["global_passen_mask"], \
        x["global_complete_snir"]

        # 保存前置维度（env / batch / agent 等）
        leading_shape = agent_id.shape[:-1]

        # -------- flatten feature dims --------
        agent_id = agent_id.view(*leading_shape, -1)
        local_ac_attr = local_ac_attr.view(*leading_shape, -1)
        local_snir_attr = local_snir_attr.view(*leading_shape, -1)
        local_uncertainty_attr = local_uncertainty_attr.view(*leading_shape, -1)
        global_passen_attr = global_passen_attr.view(*leading_shape, -1)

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
        values = self.mlp(features)  # (N, 1)

        # -------- reshape back --------
        values = values.view(*leading_shape, self.value_dim)

        return values