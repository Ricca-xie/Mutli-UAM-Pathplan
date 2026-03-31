import torch
from torch import nn
import torch.nn.functional as F

class ActorNetwork(nn.Module):
    def __init__(self, action_size, max_agents=10, agent_embedding_dim=16):
        super(ActorNetwork, self).__init__()
        self.action_size = action_size
        self.max_agents = max_agents
        self.agent_embedding_dim = agent_embedding_dim
        
        # Agent ID embedding
        self.agent_embedding = nn.Embedding(max_agents, agent_embedding_dim)
        
        # CNN for local_snir_attr (5x5 -> feature vector)
        # 输入: (..., 5, 5) -> 展平后是 25，但这里用 CNN 处理
        self.snir_cnn = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, padding=1),  # (5,5) -> (5,5)
            nn.ReLU(),
            nn.Conv2d(16, 32, kernel_size=3, padding=1),  # (5,5) -> (5,5)
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((2, 2)),  # (5,5) -> (2,2)
            nn.Flatten(),  # -> 128
        )
        self.snir_cnn_output_dim = 32 * 2 * 2  # 128
        
        # CNN for local_uncertainty_attr (5x5 -> feature vector)
        # 输入: (..., 5, 5) -> 展平后是 25，但这里用 CNN 处理
        self.uncertainty_cnn = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, padding=1),  # (5,5) -> (5,5)
            nn.ReLU(),
            nn.Conv2d(16, 32, kernel_size=3, padding=1),  # (5,5) -> (5,5)
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((2, 2)),  # (5,5) -> (2,2)
            nn.Flatten(),  # -> 128
        )
        self.uncertainty_cnn_output_dim = 32 * 2 * 2  # 128
        
        # CNN for global_complete_uncertainty (54x54 -> feature vector)
        # 输入: (..., 54, 54)
        self.global_uncertainty_cnn = nn.Sequential(
            nn.Conv2d(1, 8, kernel_size=3, stride=2, padding=1),  # (54,54) -> (27,27)
            nn.ReLU(),
            nn.Conv2d(8, 16, kernel_size=3, stride=2, padding=1),  # (27,27) -> (14,14)
            nn.ReLU(),
            nn.Conv2d(16, 32, kernel_size=3, stride=2, padding=1),  # (14,14) -> (7,7)
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((2, 2)),  # (7,7) -> (2,2)
            nn.Flatten(),  # -> 128
        )
        self.global_uncertainty_cnn_output_dim = 32 * 2 * 2  # 128
        
        # Encoder for local_other_ac_attr (agent_num-1, 9) -> feature vector
        # 输入: (..., agent_num-1, 9), 编码后聚合为固定维度
        self.other_ac_feature_dim = 16
        self.other_ac_encoder = nn.Sequential(
            nn.Linear(9, 16),
            nn.ReLU(),
            nn.Linear(16, self.other_ac_feature_dim)
        )
        
        # Calculate input dimension for MLP
        # 固定维度：
        # - agent_id: 1 -> embedding 后是 agent_embedding_dim (16)
        # - local_ac_attr: 9
        # - local_other_ac_attr: (agent_num-1, 9) -> 编码+平均池化后 16
        # - local_snir_attr: 25 (5x5) -> CNN 后是 128
        # - local_uncertainty_attr: 25 (5x5) -> CNN 后是 128
        # - global_passen_attr: 动态 (passen_num * (agents_num + 8))
        # - global_passen_mask: 动态 (passen_num)
        # - global_complete_uncertainty: 2916 (54x54) -> CNN 后是 128
        # 注意：global_passen_attr维度由passen_num动态确定，使用线性层压缩
        self.passen_feature_dim = 16  # passen features 压缩后的维度
        self.passen_input_dim = max_agents + 8
        self.passen_encoder = nn.Sequential(
            nn.Linear(self.passen_input_dim, 32),
            nn.ReLU(),
            nn.Linear(32, self.passen_feature_dim)
        )
        self.input_dim = (
            agent_embedding_dim
            + 9
            + self.other_ac_feature_dim
            + self.snir_cnn_output_dim
            + self.uncertainty_cnn_output_dim
            + self.passen_feature_dim
            + self.global_uncertainty_cnn_output_dim
        )
        self.mlp = nn.Sequential(
            nn.Linear(self.input_dim, 256),
            nn.LayerNorm(256),
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.LayerNorm(128),
            nn.ReLU(),
            nn.Linear(128, self.action_size)
        )

    def forward(self, x):
        agent_id, local_ac_attr,local_other_ac_attr, local_snir_attr, local_uncertainty_attr = x["agent_id"], x["local_ac_attr"], x["local_other_ac_attr"], x["local_snir_attr"], x["local_uncertainty_attr"]
        global_passen_attr, global_passen_mask, global_complete_snir, global_complete_uncertainty = x["global_passen_attr"], x["global_passen_mask"], x["global_complete_snir"],x["global_complete_uncertainty"]

        # 前三个维度包含 n_envs, batchsize 和 n_agents，数量可能有变化(可能有三个维度，可能有四个维度)
        # 保存前置维度
        env_batch_nagents = agent_id.shape[:-1]

        # -------- Agent ID embedding --------
        # agent_id shape: (..., 1) or (...), convert to long and squeeze
        agent_id_long = agent_id.long()
        if agent_id_long.dim() > 1 and agent_id_long.shape[-1] == 1:
            agent_id_long = agent_id_long.squeeze(-1)
        agent_id_emb = self.agent_embedding(agent_id_long)  # (..., agent_embedding_dim)
        
        # -------- Local AC attributes (保持不变) --------
        # local_ac_attr 展平后固定是 9 维
        local_ac_attr = local_ac_attr.view(*env_batch_nagents, 9)
        
        # -------- Local other AC attributes --------
        # local_other_ac_attr shape: (..., agent_num-1, 9)
        # 编码后聚合: (..., agent_num-1, 9) -> (..., agent_num-1, 16) -> (..., 16)
        other_ac_shape = local_other_ac_attr.shape[:-1]
        other_ac_reshaped = local_other_ac_attr.view(-1, 9)  # (N, 9)
        other_ac_encoded = self.other_ac_encoder(other_ac_reshaped)  # (N, 16)
        other_ac_encoded = other_ac_encoded.view(*other_ac_shape, -1)  # (..., agent_num-1, 16)
        other_ac_features = other_ac_encoded.mean(dim=-2)  # (..., 16) 平均池化

        # -------- CNN for local_snir_attr (5x5) --------
        # local_snir_attr shape: (..., 5, 5)
        # Reshape for CNN: (N, 1, 5, 5)
        snir_reshaped = local_snir_attr.view(-1, 1, 5, 5)
        snir_features = self.snir_cnn(snir_reshaped)  # (N, 128)
        # Reshape back: (..., 128)
        snir_features = snir_features.view(*env_batch_nagents, -1)

        # -------- CNN for local_uncertainty_attr (5x5) --------
        # local_uncertainty_attr shape: (..., 5, 5)
        # Reshape for CNN: (N, 1, 5, 5)
        uncertainty_reshaped = local_uncertainty_attr.view(-1, 1, 5, 5)
        uncertainty_features = self.uncertainty_cnn(uncertainty_reshaped)  # (N, 128)
        # Reshape back: (..., 128)
        uncertainty_features = uncertainty_features.view(*env_batch_nagents, -1)

        # -------- Global passen attributes (动态处理) --------
        # global_passen_attr shape: (..., passen_num, agents_num+8)
        # pad/trim to fixed input dim (max_agents + 8)
        if global_passen_attr.shape[-1] < self.passen_input_dim:
            pad_size = self.passen_input_dim - global_passen_attr.shape[-1]
            global_passen_attr = F.pad(global_passen_attr, (0, pad_size))
        elif global_passen_attr.shape[-1] > self.passen_input_dim:
            global_passen_attr = global_passen_attr[..., :self.passen_input_dim]
        
        # 应用mask：mask=0表示有效，mask=1表示无效
        global_passen_mask_expanded = global_passen_mask.unsqueeze(-1)  # (..., passen_num, 1)
        global_passen_attr_masked = global_passen_attr * (1 - global_passen_mask_expanded)
        
        # 编码passen属性：(..., passen_num, agents_num+8) -> (..., passen_num, 16)
        passen_shape = global_passen_attr_masked.shape[:-1]
        passen_reshaped = global_passen_attr_masked.view(-1, global_passen_attr_masked.shape[-1])  # (N, agents_num+8)
        passen_encoded = self.passen_encoder(passen_reshaped)  # (N, 16)
        passen_encoded = passen_encoded.view(*passen_shape, -1)  # (..., passen_num, 16)
        
        # 聚合passen特征（平均池化）: (..., passen_num, 16) -> (..., 16)
        passen_features = passen_encoded.mean(dim=-2)  # (..., 16)

        # -------- CNN for global_complete_uncertainty (dynamic size) --------
        # global_complete_uncertainty shape: (..., uncertainty_size, uncertainty_size)
        # Dynamically get the uncertainty matrix size from the input tensor
        uncertainty_size = global_complete_uncertainty.shape[-1]
        # Reshape for CNN: (N, 1, uncertainty_size, uncertainty_size)
        global_uncertainty_reshaped = global_complete_uncertainty.view(-1, 1, uncertainty_size, uncertainty_size)
        global_uncertainty_features = self.global_uncertainty_cnn(global_uncertainty_reshaped)  # (N, 128)
        # Reshape back: (..., 128)
        global_uncertainty_features = global_uncertainty_features.view(*env_batch_nagents, -1)

        # -------- Concat features --------
        features = torch.cat(
            [
                agent_id_emb,      # (..., agent_embedding_dim=16)
                local_ac_attr,      # (..., 9)
                other_ac_features,  # (..., 16) 其他飞机特征
                snir_features,      # (..., 128)
                uncertainty_features, # (..., 128)
                passen_features,    # (..., 16) 聚合的passen特征
                global_uncertainty_features, # (..., 128)
            ],
            dim=-1
        )
        
        # -------- Flatten leading dims for MLP --------
        features = features.view(-1, self.input_dim)

        action_logits = self.mlp(features)  # (N, action_size)

        # -------- Reshape back --------
        action_logits = action_logits.view(*env_batch_nagents, self.action_size)

        return action_logits