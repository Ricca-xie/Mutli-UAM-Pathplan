import torch
import torch.nn as nn
import torch.nn.functional as F

class SelfAttention(nn.Module):
    def __init__(self, feature_dim, embed_dim):
        super().__init__()
        self.embed_dim = embed_dim
        self.query = nn.Linear(feature_dim, embed_dim)
        self.key = nn.Linear(feature_dim, embed_dim)
        self.value = nn.Linear(feature_dim, embed_dim)

        self.out_proj = nn.Linear(embed_dim, feature_dim)

    def forward(self, x):
        # x shape: (B, C, N, T)
        B, C, N, T = x.shape

        # 将通道和空间维度合并为序列长度 (B, seq_len, feature_dim)
        x = x.permute(0, 2, 3, 1).contiguous()  # (B, N, T, C)
        x = x.view(B * N, T, C)  # (B*N, T, C)

        # 线性变换得到 Q, K, V
        Q = self.query(x)  # (B*N, T, embed_dim)
        K = self.key(x)  # (B*N, T, embed_dim)
        V = self.value(x)  # (B*N, T, embed_dim)

        # 计算注意力分数
        scores = torch.bmm(Q, K.transpose(1, 2)) / (self.embed_dim ** 0.5)
        attn_weights = F.softmax(scores, dim=-1)

        # 加权求和
        output = torch.bmm(attn_weights, V)  # (B*N, T, embed_dim)
        output = self.out_proj(output)  # (B*N, T, feature_dim)

        # 恢复原始形状
        output = output.view(B, N, T, -1) # (B, N, T, C)
        output = output.permute(0, 3, 1, 2).contiguous()  # (B, C, N, T)

        return output