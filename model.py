import torch
from torch import nn
import math

# 尝试导入 Mamba
try:
    from mamba_ssm import Mamba
except ImportError:
    Mamba = None


# ==========================================
# 新增：Mamba 稳定模块 (Residual + Norm)
# ==========================================
class MambaBlock(nn.Module):
    def __init__(self, d_model, **kwargs):
        super().__init__()
        self.norm = nn.LayerNorm(d_model)
        # 这里的 Mamba 是核心混施器
        self.mamba = Mamba(d_model=d_model, **kwargs)

    def forward(self, x):
        # 关键修改：残差连接 (x + ...) 和 归一化 (norm(x))
        # 这能防止梯度消失或爆炸
        return x + self.mamba(self.norm(x))


# ==========================================
# 保持不变：卷积分支
# ==========================================
class ConvBranch(nn.Module):
    def __init__(self, hidden_dim):
        super().__init__()
        self.convs = nn.Sequential(
            nn.Conv1d(hidden_dim, hidden_dim, kernel_size=3, padding=1, groups=hidden_dim),
            nn.GELU(),
            nn.Conv1d(hidden_dim, hidden_dim, kernel_size=5, padding=2, groups=hidden_dim),
        )
        self.norm = nn.LayerNorm(hidden_dim)

    def forward(self, x):
        x = x.permute(0, 2, 1)
        x = self.convs(x)
        x = x.permute(0, 2, 1)
        return self.norm(x)


# ==========================================
# 保持不变：Transformer (为了兼容旧代码不报错)
# ==========================================
class EnhancedTransformerModel(nn.Module):
    def __init__(self, seq_len, args):
        super().__init__()
        # 只是为了占位，防止 main 函数报错
        self.embedding = nn.Linear(6, args["hidden_dim"])

    def forward(self, x):
        return x


# ==========================================
# 核心修改：THC_Mamba_Net
# ==========================================
class THC_Mamba_Net(nn.Module):
    def __init__(self, seq_len, args):
        super().__init__()

        if Mamba is None:
            raise ImportError("Mamba not found!")

        self.input_dim = 6
        self.hidden_dim = args["hidden_dim"]
        self.n_layers = args.get("n_layers", 2)
        self.add_mean_evec = args.get("mean_evec", False)

        # 1. 输入嵌入
        self.embedding = nn.Linear(self.input_dim, self.hidden_dim)

        # 2. 卷积分支 (提取局部特征)
        self.conv_branch = ConvBranch(self.hidden_dim)

        # 3. Mamba 分支 (提取全局特征)
        # 关键：这里使用我们要定义的 MambaBlock，而不是原始的 Mamba
        self.mamba_layers = nn.ModuleList([
            MambaBlock(
                d_model=self.hidden_dim,
                d_state=16,
                d_conv=4,
                expand=2,
            ) for _ in range(self.n_layers)
        ])

        # 4. 最终归一化
        self.norm = nn.LayerNorm(self.hidden_dim)

        # 5. 分类器
        final_dim = self.hidden_dim * 2
        if self.add_mean_evec:
            final_dim += 1

        self.classifier = nn.Sequential(
            nn.Linear(final_dim, self.hidden_dim),
            nn.GELU(),
            nn.Linear(self.hidden_dim, 2)
        )

    def forward(self, inputs, mean_evec=None):
        # inputs: [batch, seq_len, 6]

        # Embedding
        x = self.embedding(inputs)

        # Branch 1: CNN
        x_conv_out = self.conv_branch(x)
        x_conv_feat = x_conv_out.mean(dim=1)

        # Branch 2: Mamba (使用新的 Block 结构)
        x_mamba = x
        for layer in self.mamba_layers:
            x_mamba = layer(x_mamba)

        x_mamba_feat = self.norm(x_mamba).mean(dim=1)

        # Fusion
        features = torch.cat([x_mamba_feat, x_conv_feat], dim=1)

        if self.add_mean_evec and mean_evec is not None:
            features = torch.cat([features, mean_evec.unsqueeze(1)], dim=1)

        output = self.classifier(features)
        return output