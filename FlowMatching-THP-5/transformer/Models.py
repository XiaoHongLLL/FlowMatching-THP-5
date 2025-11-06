import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import transformer.Constants as Constants
from transformer.Layers import Encoder, get_non_pad_mask
# 引入我们定义
from flow_matching.path import ConditionalFlowMatcher
from flow_matching.loss import FlowMatchingLoss


# --- (新) 高斯傅里叶投影 (用于时间 t) ---
class GaussianFourierProjection(nn.Module):
    """
    高斯傅里叶特征 (Gaussian Fourier features) 用于编码时间 t。
    """

    def __init__(self, embed_dim, scale=30.):
        super().__init__()
        # 从高斯分布中随机采样频率 (B)
        # B 是固定的 (requires_grad=False)
        self.W = nn.Parameter(torch.randn(embed_dim // 2) * scale, requires_grad=False)

    def forward(self, t):
        """
        t: (B, L, 1) or scalar
        """
        # 确保 t 至少有一个维度
        if t.dim() == 0:
            t = t.unsqueeze(0)

        # [cos(2*pi*B*t), sin(2*pi*B*t)]
        t_proj = t * self.W * 2 * math.pi
        return torch.cat([torch.sin(t_proj), torch.cos(t_proj)], dim=-1)


# --- (新) 带 FiLM 调制的 ResBlock ---
class ResBlock(nn.Module):
    """
    一个带有时间和上下文条件调制的残差块。
    使用 FiLM (Feature-wise Linear Modulation) 来注入条件。
    """

    def __init__(self, d_hid, d_cond):
        super().__init__()

        # 用于生成 FiLM 参数 (scale, shift) 的 MLP
        self.mlp_cond = nn.Sequential(
            nn.SiLU(),  # Swish 激活函数
            nn.Linear(d_cond, d_hid * 2)  # 输出 scale 和 shift
        )

        # ResBlock 的主路径
        self.block_1 = nn.Sequential(
            nn.SiLU(),
            nn.Linear(d_hid, d_hid)
        )
        self.block_2 = nn.Sequential(
            nn.SiLU(),
            nn.Linear(d_hid, d_hid)
        )

    def forward(self, x, cond):
        """
        x: (B, L, d_hid) - 主数据路径
        cond: (B, L, d_cond) - 条件 (混合了 t 和 c)
        """

        # 1. 生成 FiLM 参数
        # (B, L, d_hid*2) -> (B, L, d_hid) 和 (B, L, d_hid)
        scale, shift = self.mlp_cond(cond).chunk(2, dim=-1)

        # 2. ResNet 路径
        h = self.block_1(x)
        h = h * (1. + scale) + shift  # FiLM 调制
        h = self.block_2(h)

        return x + h  # 残差连接


# --- (修改) VectorField ---
class VectorField(nn.Module):
    """
    用于预测速度 v_theta(x_t, t, c) 的高级网络。

    替换了原有的简单 MLP，使用：
    1. 高斯傅里叶特征 (Gaussian Fourier Features) 编码时间 t。
    2. 使用带 FiLM 调制的 ResNet 骨干网络。
    """

    def __init__(self, d_in, d_cond, d_hid, d_out, n_res_blocks=4):
        """
        注意: 签名 (d_in, d_cond, d_hid, d_out) 与旧版保持一致，
              以便在 FlowMatchingTHP 中无缝替换。
              d_hid (来自 config.d_inner_hid) 被用作网络内部隐藏维度。
        """
        super().__init__()
        self.d_in = d_in
        self.d_cond = d_cond
        self.d_hid = d_hid

        # 1. 高斯傅里叶特征编码时间
        # 我们为时间 t 分配一个隐藏维度 (例如 d_hid 的 1/4)
        time_embed_dim = d_hid // 4
        self.time_embed = nn.Sequential(
            GaussianFourierProjection(embed_dim=time_embed_dim),
            nn.Linear(time_embed_dim, time_embed_dim),
            nn.SiLU(),
            nn.Linear(time_embed_dim, time_embed_dim)
        )

        # 2. 投影层 (将输入 x 和 c 映射到 d_hid)
        self.x_proj = nn.Linear(d_in, d_hid)
        self.c_proj = nn.Linear(d_cond, d_hid)

        # 3. 整合条件 (t 和 c) 的 MLP
        # (time_embed_dim + d_hid) -> d_cond_hidden
        # d_cond_hidden 将是 ResBlock 的条件维度
        d_cond_hidden = d_hid
        self.cond_mlp = nn.Sequential(
            nn.Linear(time_embed_dim + d_hid, d_cond_hidden),
            nn.SiLU(),
            nn.Linear(d_cond_hidden, d_cond_hidden)
        )

        # 4. ResNet 骨干网络
        self.blocks = nn.ModuleList([
            ResBlock(d_hid=d_hid, d_cond=d_cond_hidden)
            for _ in range(n_res_blocks)  # 硬编码块数，或从 config 传入
        ])

        # 5. 输出层 (映射回 d_out)
        self.out_proj = nn.Sequential(
            nn.SiLU(),
            nn.Linear(d_hid, d_out)
        )

        # 替换 ReLU
        self.relu = nn.ReLU()  # (旧版引用，新版用 SiLU)

    def forward(self, x, t, c):
        """
        x: (B, L, D_in)  (x_t)
        t: (B, L, 1) or (B,) or scalar (flow time)
        c: (B, L, D_cond) (condition)
        """

        # 确保 t 的维度正确 (B, L, 1)
        if t.dim() == 0:
            t = t.view(1, 1, 1).expand(x.shape[0], x.shape[1], 1)
        elif t.dim() == 1:  # (B,)
            t = t.view(x.shape[0], 1, 1).expand(x.shape[0], x.shape[1], 1)
        elif t.dim() == 2 and t.shape[1] == 1:  # (B, 1)
            t = t.expand(x.shape[0], x.shape[1], 1)

        # 1. 编码 t
        t_emb = self.time_embed(t)  # (B, L, time_embed_dim)

        # 2. 编码 c
        c_emb = self.c_proj(c)  # (B, L, d_hid)

        # 3. 混合条件
        # (B, L, time_embed_dim + d_hid)
        cond_inp = torch.cat([t_emb, c_emb], dim=-1)
        cond = self.cond_mlp(cond_inp)  # (B, L, d_cond_hidden)

        # 4. 编码 x
        x_h = self.x_proj(x)  # (B, L, d_hid)

        # 5. 通过 ResBlocks
        for block in self.blocks:
            x_h = block(x_h, cond)

        # 6. 输出
        out = self.out_proj(x_h)
        return out


class FlowMatchingTHP(nn.Module):
    """
    Flow Matching Temporal Hawkes Process
    (这部分代码保持不变)
    """

    def __init__(self, num_types, config):
        super().__init__()

        # 1. 历史编码器 (同 SMURF/THP)
        self.encoder = Encoder(
            num_types=num_types,
            d_model=config.d_model,
            d_inner=config.d_inner_hid,
            n_layers=config.n_layers,
            n_head=config.n_head,
            d_k=config.d_k,
            d_v=config.d_v,
            dropout=config.dropout,
        )

        self.num_types = num_types
        self.d_model = config.d_model
        self.config = config

        # 2. IBNN GMM 潜空间
        self.latent_dim = config.d_latent  # GMM 潜变量维度
        # GMM 均值 $\mu_m$ (不包括 padding 和 eos)
        self.gmm_means = nn.Embedding(num_types, self.latent_dim)
        # 假设所有类型共享对角方差
        self.gmm_log_var = nn.Parameter(torch.zeros(self.latent_dim))

        # 目标维度 (时间间隔 + 潜变量)
        self.x_dim = 1 + self.latent_dim

        # 3. Flow Matching 向量场 v_theta
        # !!! 注意：这里的实例化调用保持不变 !!!
        # 它会自动创建我们上面定义的新的、更高级的 VectorField
        self.v_field = VectorField(
            d_in=self.x_dim,
            d_cond=self.d_model,
            d_hid=config.d_inner_hid,  # d_hid = config.d_inner_hid
            d_out=self.x_dim
        )

        # 4. Flow Matcher & Loss
        self.flow_matcher = ConditionalFlowMatcher(sigma=config.fm_sigma)
        self.fm_loss_func = FlowMatchingLoss()

        # 5. SMURF: 归一化参数 (由 main.py 注入)
        self.normalize = config.normalize
        self.time_mean = 1.0
        self.time_std = 1.0

        # 6. 辅助的类型预测器 (用于辅助 GMM 均值学习)
        self.type_predictor_head = nn.Linear(config.d_model, num_types)
        # (padding=-1, 类型 0~N-1)
        self.type_loss_func = nn.CrossEntropyLoss(ignore_index=-1)
        self.loss_lambda = config.loss_lambda  # FM loss 和 Type loss 的权重

    def normalize_time(self, time_gap):
        # 避免 log(0)
        time_gap = time_gap.clamp(min=1e-8)

        if self.normalize == 'normal':
            return time_gap / self.time_mean
        elif self.normalize == 'log':
            return (torch.log(time_gap) - self.time_mean) / self.time_std
        else:  # 'None'
            return time_gap

    def denormalize_time(self, time_gap_norm):
        if self.normalize == 'normal':
            return time_gap_norm * self.time_mean
        elif self.normalize == 'log':
            # 确保输出为正
            return torch.exp(time_gap_norm * self.time_std + self.time_mean)
        else:  # 'None'
            return time_gap_norm

    def sample_gmm(self, event_type_idx):
        """ 从 GMM 采样 z_m (用于 x_1) """
        # event_type_idx: (B, L)
        means = self.gmm_means(event_type_idx)  # (B, L, D_latent)
        std = torch.exp(0.5 * self.gmm_log_var)
        z = means + std * torch.randn_like(means)
        return z, means

    def forward(self, event_type, event_time, time_gap):
        """
        event_type: (B, L)
        event_time: (B, L)
        time_gap: (B, L-1) (t_i - t_{i-1})
        """
        non_pad_mask = get_non_pad_mask(event_type)  # (B, L, 1)

        # 1. 编码历史
        enc_output = self.encoder(event_type, event_time, non_pad_mask)  # (B, L, D_model)

        # 历史 c_{i} 用于预测 x_{i+1}
        c = enc_output[:, :-1, :]  # (B, L-1, D_model)

        # 准备 Flow Matching 目标 x1 = (time_norm, z_m)

        # 2. 目标时间 (归一化)
        target_time_gap = time_gap  # (B, L-1)
        target_time_norm = self.normalize_time(target_time_gap).unsqueeze(-1)  # (B, L-1, 1)

        # 3. 目标类型 (GMM 潜变量)
        # (B, L-1), 假设 0=PAD, 1~N 为类型
        target_type_idx = event_type[:, 1:] - 1
        # 掩码掉 PAD (使用索引 0 作为 PAD 类型的均值)
        target_type_idx[target_type_idx < 0] = 0

        z_m, mu_m = self.sample_gmm(target_type_idx)  # (B, L-1, D_latent)

        x_1 = torch.cat([target_time_norm, z_m], dim=-1)  # (B, L-1, D_x)

        # 4. 准备先验 x0
        x_0 = torch.randn_like(x_1)  # (B, L-1, D_x)

        # 5. 采样时间 t
        t = torch.rand(x_1.shape[0], x_1.shape[1], 1, device=x_1.device)  # (B, L-1, 1)

        # 6. 计算路径 x_t 和目标速度 u_t
        x_t, u_t = self.flow_matcher.sample_conditional_path(x_0, x_1, t)

        # 7. 预测速度 v_theta
        v_pred = self.v_field(x_t, t, c)  # (B, L-1, D_x)

        # 8. (可选) 辅助类型预测
        type_logits = self.type_predictor_head(c)  # (B, L-1, NumTypes)

        # 传递给 compute_loss
        prediction = {'v_pred': v_pred, 'u_t': u_t, 'type_logits': type_logits}

        return enc_output, prediction

    def compute_loss(self, enc_out, event_time, time_gap, event_type, prediction, pred_loss_func):
        v_pred = prediction['v_pred']
        u_t = prediction['u_t']
        type_logits = prediction['type_logits']

        # 准备掩码 (B, L-1)
        mask = (event_type[:, 1:] != Constants.PAD).float()

        # 1. Flow Matching Loss
        mask_fm = mask.unsqueeze(-1)  # (B, L-1, 1)
        fm_loss = self.fm_loss_func(v_pred, u_t, mask_fm)

        # 2. 辅助类型 Loss (GMM 均值学习)
        target_type = event_type[:, 1:] - 1  # (B, L-1)
        target_type[target_type < 0] = -1  # 设置为 ignore_index

        type_loss = self.type_loss_func(
            type_logits.view(-1, self.num_types),
            target_type.view(-1)
        )

        total_loss = fm_loss + self.loss_lambda * type_loss

        return total_loss