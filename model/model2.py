from utils.util_block import MultiHeadAttentionBlock
import torch
import torch.nn as nn


class FeatureExtractor(nn.Module):
    def __init__(self):
        super().__init__()
        self.eeg_num = 2

        # 统一特征提取主干网络
        self.eeg_fe = nn.Sequential(
            # 第一层卷积（控制感受野）
            nn.Conv1d(self.eeg_num, 64, kernel_size=31, stride=4, padding=15),  # 缩小kernel_size
            nn.BatchNorm1d(64),
            nn.GELU(),  # 改用GELU激活
            nn.MaxPool1d(kernel_size=4, stride=4),
            nn.Dropout(0.3),  # 提升Dropout比例

            # 深度可分离卷积（减少参数量）
            nn.Conv1d(64, 64, kernel_size=15, groups=64, padding=7),  # Depthwise Conv
            nn.Conv1d(64, 128, kernel_size=1),  # Pointwise Conv
            nn.BatchNorm1d(128),
            nn.GELU(),

            # 空洞卷积（扩大感受野不增加参数量）
            nn.Conv1d(128, 128, kernel_size=15, dilation=2, padding=14),  # dilation=2
            nn.BatchNorm1d(128),
            nn.GELU(),
            nn.AdaptiveAvgPool1d(32)  # 动态适应长度
        )

        # 时序注意力增强
        self.temporal_att = nn.Sequential(
            nn.Conv1d(128, 1, kernel_size=1),
            nn.Sigmoid()  # 生成0-1的注意力权重
        )

    def forward(self, x):
        batch = x.size(0)
        # 简化输入处理（原代码中循环展开可能引入冗余）
        x = x.view(batch * 10, self.eeg_num, 750)  # 直接展开为 (batch*10, 2, 750)

        features = self.eeg_fe(x)  # (batch*10, 128, 32)

        # 时序注意力加权
        att_weights = self.temporal_att(features)
        features = features * att_weights

        # 特征重组
        features = features.view(batch, 10, 128, -1)
        features = features.mean(dim=-1)  # (batch, 10, 128)

        return features


class TransformerEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.d_model = 128
        self.n_head = 2  # 减少头数，适配EEG特征维度
        self.layer_num = 3  # 增加层数
        self.drop = 0.2
        self.encoder = MultiHeadAttentionBlock(self.d_model,
                                               self.layer_num,
                                               self.drop,
                                               self.n_head)

    def forward(self, x):
        return self.encoder(x)  # batch, 28, 512


class ClassifierMLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.dim_adjust = nn.Linear(1280, 128)
        # 共享特征层
        self.shared_layers = nn.Sequential(
            nn.Linear(128, 256),
            nn.Dropout(0.5),  # 提升Dropout
            nn.GELU(),
            nn.LayerNorm(256)
        )

        # 特异性分类头
        self.valence_head = nn.Sequential(
            nn.Linear(256, 64),
            nn.AlphaDropout(0.3),  # 适合GELU的dropout变体
            nn.GELU(),
            nn.Linear(64, 2))

        self.arousal_head = nn.Sequential(
            nn.Linear(256, 64),
            nn.AlphaDropout(0.3),
            nn.GELU(),
            nn.Linear(64, 2))

    def forward(self, x):
        batch = x.size(0)
        x = x.view(batch, -1)  # 展平

        if x.size(1) != 128:
            x = self.dim_adjust(x)

        shared_feat = self.shared_layers(x)
        valence = self.valence_head(shared_feat)
        arousal = self.arousal_head(shared_feat)
        return valence, arousal  # 同时输出两个结果