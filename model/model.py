from utils.util_block import MultiHeadAttentionBlock
import torch
import torch.nn as nn


class FeatureExtractor(nn.Module):
    def __init__(self):
        super(FeatureExtractor, self).__init__()
        self.eeg_num = 2
        self.eeg_fe1 = nn.Sequential(
            nn.Conv1d(self.eeg_num, 64, kernel_size=50, stride=6, bias=False, padding=24),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=8, stride=8, padding=4),
            nn.Dropout(0.1),

            nn.Conv1d(64, 128, kernel_size=6, padding=3),
            nn.BatchNorm1d(128),
            nn.ReLU(),

            nn.Conv1d(128, 256, kernel_size=6, padding=3),
            nn.BatchNorm1d(256),
            nn.ReLU(),

            nn.Conv1d(256, 512, kernel_size=6, padding=3),
            nn.BatchNorm1d(512),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=4, stride=4),
        )
        #
        # self.eeg_fe2 = nn.Sequential(
        #     nn.Conv1d(self.eeg_num, 64, kernel_size=400, stride=50, bias=False, padding=200),
        #     nn.BatchNorm1d(64),
        #     nn.ReLU(),
        #     nn.MaxPool1d(kernel_size=4, stride=4, padding=2),
        #     nn.Dropout(0.1),
        #
        #     nn.Conv1d(64, 128, kernel_size=8, padding=3),
        #     nn.BatchNorm1d(128),
        #     nn.ReLU(),
        #
        #     nn.Conv1d(128, 128, kernel_size=8, padding=3),
        #     nn.BatchNorm1d(128),
        #     nn.ReLU(),
        #
        #     nn.Conv1d(128, 128, kernel_size=8, padding=3),
        #     nn.BatchNorm1d(128),
        #     nn.ReLU(),
        #     nn.MaxPool1d(kernel_size=2, stride=2, padding=1),
        # )
        self.avg = nn.AdaptiveAvgPool1d(output_size=1)
        # self.fusion = nn.Linear(256, 128)

    def forward(self, x):
        batch = x.shape[0]
        spilt = x.shape[2]//10
        for i in range(10):
            tp = x[:, :, i * spilt:i * spilt + spilt]
            tp = tp.view(batch, 1, self.eeg_num, spilt)
            if i == 0:
                sequence = tp
                sequence = sequence
            else:
                sequence = torch.concat((sequence, tp), dim=1)

        sequence = sequence.view(-1, self.eeg_num, spilt)

        x1 = self.eeg_fe1(sequence)
        x1 = self.avg(x1).view(batch, 10, -1)
        # x2 = self.eeg_fe2(sequence)
        # x2 = self.avg(x2).view(batch, 10, -1)
        # x = self.fusion(torch.concat((x1, x2), dim=2))

        return x1


class TransformerEncoder(torch.nn.Module):
    def __init__(self):
        super(TransformerEncoder, self).__init__()
        self.n_head = 8
        self.d_model = 512
        self.layer_num = 3
        self.drop = 0.1
        self.encoder = MultiHeadAttentionBlock(self.d_model,
                                               self.layer_num,
                                               self.drop,
                                               self.n_head)

    def forward(self, x):
        return self.encoder(x)  # batch, 28, 512


class ClassifierMLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.dim_adjust = nn.Linear(5120, 256)
        # 共享特征层
        self.shared_layers = nn.Sequential(
            nn.Linear(256, 128),
            nn.Dropout(0.1),  # 提升Dropout
            nn.GELU(),
            nn.LayerNorm(128)
        )

        # 特异性分类头
        self.valence_head = nn.Sequential(
            nn.Linear(128, 64),
            nn.AlphaDropout(0.1),  # 适合GELU的dropout变体
            nn.GELU(),
            nn.Linear(64, 2, bias=False))

        self.arousal_head = nn.Sequential(
            nn.Linear(128, 64),
            nn.AlphaDropout(0.1),
            nn.GELU(),
            nn.Linear(64, 2, bias=False))

    def forward(self, x):
        batch = x.size(0)
        x = x.view(batch, -1)  # 展平
        x = self.dim_adjust(x)
        shared_feat = self.shared_layers(x)
        valence = self.valence_head(shared_feat)
        arousal = self.arousal_head(shared_feat)
        return valence, arousal  # 同时输出两个结果