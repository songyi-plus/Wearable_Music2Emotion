import torch.nn as nn
import math
import torch

import torch.nn.functional as F
from einops import rearrange
from einops.layers.torch import Rearrange


class fNIRS_PatchEmbedding(nn.Module):
    def __init__(self,
                 num_channels: int = 24,
                 hid_channels: int = 40,
                 dropout: float = 0.3):
        super().__init__()

        # fNIRS时序特征提取（适配低频信号特性）
        self.shallownet = nn.Sequential(
            nn.Conv2d(1, hid_channels, (1, 15), (1, 2)),  # 长时序卷积核
            nn.Conv2d(hid_channels, hid_channels, (num_channels, 1)),  # 跨通道卷积
            nn.BatchNorm2d(hid_channels),
            nn.ELU(),
            nn.AvgPool2d((1, 30), (1, 10)),  # 更长的池化窗口
            nn.Dropout(dropout),
        )

        self.projection = nn.Sequential(
            nn.Conv2d(hid_channels, hid_channels, (1, 1)),
            Rearrange('b e (h) (w) -> b (h w) e'),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.shallownet(x)
        x = self.projection(x)
        return x



class PPG_PatchEmbedding(nn.Module):
    def __init__(self,
                 num_channels: int = 16,  # fNIRS通道数（默认8）
                 hid_channels: int = 40,
                 dropout: float = 0.3):
        super().__init__()

        # fNIRS时序特征提取（适配低频信号特性）
        self.shallownet = nn.Sequential(
            nn.Conv2d(1, hid_channels, (1, 15), (1, 2)),  # 长时序卷积核
            nn.Conv2d(hid_channels, hid_channels, (num_channels, 1)),  # 跨通道卷积
            nn.BatchNorm2d(hid_channels),
            nn.ELU(),
            nn.AvgPool2d((1, 30), (1, 10)),  # 更长的池化窗口
            nn.Dropout(dropout),
        )

        self.projection = nn.Sequential(
            nn.Conv2d(hid_channels, hid_channels, (1, 1)),
            Rearrange('b e (h) (w) -> b (h w) e'),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.shallownet(x)
        x = self.projection(x)
        return x



class CrossModalFusion(nn.Module):
    def __init__(self, eeg_dim: int, fnirs_dim: int, ppg_dim: int, fusion_dim: int = 256, hidden_dim: int = 40):
        super().__init__()
        # 模态对齐投影
        self.eeg_proj = nn.Sequential(
            nn.Linear(eeg_dim, fusion_dim),
            nn.LayerNorm(fusion_dim),
        )
        self.fnirs_proj = nn.Sequential(
            nn.Linear(fnirs_dim, fusion_dim),
            nn.LayerNorm(fusion_dim),
        )

        self.ppg_proj = nn.Sequential(
            nn.Linear(ppg_dim, fusion_dim),
            nn.LayerNorm(fusion_dim),
        )

        self.hidden = hidden_dim
        # 融合层

        self.fusion = nn.Sequential(
            nn.Linear(3 * self.hidden, hidden_dim),  # 输入应为拼接后的维度 2*fusion_dim
            nn.LayerNorm(hidden_dim),  # 核心改进：插入LayerNorm
            nn.Dropout(0.3),
            nn.GELU(),
        )

    def forward(self, eeg_feat, fnirs_feat, ppg_feat):
        # 维度对齐
        eeg_feat = eeg_feat.permute(0, 2, 1)
        fnirs_feat = fnirs_feat.permute(0, 2, 1)
        ppg_feat = ppg_feat.permute(0, 2, 1)

        eeg_feat = self.eeg_proj(eeg_feat)  # (B, N, D)
        fnirs_feat = self.fnirs_proj(fnirs_feat)
        ppg_feat = self.ppg_proj(ppg_feat)

        eeg = eeg_feat.permute(0, 2, 1)
        fnirs = fnirs_feat.permute(0, 2, 1)
        ppg = ppg_feat.permute(0, 2, 1)

        fused = self.fusion(torch.cat((eeg, fnirs, ppg), dim=-1))
        return fused

class PatchEmbedding(nn.Module):
    def __init__(self,
                 num_electrodes: int,
                 hid_channels: int = 40,
                 dropout: float = 0.5):
        # self.patch_size = patch_size
        super().__init__()

        self.shallownet = nn.Sequential(
            nn.Conv2d(1, hid_channels, (1, 25), (1, 1)),
            nn.Conv2d(hid_channels, hid_channels, (num_electrodes, 1), (1, 1)),
            nn.BatchNorm2d(hid_channels),
            nn.ELU(),
            nn.AvgPool2d(
                (1, 75), (1, 15)
            ),  # pooling acts as slicing to obtain 'patch' along the time dimension as in ViT
            nn.Dropout(dropout),
        )

        self.projection = nn.Sequential(
            nn.Conv2d(hid_channels, hid_channels, (1, 1), stride=(
                1, 1)),  # transpose, conv could enhance fiting ability slightly
            Rearrange('b e (h) (w) -> b (h w) e'),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, _, _, _ = x.shape
        x = self.shallownet(x)
        x = self.projection(x)
        return x


class MultiHeadAttention(nn.Module):
    def __init__(self, hid_channels: int, heads: int, dropout: float):
        super().__init__()
        self.hid_channels = hid_channels
        self.heads = heads
        self.keys = nn.Linear(hid_channels, hid_channels)
        self.queries = nn.Linear(hid_channels, hid_channels)
        self.values = nn.Linear(hid_channels, hid_channels)
        self.att_drop = nn.Dropout(dropout)
        self.projection = nn.Linear(hid_channels, hid_channels)

    def forward(self,
                x: torch.Tensor,
                mask: torch.Tensor = None) -> torch.Tensor:
        queries = rearrange(self.queries(x),
                            "b n (h d) -> b h n d",
                            h=self.heads)
        keys = rearrange(self.keys(x), "b n (h d) -> b h n d", h=self.heads)
        values = rearrange(self.values(x), "b n (h d) -> b h n d", h=self.heads)
        energy = torch.einsum('bhqd, bhkd -> bhqk', queries, keys)
        if mask is not None:
            fill_value = torch.finfo(torch.float32).min
            energy.mask_fill(~mask, fill_value)

        scaling = self.hid_channels**(1 / 2)
        att = F.softmax(energy / scaling, dim=-1)
        att = self.att_drop(att)
        out = torch.einsum('bhal, bhlv -> bhav ', att, values)
        out = rearrange(out, "b h n d -> b n (h d)")
        out = self.projection(out)
        return out


class ResidualAdd(nn.Module):
    def __init__(self, fn):
        super().__init__()
        self.fn = fn

    def forward(self, x: torch.Tensor, **kwargs) -> torch.Tensor:
        res = x
        x = self.fn(x, **kwargs)
        x += res
        return x


class FeedForwardBlock(nn.Sequential):
    def __init__(self,
                 hid_channels: int,
                 expansion: int = 4,
                 dropout: float = 0.):
        super().__init__(
            nn.Linear(hid_channels, expansion * hid_channels),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(expansion * hid_channels, hid_channels),
        )


class GELU(nn.Module):
    def forward(self, input: torch.Tensor) -> torch.Tensor:
        return input * 0.5 * (1.0 + torch.erf(input / math.sqrt(2.0)))


class TransformerEncoderBlock(nn.Sequential):
    def __init__(self, hid_channels: int, heads: int, dropout: float,
                 forward_expansion: int, forward_dropout: float):
        super().__init__(
            ResidualAdd(
                nn.Sequential(nn.LayerNorm(hid_channels),
                              MultiHeadAttention(hid_channels, heads, dropout),
                              nn.Dropout(dropout))),
            ResidualAdd(
                nn.Sequential(
                    nn.LayerNorm(hid_channels),
                    FeedForwardBlock(hid_channels,
                                     expansion=forward_expansion,
                                     dropout=forward_dropout),
                    nn.Dropout(dropout))))


class TransformerEncoder(nn.Sequential):
    def __init__(self,
                 depth: int,
                 hid_channels: int,
                 heads: int = 10,
                 dropout: float = 0.5,
                 forward_expansion: int = 4,
                 forward_dropout: float = 0.5):
        super().__init__(*[
            TransformerEncoderBlock(hid_channels=hid_channels,
                                    heads=heads,
                                    dropout=dropout,
                                    forward_expansion=forward_expansion,
                                    forward_dropout=forward_dropout)
            for _ in range(depth)
        ])


class MultiModalConformer(nn.Module):
    def __init__(self,
                 args,
                 num_electrodes: int = 2,
                 sampling_rate: int = 250,
                 num_fnirs: int = 16,
                 sampling_rate_fnirs: int = 25,
                 embed_dropout: float = 0.5,
                 hid_channels: int = 40,
                 depth: int = 6,
                 heads: int = 10,
                 dropout: float = 0.5,
                 forward_expansion: int = 4,
                 forward_dropout: float = 0.5,
                 cls_channels: int = 32,
                 cls_dropout: float = 0.5,
                 num_classes: int = 2,
                 ):
        super().__init__()
        self.args = args
        self.num_electrodes = num_electrodes
        self.sampling_rate = sampling_rate
        self.num_fnirs = 24
        self.num_ppg = 16
        self.sampling_rate_fnirs = sampling_rate_fnirs
        self.embed_dropout = embed_dropout
        self.hid_channels = hid_channels
        self.depth = depth
        self.heads = heads
        self.dropout = dropout
        self.forward_expansion = forward_expansion
        self.forward_dropout = forward_dropout
        self.cls_channels = cls_channels
        self.cls_dropout = cls_dropout
        self.num_classes = num_classes

        self.eeg_embd = PatchEmbedding(self.num_electrodes, hid_channels)
        self.fnirs_embd = fNIRS_PatchEmbedding(self.num_fnirs, hid_channels)
        self.ppg_embd = PPG_PatchEmbedding(self.num_ppg, hid_channels)

        self.fusion = CrossModalFusion(
            eeg_dim=self._get_eeg_feature_dim(),
            fnirs_dim=self._get_fnirs_feature_dim(),
            ppg_dim=self._get_ppg_feature_dim(),
            fusion_dim=self._get_eeg_feature_dim(),
            hidden_dim=self.hid_channels
        )
        self.encoder = TransformerEncoder(depth,
                                          hid_channels,
                                          heads=heads,
                                          dropout=dropout,
                                          forward_expansion=forward_expansion,
                                          forward_dropout=forward_dropout)

    def _get_eeg_feature_dim(self):
        mock_eeg = torch.zeros(1, 1, self.num_electrodes,
                               self.sampling_rate * self.args.duration)
        mock_eeg = self.eeg_embd(mock_eeg)
        return mock_eeg.shape[1]

    def _get_fnirs_feature_dim(self):
        mock_fnirs = torch.zeros(1, 1, self.num_fnirs,
                                 self.sampling_rate_fnirs * self.args.duration)
        mock_fnirs = self.fnirs_embd(mock_fnirs)
        return mock_fnirs.shape[1]

    def _get_ppg_feature_dim(self):
        mock_ppg = torch.zeros(1, 1, self.num_ppg,
                                 self.sampling_rate_fnirs * self.args.duration)
        mock_ppg = self.ppg_embd(mock_ppg)
        return mock_ppg.shape[1]

    def forward(self, eeg, fnirs, ppg):
        # print(eeg.shape, fnirs.shape)
        eeg = torch.unsqueeze(eeg, 1)  # (B,1,2,7500)
        eeg_feat = self.eeg_embd(eeg)

        fnirs = torch.unsqueeze(fnirs, 1)  # (B,1,8,600)
        fnirs_feat = self.fnirs_embd(fnirs)

        ppg = torch.unsqueeze(ppg, 1)  # (B,1,8,600)
        ppg_feat = self.ppg_embd(ppg)

        fused_feat = self.fusion(eeg_feat, fnirs_feat, ppg_feat)
        # print(fused_feat.shape)
        fused_feat = self.encoder(fused_feat)
        # print(fused_feat.shape)
        return fused_feat


class ClassifierMLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc = nn.Sequential(nn.Linear(494*40, 256),
                                nn.ELU(), nn.Dropout(0.1),)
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
            nn.Dropout(0.1),  # 适合GELU的dropout变体
            nn.GELU(),
            nn.Linear(64, 2, bias=False))

        self.arousal_head = nn.Sequential(
            nn.Linear(128, 64),
            nn.Dropout(0.1),
            nn.GELU(),
            nn.Linear(64, 2, bias=False))

    def forward(self, x):
        batch = x.size(0)
        x = x.view(batch, -1)
        x = self.fc(x)
        shared_feat = self.shared_layers(x)
        valence = self.valence_head(shared_feat)
        arousal = self.arousal_head(shared_feat)
        return valence, arousal


if __name__ == "__main__":
    # class Args:
    #     duration = 30  # 数据时长（秒）
    #     num_eeg_channels = 2
    #     num_fnirs_channels = 8
    #
    # device = torch.device(f"cuda:{0}" if torch.cuda.is_available() else "cpu")
    # model = MultiModalConformer(Args())
    # model = model.to(device)
    #
    # classifier = ClassifierMLP()
    # classifier = classifier.to(device)
    #
    # # 模拟输入（EEG: 2通道7500点，fNIRS:8通道600点）
    # eeg_input = torch.randn(4, 2, 7500).to(device)  # (batch, 2, 7500)
    # fnirs_input = torch.randn(4, 8, 300).to(device)  # (batch, 8, 600)
    #
    # fused = model(eeg_input, fnirs_input)
    # v, a = classifier(fused)
    # print(v, a)
    import numpy as np
    fnirs = np.load("/data/xbb/EEG2Music/data/segmented_fnirs/sub_1/block1_trial1.npy")
    eeg = np.load("/data/xbb/EEG2Music/data/Rating_GT/valid_spilt_30_window_0/1/data/0.npy")

    print(fnirs.shape)
    print(eeg.shape)

    # 1. raw data/ filter(0.1, 4) PPG --> relax
    # 2. raw data -> HbO HbR HbT filter (0.01, 0.1) vary    光强-光密度-血氧
    # 3. raw eeg data
    # 4. raw fnirs data





