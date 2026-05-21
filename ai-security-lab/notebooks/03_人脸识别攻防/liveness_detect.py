"""活体检测 —— 防御打印/视频重放攻击"""
import torch
from torch import nn

class LivenessDetector(nn.Module):
    """基于帧间差异的活体检测"""
    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(6, 32, 3, padding=1),  # 6通道 = 相邻2帧的RGB
            nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1),
            nn.ReLU(), nn.AdaptiveAvgPool2d((1,1)),
        )
        self.fc = nn.Linear(64, 2)  # 0=假体(静态/机械), 1=真人

    def forward(self, frame1, frame2):
        x = torch.cat([frame1, frame2], dim=1)
        f = self.encoder(x).squeeze()
        return self.fc(f)
