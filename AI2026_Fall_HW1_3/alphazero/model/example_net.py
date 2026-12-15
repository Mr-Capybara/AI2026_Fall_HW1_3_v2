import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from functools import reduce

from env.base_env import BaseGame

class BaseNetConfig:
    def __init__(
        self, 
        dropout:float = 0.3,
        linear_hidden:list[int] = [256, 128],
    ):
        self.linear_hidden = linear_hidden
        self.dropout = dropout
        
class MLPNet(nn.Module):
    def __init__(self, observation_size:tuple[int, int], action_space_size:int, config:BaseNetConfig, device:torch.device='cpu'):
        super().__init__()
        self.config = config
        self.device = device
        input_dim = observation_size[0] * observation_size[1] if len(observation_size) == 2 else observation_size[0]
        self.layer1 = nn.Linear(input_dim, config.linear_hidden[0])
        self.layer2 = nn.Linear(config.linear_hidden[0], config.linear_hidden[1])
        
        self.policy_head = nn.Linear(config.linear_hidden[1], action_space_size)
        self.value_head = nn.Linear(config.linear_hidden[1], 1)
        self.relu = nn.ReLU()
        self.to(device)

    def forward(self, x: torch.Tensor):
        #                                                         x: batch_size x board_x x board_y
        x = x.view(x.size(0), -1) # reshape tensor to 1d vectors, x.size(0) is batch size
        x = self.relu(self.layer1(x))
        x = self.relu(self.layer2(x))
        pi = self.policy_head(x)
        v = self.value_head(x)
        return F.log_softmax(pi, dim=1), torch.tanh(v)


class LinearModel(nn.Module):
    def __init__(self, observation_size:tuple[int, int], action_space_size:int, config:BaseNetConfig, device:torch.device='cpu'):
        super(LinearModel, self).__init__()
        
        self.action_size = action_space_size
        self.config = config
        self.device = device
        
        observation_size = reduce(lambda x, y: x*y , observation_size, 1)
        self.l_pi = nn.Linear(observation_size, action_space_size)
        self.l_v  = nn.Linear(observation_size, 1)
        self.to(device)
    
    def forward(self, s: torch.Tensor):
        #                                                           s: batch_size x board_x x board_y
        s = s.view(s.shape[0], -1)                                # s: batch_size x (board_x * board_y)
        pi = self.l_pi(s)
        v = self.l_v(s)
        return F.log_softmax(pi, dim=1), torch.tanh(v)
    
class ResNetConfig(BaseNetConfig):
    def __init__(self, channels:int = 64, n_blocks:int = 4, value_hidden:int = 64, dropout:float = 0.3):
        super().__init__(dropout=dropout)
        self.channels = channels
        self.n_blocks = n_blocks
        self.value_hidden = value_hidden


class ResBlock(nn.Module):
    def __init__(self, ch):
        super().__init__()
        self.conv1 = nn.Conv2d(ch, ch, 3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(ch)
        self.conv2 = nn.Conv2d(ch, ch, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(ch)

    def forward(self, x):
        y = F.relu(self.bn1(self.conv1(x)))
        y = self.bn2(self.conv2(y))
        return F.relu(x + y)


class MyNet(nn.Module):
    """小型残差卷积网络（AlphaGo Zero 结构的缩小版）。

    输入是当前行动方视角的棋盘（己方 1，对方 -1，空 0），
    先拆成 己方/对方/空点/全 1 四个平面，再经过卷积主干和两个输出头。
    """
    def __init__(self, observation_size:tuple[int, int], action_space_size:int, config:BaseNetConfig, device:torch.device='cpu'):
        super().__init__()
        self.config = config
        self.device = device
        assert len(observation_size) == 2, "MyNet 只支持 board 观测模式"
        self.n, self.m = observation_size
        ch = getattr(config, 'channels', 64)
        n_blocks = getattr(config, 'n_blocks', 4)
        v_hidden = getattr(config, 'value_hidden', 64)
        n_cells = self.n * self.m

        self.stem = nn.Sequential(
            nn.Conv2d(4, ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(ch),
            nn.ReLU(),
        )
        self.blocks = nn.Sequential(*[ResBlock(ch) for _ in range(n_blocks)])

        # 策略头：1x1 卷积降到 2 通道，再全连接到 50 个动作（含 pass）
        self.policy_conv = nn.Sequential(nn.Conv2d(ch, 2, 1, bias=False), nn.BatchNorm2d(2), nn.ReLU())
        self.policy_fc = nn.Linear(2 * n_cells, action_space_size)

        # 价值头：1x1 卷积降到 1 通道，全连接 + tanh
        self.value_conv = nn.Sequential(nn.Conv2d(ch, 1, 1, bias=False), nn.BatchNorm2d(1), nn.ReLU())
        self.value_fc1 = nn.Linear(n_cells, v_hidden)
        self.value_fc2 = nn.Linear(v_hidden, 1)
        self.dropout = nn.Dropout(getattr(config, 'dropout', 0.0))
        self.to(device)

    def make_planes(self, s):
        s = s.view(-1, self.n, self.m)
        own = (s > 0.5).float()
        opp = (s < -0.5).float()
        empty = 1.0 - own - opp
        # 全 1 平面让网络在零填充的情况下也能分辨棋盘边缘
        ones = torch.ones_like(own)
        return torch.stack([own, opp, empty, ones], dim=1)

    def forward(self, s: torch.Tensor):
        x = self.blocks(self.stem(self.make_planes(s)))

        p = self.policy_conv(x).flatten(1)
        pi = self.policy_fc(p)

        v = self.value_conv(x).flatten(1)
        v = self.dropout(F.relu(self.value_fc1(v)))
        v = self.value_fc2(v)
        return F.log_softmax(pi, dim=1), torch.tanh(v)
