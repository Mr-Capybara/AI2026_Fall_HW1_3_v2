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
    
class MyNet(nn.Module):
    def __init__(self, observation_size:tuple[int, int], action_space_size:int, config:BaseNetConfig, device:torch.device='cpu'):
        super().__init__()
        self.config = config
        self.device = device
        # 提示：
        # 1. 参考 MLPNet，定义特征提取部分、策略头和价值头。
        # 2. 若使用 Transformer，可以将每个棋盘位置作为一个 token，
        #    加入位置信息，再使用注意力机制提取特征。
        # 3. 必做题允许调用 nn.TransformerEncoderLayer、nn.TransformerEncoder；
        #    注意隐藏维度需要能被注意力头数整除。
        # 4. 网络层和可学习参数应在 __init__ 中定义。
        ########################
        # TODO: your code here #
        ########################
        self.to(device)
    
    def forward(self, s: torch.Tensor):
        # 提示：
        # 输入 s 的形状为 [batch_size, board_x, board_y]，
        # 已转换为当前行动方视角，不需要再次转换。
        # 提取特征后，分别通过策略头和价值头，输出格式参考 MLPNet：
        # - 策略：[batch_size, action_space_size]，返回 log_softmax 的结果。
        #   7×7 棋盘对应50个动作，包括49个落点和一个 pass。
        # - 价值：[batch_size, 1]，可用 tanh 将输出限制在 [-1, 1]。
        # 请注意 Transformer 内部的批次维与序列维顺序。
        ########################
        # TODO: your code here #
        return None, None
        ########################
