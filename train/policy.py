from collections.abc import Callable, Mapping
from copy import deepcopy

import torch
from torch import nn
from torch.nn import functional as F

from .value import SIZE


def policy_planes(stones: torch.Tensor, to_move: torch.Tensor) -> torch.Tensor:
    turn = to_move[:, None]
    return torch.stack((stones == turn, stones == 3 - turn), dim=1).float()


class PolicyNetwork(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        channels = 32
        self.trunk = nn.Sequential(
            nn.Conv2d(2, channels, 3, padding=1), nn.ReLU(),
            nn.Conv2d(channels, channels, 3, padding=1), nn.ReLU(),
            nn.Conv2d(channels, channels, 3, padding=2, dilation=2, groups=channels), nn.ReLU(),
        )
        self.moves = nn.Conv2d(channels, 1, 1)

    def forward(self, planes: torch.Tensor) -> torch.Tensor:
        features = self.trunk(planes.reshape(-1, 2, SIZE, SIZE))
        return self.moves(features).flatten(1)

    def cpu_inference(self) -> Callable[[torch.Tensor], torch.Tensor]:
        if self.moves.weight.device.type != "cpu":
            return self
        trunk = deepcopy(self.trunk).eval().to(memory_format=torch.channels_last).requires_grad_(False)
        move_weight = self.moves.weight.detach().flatten(1).clone()
        move_bias = self.moves.bias.detach().clone()

        def forward(planes: torch.Tensor) -> torch.Tensor:
            board = planes.reshape(-1, 2, SIZE, SIZE).contiguous(memory_format=torch.channels_last)
            features = trunk(board).permute(0, 2, 3, 1)
            return F.linear(features, move_weight, move_bias).reshape(-1, SIZE * SIZE)

        return forward


def policy_from_weights(weights: Mapping[str, torch.Tensor]) -> PolicyNetwork:
    policy = PolicyNetwork()
    policy.load_state_dict(weights)
    return policy
