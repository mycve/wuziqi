from collections.abc import Callable, Mapping
from copy import deepcopy

import torch
from torch import nn
from torch.nn import functional as F

from .value import SIZE


def policy_planes(stones: torch.Tensor, to_move: torch.Tensor) -> torch.Tensor:
    turn = to_move[:, None]
    return torch.stack((stones == turn, stones == 3 - turn), dim=1).float()


class ConvPolicy(nn.Module):
    def __init__(self, trunk: nn.Sequential, channels: int) -> None:
        super().__init__()
        self.trunk = trunk
        self.moves = nn.Conv2d(channels, 1, 1)

    def forward(self, planes: torch.Tensor) -> torch.Tensor:
        features = self.trunk(planes.reshape(-1, 2, SIZE, SIZE))
        return self.moves(features).flatten(1)

    def cpu_inference(self) -> Callable[[torch.Tensor], torch.Tensor]:
        if self.moves.weight.device.type != "cpu":
            return self
        trunk = deepcopy(self.trunk).to(memory_format=torch.channels_last).eval().requires_grad_(False)
        move_weight = self.moves.weight.detach().flatten(1).clone()
        move_bias = self.moves.bias.detach().clone()

        def forward(planes: torch.Tensor) -> torch.Tensor:
            board = planes.reshape(-1, 2, SIZE, SIZE).contiguous(memory_format=torch.channels_last)
            features = trunk(board).permute(0, 2, 3, 1)
            return F.linear(features, move_weight, move_bias).reshape(-1, SIZE * SIZE)

        return forward


class PolicyNetwork(ConvPolicy):
    def __init__(self, *, channels: int = 24, groups: int = 1) -> None:
        mix_channels = (nn.Conv2d(channels, channels, 1), nn.ReLU()) if groups > 1 else ()
        trunk = nn.Sequential(
            nn.Conv2d(2, channels, 3, padding=1), nn.ReLU(),
            nn.Conv2d(channels, channels, 3, padding=1, groups=groups), nn.ReLU(),
            *mix_channels,
            # Two preceding 3×3 layers make the 9×9 receptive field contiguous.
            nn.Conv2d(channels, channels, 3, padding=2, dilation=2, groups=channels), nn.ReLU(),
        )
        super().__init__(trunk, channels)

    @classmethod
    def from_weights(cls, weights: Mapping[str, torch.Tensor]) -> "PolicyNetwork":
        channels, channels_per_group = weights["trunk.2.weight"].shape[:2]
        model = cls(channels=channels, groups=channels // channels_per_group)
        model.load_state_dict(weights)
        return model


class PolicyResidualBlock(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        bottleneck = channels // 2
        self.conv = nn.Sequential(
            nn.Conv2d(channels, bottleneck, 1), nn.ReLU(),
            nn.Conv2d(bottleneck, bottleneck, 3, padding=1), nn.ReLU(),
            nn.Conv2d(bottleneck, channels, 1),
        )

    def forward(self, planes: torch.Tensor) -> torch.Tensor:
        return (planes + self.conv(planes)).relu()


class PolicyBoardContext(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.context = nn.Sequential(
            nn.Linear(9 * channels, channels // 2), nn.ReLU(),
            nn.Linear(channels // 2, channels),
        )

    def forward(self, planes: torch.Tensor) -> torch.Tensor:
        regions = F.adaptive_avg_pool2d(planes, (3, 3)).flatten(1)
        return (planes + self.context(regions)[:, :, None, None]).relu()


class RootPolicyNetwork(ConvPolicy):
    def __init__(self) -> None:
        channels = 128
        trunk = nn.Sequential(
            nn.Conv2d(2, channels, 3, padding=1), nn.ReLU(),
            PolicyResidualBlock(channels), PolicyResidualBlock(channels),
            PolicyBoardContext(channels),
            *(PolicyResidualBlock(channels) for _ in range(3)),
        )
        super().__init__(trunk, channels)


class SplitPolicyNetwork(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.leaf = PolicyNetwork(channels=32)
        self.root = RootPolicyNetwork()

    def forward(self, planes: torch.Tensor) -> torch.Tensor:
        return self.leaf(planes)

    def cpu_inference(self) -> Callable[[torch.Tensor], torch.Tensor]:
        return self.leaf.cpu_inference()


ConvolutionPolicy = PolicyNetwork | SplitPolicyNetwork


def policy_from_weights(weights: Mapping[str, torch.Tensor]) -> ConvolutionPolicy:
    if "root.moves.weight" in weights:
        policy = SplitPolicyNetwork()
        policy.load_state_dict(weights)
        return policy
    return PolicyNetwork.from_weights(weights)
