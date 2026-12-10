from collections.abc import Callable, Mapping
from copy import deepcopy

import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils import parametrize

from .value import SIZE


def policy_planes(stones: torch.Tensor, to_move: torch.Tensor) -> torch.Tensor:
    turn = to_move[:, None]
    return torch.stack((stones == turn, stones == 3 - turn), dim=1).float()


class D4Kernel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.register_buffer("orbits", torch.tensor([2, 1, 2, 1, 0, 1, 2, 1, 2]), persistent=False)

    def forward(self, weight: torch.Tensor) -> torch.Tensor:
        return weight.index_select(-1, self.orbits).unflatten(-1, (3, 3))

    def right_inverse(self, weight: torch.Tensor) -> torch.Tensor:
        flat = weight.flatten(-2)
        return torch.stack((flat[..., 4], flat[..., 1], flat[..., 0]), dim=-1)


class ConvPolicy(nn.Module):
    def __init__(self, trunk: nn.Sequential, channels: int, *, d4: bool = False) -> None:
        super().__init__()
        self.trunk = trunk
        self.moves = nn.Conv2d(channels, 1, 1)
        if d4:
            for layer in trunk.modules():
                if isinstance(layer, nn.Conv2d) and layer.kernel_size == (3, 3):
                    parametrize.register_parametrization(layer, "weight", D4Kernel(), unsafe=True)

    def forward(self, planes: torch.Tensor) -> torch.Tensor:
        features = self.trunk(planes.reshape(-1, 2, SIZE, SIZE))
        return self.moves(features).flatten(1)

    def cpu_inference(self) -> Callable[[torch.Tensor], torch.Tensor]:
        if self.moves.weight.device.type != "cpu":
            return self
        trunk = deepcopy(self.trunk).eval()
        for name, layer in list(trunk.named_modules()):
            if parametrize.is_parametrized(layer, "weight"):
                baked = nn.Conv2d(layer.in_channels, layer.out_channels, layer.kernel_size,
                                  stride=layer.stride, padding=layer.padding, dilation=layer.dilation,
                                  groups=layer.groups, bias=layer.bias is not None, dtype=layer.weight.dtype)
                with torch.no_grad():
                    baked.weight.copy_(layer.weight)
                    if baked.bias is not None:
                        baked.bias.copy_(layer.bias)
                trunk.set_submodule(name, baked)
        trunk.to(memory_format=torch.channels_last).requires_grad_(False)
        move_weight = self.moves.weight.detach().flatten(1).clone()
        move_bias = self.moves.bias.detach().clone()

        def forward(planes: torch.Tensor) -> torch.Tensor:
            board = planes.reshape(-1, 2, SIZE, SIZE).contiguous(memory_format=torch.channels_last)
            features = trunk(board).permute(0, 2, 3, 1)
            return F.linear(features, move_weight, move_bias).reshape(-1, SIZE * SIZE)

        return forward


class PolicyNetwork(ConvPolicy):
    def __init__(self, *, channels: int = 24, groups: int = 1, d4: bool = False) -> None:
        mix_channels = (nn.Conv2d(channels, channels, 1), nn.ReLU()) if groups > 1 else ()
        trunk = nn.Sequential(
            nn.Conv2d(2, channels, 3, padding=1), nn.ReLU(),
            nn.Conv2d(channels, channels, 3, padding=1, groups=groups), nn.ReLU(),
            *mix_channels,
            # Two preceding 3×3 layers make the 9×9 receptive field contiguous.
            nn.Conv2d(channels, channels, 3, padding=2, dilation=2, groups=channels), nn.ReLU(),
        )
        super().__init__(trunk, channels, d4=d4)

    @classmethod
    def from_weights(cls, weights: Mapping[str, torch.Tensor]) -> "PolicyNetwork":
        channels, channels_per_group = weights["trunk.2.weight"].shape[:2]
        model = cls(channels=channels, groups=channels // channels_per_group)
        model.load_state_dict(weights)
        return model


class PolicyResidualBlock(nn.Module):
    def __init__(self, channels: int, *, dilation: int = 1) -> None:
        super().__init__()
        bottleneck = channels // 2
        self.conv = nn.Sequential(
            nn.Conv2d(channels, bottleneck, 1), nn.ReLU(),
            nn.Conv2d(bottleneck, bottleneck, 3, padding=dilation, dilation=dilation), nn.ReLU(),
            nn.Conv2d(bottleneck, channels, 1),
        )

    def forward(self, planes: torch.Tensor) -> torch.Tensor:
        return (planes + self.conv(planes)).relu()


class DilatedPolicyNetwork(ConvPolicy):
    def __init__(self) -> None:
        channels = 48
        trunk = nn.Sequential(
            nn.Conv2d(2, channels, 3, padding=1), nn.ReLU(),
            *(PolicyResidualBlock(channels, dilation=1 + index % 2) for index in range(8)),
        )
        super().__init__(trunk, channels)


class PolicyBoardContext(nn.Module):
    def __init__(self, channels: int, *, d4: bool) -> None:
        super().__init__()
        self.d4 = d4
        self.context = nn.Sequential(
            nn.Linear((3 if d4 else 9) * channels, channels // 2), nn.ReLU(),
            nn.Linear(channels // 2, channels),
        )

    def forward(self, planes: torch.Tensor) -> torch.Tensor:
        regions = F.adaptive_avg_pool2d(planes, (3, 3)).flatten(2)
        if self.d4:
            edges = regions[..., (1, 3, 5, 7)].mean(-1)
            corners = regions[..., (0, 2, 6, 8)].mean(-1)
            regions = torch.stack((regions[..., 4], edges, corners), dim=-1)
        regions = regions.flatten(1)
        return (planes + self.context(regions)[:, :, None, None]).relu()


class RootPolicyNetwork(ConvPolicy):
    def __init__(self, *, d4: bool = False) -> None:
        channels = 128
        trunk = nn.Sequential(
            nn.Conv2d(2, channels, 3, padding=1), nn.ReLU(),
            PolicyResidualBlock(channels), PolicyResidualBlock(channels),
            PolicyBoardContext(channels, d4=d4),
            *(PolicyResidualBlock(channels) for _ in range(3)),
        )
        super().__init__(trunk, channels, d4=d4)


class SplitPolicyNetwork(nn.Module):
    def __init__(self, *, d4: bool = False) -> None:
        super().__init__()
        self.leaf = PolicyNetwork(channels=32, d4=d4)
        self.root = RootPolicyNetwork(d4=d4)

    def forward(self, planes: torch.Tensor) -> torch.Tensor:
        return self.leaf(planes)

    def cpu_inference(self) -> Callable[[torch.Tensor], torch.Tensor]:
        return self.leaf.cpu_inference()


ConvolutionPolicy = ConvPolicy | SplitPolicyNetwork


def policy_from_weights(weights: Mapping[str, torch.Tensor]) -> ConvolutionPolicy:
    if "root.moves.weight" in weights:
        policy = SplitPolicyNetwork(d4="root.trunk.0.parametrizations.weight.original" in weights)
        policy.load_state_dict(weights)
        return policy
    if "trunk.9.conv.4.weight" in weights:
        policy = DilatedPolicyNetwork()
        policy.load_state_dict(weights)
        return policy
    return PolicyNetwork.from_weights(weights)
