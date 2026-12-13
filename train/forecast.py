"""Value14 Swift 与 Lite Policy 共享量化四线码表和走方视角。"""
from functools import cache, lru_cache, partial
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

SIZE = 13
DIRECTIONS = ((0, 1), (1, 0), (1, 1), (1, -1))
N = SIZE * SIZE
OFFSETS = (-4, -3, -2, -1, 1, 2, 3, 4)
SCALE = 1024
ORDER_SCALE = 256
WINDOWS = torch.tensor([
    [(r + i*dr)*SIZE + c + i*dc for i in range(5)]
    for dr, dc in DIRECTIONS for r in range(SIZE) for c in range(SIZE)
    if 0 <= r + 4*dr < SIZE and 0 <= c + 4*dc < SIZE
])


@lru_cache(maxsize=16)
def _window_links(batch):
    """把各盘的点和五连窗口分开编号。反向按点分组，保留原来的窗口顺序。"""
    offsets = torch.arange(batch)[:, None]
    cells = (WINDOWS + offsets[:, :, None] * N).reshape(-1, 5)
    flat = WINDOWS.flatten()
    windows = flat.argsort(stable=True) // 5
    counts = flat.bincount(minlength=N)
    starts = counts.cumsum(0) - counts
    return cells, (windows + offsets * len(WINDOWS)).flatten(), (starts + offsets * len(flat)).flatten()


@cache
def _dictionary():
    codes = torch.arange(4**8)
    places = 4 ** torch.arange(8)
    digits = codes[:, None] // places % 4
    edge = (digits == 3).int()
    valid = (edge[:, :4].diff() <= 0).all(1) & (edge[:, 4:].diff() >= 0).all(1)
    # 边界只能出现在两端。正反读法共享同一行，交换棋色另查一行。
    canonical = torch.where(valid, torch.minimum(codes, digits @ places.flip(0)), 0)
    keys, ids = canonical.unique(sorted=True, return_inverse=True)
    swap = ids[((keys & 0x5555) << 1) | ((keys & 0xAAAA) >> 1)]
    return ids, swap, digits[keys]


def _compile_lines(value):
    """仅转换原始权重时运行一次编码器，保留量化前的码表。"""
    digits = _dictionary()[2]
    windows = digits.unfold(1, 4, 1)
    features = [F.one_hot(digits, 4).flatten(1).float()]
    for color in (1, 2):
        clear = ((windows == color) | (windows == 0)).all(2)
        count = (windows == color).sum(2) * clear
        hist = F.one_hot(count, 5)[:, :, 1:].sum(1).float()
        features.extend((hist / 3, (hist > 0).float(), (hist >= 2).float()))
        if color == 1:
            prior = torch.stack((hist[:, 3] > 0, hist[:, 2] > 0, hist[:, 2] >= 2, hist[:, 1] >= 2), 1)
    x = F.linear(torch.cat(features, 1), value.pop("encoder.0.weight"), value.pop("encoder.0.bias"))
    x = F.linear(F.silu(x), value.pop("encoder.2.weight"))
    active = ((digits == 1) | (digits == 2)).any(1, keepdim=True)
    return (x + value.pop("detail") + F.pad(prior.float(), (0, 12)) * .45) * active + value.pop("offset")


class _SymmetricConv(nn.Module):
    def __init__(self, dilation):
        super().__init__()
        self.dilation = dilation
        self.weight = nn.Parameter(torch.randn(16, 16, 3) / 12)
        self.register_buffer("index", torch.tensor([[2, 1, 2], [1, 0, 1], [2, 1, 2]]), persistent=False)

    def forward(self, x):
        kernel = self.weight[:, :, self.index].contiguous(memory_format=torch.channels_last)
        return F.conv2d(x, kernel, dilation=self.dilation, padding=self.dilation)


class _Lite(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem = nn.Linear(35, 16)
        self.blocks = nn.ModuleList(
            nn.Sequential(nn.GroupNorm(8, 16), nn.SiLU(), _SymmetricConv(1),
                          nn.GroupNorm(8, 16), nn.SiLU(), _SymmetricConv(2))
            for _ in range(2)
        )
        self.policy = nn.Linear(16, 1, bias=False)

    def forward(self, active, occupancy):
        x = self.stem(torch.cat((active, occupancy), -1))
        x = x.view(len(x), SIZE, SIZE, 16).permute(0, 3, 1, 2)
        for block in self.blocks:
            x = x + block(x)
        spatial = x.flatten(2).transpose(1, 2)
        return self.policy(spatial).squeeze(-1), spatial


class _WindowPass(nn.Module):
    def __init__(self):
        super().__init__()
        self.message = nn.Sequential(nn.Linear(34, 32), nn.SiLU(), nn.Linear(32, 32))
        self.update = nn.Sequential(nn.Linear(64, 32), nn.SiLU())

    def forward(self, h, incidence, counts, free):
        sparse = h.device.type == "cpu" and torch.is_inference_mode_enabled()
        if sparse:
            cells, windows, starts = _window_links(len(h))
            pooled = F.embedding_bag(cells, h.flatten(0, 1), mode="sum").view(len(h), -1, h.size(2))
        else:
            pooled = incidence @ h
        msg = self.message(torch.cat((pooled / 5, counts / 4), -1)) * free
        if sparse:
            shared = F.embedding_bag(windows, msg.flatten(0, 1), starts, mode="sum").view_as(h)
        else:
            shared = incidence.T @ msg
        return h + self.update(torch.cat((h, shared / 5), -1))


class _Swift(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("incidence", torch.zeros(len(WINDOWS), N).scatter_(1, WINDOWS, 1.), persistent=False)
        self.norm = nn.LayerNorm(16)
        self.embed = nn.Sequential(nn.Linear(51, 32), nn.SiLU(), nn.Linear(32, 32), nn.SiLU())
        self.attack = _WindowPass()
        self.first = nn.Linear(32, 1, bias=False)
        self.intent = nn.Linear(32, 32)
        self.answer = _WindowPass()
        self.second = nn.Linear(32, 1, bias=False)
        self.attention = nn.Linear(32, 32)
        self.output = nn.Sequential(nn.Linear(165, 64), nn.SiLU(), nn.Linear(64, 32), nn.SiLU(), nn.Linear(32, 3))

    def forward(self, occupancy, raw, active, pooled, spatial, policy):
        empty = occupancy[:, :, 0]
        count = (~empty).sum(1, keepdim=True)
        counts = self.incidence @ occupancy[:, :, 1:].float()
        free = counts.amin(2, keepdim=True) == 0
        h = self.embed(torch.cat((active, self.norm(spatial), occupancy), 2))
        a = self.attack(h, self.incidence, counts, free)
        first = (policy + self.first(a).squeeze(-1)).masked_fill(~empty, -1e9)
        p = first.softmax(1) * empty
        # 估值内部的第二步预测按剩余空闲概率降权，不替换对外排序分。
        b = self.answer(a + self.intent(a)*p.unsqueeze(-1), self.incidence, counts, free)
        second = self.second(b).squeeze(-1) + (1 - p).clamp_min(1e-6).log()
        q = second.masked_fill(~empty, -1e9).softmax(1) * empty
        weight = self.attention(b).masked_fill(~empty.unsqueeze(-1), -1e9).softmax(1)
        masked = b * empty.unsqueeze(-1)
        return self.output(torch.cat((
            pooled.log1p(), raw.softmax(1), count / N, (count % 2).float(),
            (p.unsqueeze(-1)*a).sum(1), (q.unsqueeze(-1)*b).sum(1),
            (weight*masked).sum(1), masked.amax(1),
        ), 1))


class Forecast(nn.Module):
    """估值更新四线底座、读出和 Swift 修正头，策略沿用固定排序表并训练 Lite 塔。"""

    def __init__(self):
        super().__init__()
        ids, swap, _ = _dictionary()
        neighbors = torch.tensor([
            [[(r + k*dr)*SIZE + c + k*dc if 0 <= r+k*dr < SIZE and 0 <= c+k*dc < SIZE else N
              for k in OFFSETS] for dr, dc in DIRECTIONS]
            for r in range(SIZE) for c in range(SIZE)
        ])
        self.register_buffer("neighbors", neighbors, persistent=False)
        self.register_buffer("places", 4 ** torch.arange(8, dtype=torch.int32), persistent=False)
        self.register_buffer("ids", ids, persistent=False)
        self.register_buffer("swap", swap, persistent=False)
        self.lines = nn.Parameter(torch.zeros(len(swap), 16))
        self.register_buffer("order", torch.zeros(len(swap)))
        self.register_buffer("weight", torch.zeros(32))
        self.head = nn.Sequential(nn.Linear(32, 32), nn.ReLU(), nn.Linear(32, 3))
        self.tower = _Lite()
        self.correction = _Swift()

    @classmethod
    @torch.no_grad()
    def from_original(cls, path: Path):
        source = torch.load(path, map_location="cpu", weights_only=True)
        if source["kind"] != "swift":
            raise ValueError("需要 Value14 Swift 权重")
        state = {k.removeprefix("frozen."): v for k, v in source["state"].items()}
        value = {k[6:]: state.pop(k) for k in list(state) if k.startswith("value.")}
        if value.pop("base_scale").item() != 0:
            raise ValueError("四线底座必须独立估值")
        state["lines"] = _compile_lines(value)
        state["order"] = (state.pop("order.table") * ORDER_SCALE).clamp(-32768, 32767).round()
        state["weight"] = (state.pop("order.weight") * SCALE).clamp(-3072, 3072).round()
        model = cls()
        model.load_state_dict({**state, **value})
        return model.eval()

    def encode(self, stones, turns):
        cells = stones.to(device=self.lines.device, dtype=torch.uint8)
        white = turns.to(self.lines.device).view(-1, 1) == 2
        return torch.where(white & (cells != 0), 3 - cells, cells)

    def _quantized_lines(self):
        # 码表保存浮点主权重，累积不足一格的更新。前向与部署相同，反向直通舍入。
        scaled = (self.lines * SCALE).clamp(-4095, 4095)
        return (scaled + (scaled.round() - scaled).detach()) / SCALE

    @torch.no_grad()
    def cpu_inference(self):
        # 只在发布权重时合并双方特征和排序分，保持检查点格式不变。
        lines = self._quantized_lines()
        table = torch.cat((lines, lines[self.swap], self.order[:, None]), dim=1)
        return partial(self.joint, table=table)

    def joint(self, board, *, table=None, return_base=False):
        digits = F.pad(board, (0, 1), value=3)[:, self.neighbors]
        ids = self.ids[(digits * self.places).sum(3, dtype=torch.int32)]
        if table is not None:
            axes = F.embedding_bag(ids.reshape(-1, 4), table, mode="sum").view(len(board), N, 33)
            active, order = axes[:, :, :32].relu(), axes[:, :, 32]
        else:
            pair = torch.stack((ids, self.swap[ids]), -1)
            axes = self._quantized_lines().index_select(0, pair.flatten()).view(len(board), N, 4, 32)
            active, order = axes.sum(2).relu(), self.order[ids].sum(2)
        occupancy = torch.stack([board == i for i in range(3)], -1)
        pooled = (active.square() * occupancy[:, :, :1]).sum(1)
        raw = self.head(pooled)
        # 排序只读取底座，策略梯度不回写码表。整数点积向零截断与原生排序一致。
        policy_features = active.detach()
        dot = ((policy_features * SCALE).int() * self.weight.int()).sum(-1, dtype=torch.int32)
        cross = torch.div(dot, SCALE*SCALE // ORDER_SCALE, rounding_mode="trunc")
        base = (order + cross) / ORDER_SCALE
        delta, spatial = self.tower(policy_features, occupancy)
        policy = (base + delta).masked_fill(board != 0, -1e9)
        wdl = raw + self.correction(occupancy, raw, active, pooled, spatial, policy)
        return (wdl, policy, raw) if return_base else (wdl, policy)

    def forward(self, board):
        return self.joint(board)[0]
