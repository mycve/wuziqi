import argparse
from collections import deque
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
from copy import deepcopy
from dataclasses import asdict
from hashlib import file_digest
import json
from math import isfinite, log
from multiprocessing import get_context
from pathlib import Path
from random import Random
from statistics import mean
from subprocess import CalledProcessError
from tempfile import TemporaryDirectory
from time import perf_counter, process_time

import torch
from torch.nn import functional as F

from .forecast import Forecast
from .mcts import Mcts
from .policy import PolicyNetwork, load_networks, network_weights, policy_planes
from .replay import Replay, Sample, read_samples
from .rules import CELL_COUNT, Rules
from .run_config import EarlyStopConfig, RunConfig
from .selfplay_games import (
    STREAM_GAMES_PER_WORKER, Game, PublishedWeights, collect_games, collect_parallel_games,
    configure_worker, stream_games, summarize_games, write_games,
)
from .selfplay_pipeline import SelfplayPipeline, output_lock
from .value import ValueNetwork

RoundMetrics = dict[str, str | int | float | None | dict[str, float | None]]
LEARNING_RATE = 0.0005
MIN_LEARNING_RATE = 0.00005
LEARNING_RATE_DECAY = 0.5 ** (1 / 100)
LITE_WEIGHTS = Path(__file__).resolve().parents[1] / "models" / "value14-lite.pt"
BASE_RATE_SCALE = 0.35
VALUE_TARGET = "wdl_td_lambda_pair_ema"


class TrainingPlateau:
    def __init__(self, config: EarlyStopConfig) -> None:
        self.config = config
        self.losses: deque[float] = deque(maxlen=config.window)
        self.average: float | None = None
        self.best: float | None = None
        self.best_round: int | None = None
        self.stale_rounds = 0

    @property
    def stopped(self) -> bool:
        return self.stale_rounds >= self.config.patience

    def observe(self, index: int, loss: float) -> None:
        self.losses.append(loss)
        if len(self.losses) < self.config.window:
            return
        self.average = mean(self.losses)
        if self.best is None or (
            self.average < self.best and self.best - self.average >= self.config.min_delta
        ):
            self.best = self.average
            self.best_round = index
            self.stale_rounds = 0
        else:
            self.stale_rounds += 1


def outcome_logit(wdl: torch.Tensor) -> torch.Tensor:
    """和棋各计半分，直接由三个 logits 计算得分率的对数几率。"""
    win, draw, loss = wdl.unbind(-1)
    half_draw = draw - log(2)
    return torch.logaddexp(win, half_draw) - torch.logaddexp(loss, half_draw)


@torch.no_grad()
def update_teacher(teacher: Forecast, value: Forecast, positions: int, capacity: int) -> None:
    # 以经验池换新一遍为半衰期，改变每轮局数不改变历史权重的衰减速度。
    rate = 1 - 0.5 ** (positions / capacity)
    for old, new in zip(teacher.parameters(), value.parameters(), strict=True):
        old.lerp_(new, rate)


class ValueLossMeter:
    """按原局面数汇总。只在轮末把分项传回 CPU，避免每项同步一次。"""

    def __init__(self) -> None:
        self.count = 0
        self.keys: tuple[str, ...] = ()
        self.totals = None

    @torch.no_grad()
    def add(self, n: int, parts: dict[str, torch.Tensor]) -> None:
        if not self.keys:
            self.keys = tuple(parts)
            self.totals = next(iter(parts.values())).new_zeros(len(parts), dtype=torch.float64)
        self.totals.add_(torch.stack([parts[k] for k in self.keys]), alpha=n)
        self.count += n

    def metrics(self, prefix: str = "") -> RoundMetrics:
        parts = dict(zip(self.keys, (self.totals / self.count).tolist(), strict=True))
        return {
            prefix + "value_terminal_loss": parts.pop("full_ce"),
            prefix + "value_base_terminal_loss": parts.pop("base_ce"),
            prefix + "value_loss_parts": parts,
        }


def forecast_losses(
    value: Forecast, boards: torch.Tensor, batch: list[Sample], wdl: torch.Tensor,
    visits: torch.Tensor, teacher: Forecast | None = None,
    meter: ValueLossMeter | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    n = len(batch)
    # 两个同根后继都由对手走，落下的己子在对手视角中编码为 2。
    pairs = [(i, *sample.pair) for i, sample in enumerate(batch) if sample.pair is not None]
    if pairs:
        rows, good, bad, gaps = zip(*pairs)
        idx = torch.tensor(rows, device=boards.device)
        moves = torch.tensor([good, bad], device=boards.device).T.reshape(-1, 1)
        parents = boards.index_select(0, idx)
        children = torch.where(parents == 0, 0, 3 - parents).repeat_interleave(2, dim=0)
        boards = torch.cat((boards, children.scatter_(1, moves, 2)))
        margin = torch.tensor(gaps, device=boards.device).clamp_max(0.35)
    if teacher is not None:
        # 在学生前向前释放教师的中间结果。候选后继也使用同一套走方视角。
        with torch.no_grad():
            prior, moves = teacher.joint(boards)
            prior = prior.softmax(1)
            moves = moves[:n].softmax(1)
    full, policy, base = value.joint(boards, return_base=True)
    # 两个估值头共享目标，深搜使用的四线头也直接学习候选分差。
    td = full.new_tensor([s.td if s.td is not None else -1.0 for s in batch])
    has_td = td >= 0
    td = td.clamp_min(0)
    parts = {}

    def objective(logits: torch.Tensor, name: str, weight: float) -> torch.Tensor:
        terminal = F.cross_entropy(logits[:n], wdl, reduction="none")
        score = outcome_logit(logits)
        search = 0.35 * F.binary_cross_entropy_with_logits(score[:n], td, reduction="none")
        loss = torch.where(has_td, 0.65 * terminal + search, terminal).mean()
        if pairs:
            # 从子局得分翻回父方。只惩罚分差不足，避免压低已经分清的正确着法。
            opponent = score[n:].sigmoid().view(-1, 2)
            advantage = opponent[:, 1] - opponent[:, 0]
            shortfall = (margin - advantage).relu()
            rank = 0.25 * shortfall.square().sum() / max(len(pairs), n / 8)
        if meter is not None:
            with torch.no_grad():
                # 旧版终局 CE 不加权。分项单独记实际贡献，缺 TD 时该样本全部计入终局。
                parts[name + "_ce"] = terminal.mean()
                td_part = torch.where(has_td, search, 0.0).mean()
                parts[name + "_terminal"] = weight * (loss - td_part)
                parts[name + "_td"] = weight * td_part
                parts[name + "_pair"] = weight * rank if pairs else loss.new_zeros(())
        return weight * (loss + rank if pairs else loss)

    move_loss = F.cross_entropy(policy[:n], visits)
    value_loss = objective(full, "full", 1.0) + objective(base, "base", 0.25)
    if teacher is not None:
        # 底座和修正头同时更新时，约束最终分布，避免同一个偏差被修正两次。
        parts["full_kl"] = 4 * F.kl_div(full.log_softmax(1), prior, reduction="batchmean")
        parts["base_kl"] = 0.25 * F.kl_div(base.log_softmax(1), prior, reduction="batchmean")
        value_loss += parts["full_kl"]
        value_loss += parts["base_kl"]
        move_loss += F.kl_div(policy[:n].log_softmax(1), moves, reduction="batchmean")
    if meter is not None:
        meter.add(n, parts)
    return move_loss, value_loss


def batch_losses(
    policy: torch.nn.Module, value: ValueNetwork | Forecast, batch: list[Sample],
    teacher: Forecast | None = None,
    meter: ValueLossMeter | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    stones = torch.tensor([sample.stones for sample in batch])
    turns = torch.tensor([sample.to_move for sample in batch])
    visits = torch.tensor([s.visits for s in batch], dtype=torch.float32)
    target_policy = visits / visits.sum(dim=1, keepdim=True)
    wdl = torch.tensor([s.wdl for s in batch])
    features = value.encode(stones, turns)
    device = features.device
    if isinstance(value, Forecast):
        return forecast_losses(value, features, batch, wdl.to(device), target_policy.to(device), teacher, meter)
    logits = policy(policy_planes(stones, turns).to(device))
    value_loss = F.cross_entropy(value(features), wdl.to(device))
    move_loss = F.cross_entropy(
        logits.masked_fill((stones != 0).to(device), torch.finfo(logits.dtype).min), target_policy.to(device),
    )
    return move_loss, value_loss


def train_batch(
    policy: torch.nn.Module,
    value: ValueNetwork | Forecast,
    policy_optimizer: torch.optim.Optimizer,
    value_optimizer: torch.optim.Optimizer,
    batch: list[Sample],
    teacher: Forecast | None = None,
    meter: ValueLossMeter | None = None,
) -> tuple[float, float]:
    move_loss, value_loss = batch_losses(policy, value, batch, teacher, meter)
    policy_optimizer.zero_grad()
    value_optimizer.zero_grad()
    (move_loss + value_loss).backward()
    losses = tuple(torch.stack((move_loss.detach(), value_loss.detach())).tolist())
    if not all(map(isfinite, losses)):
        raise RuntimeError(f"non-finite training loss: {losses}")
    policy_optimizer.step()
    value_optimizer.step()
    return losses


@torch.inference_mode()
def validate(
    policy: torch.nn.Module, value: ValueNetwork | Forecast, samples: list[Sample], batch_size: int,
    meter: ValueLossMeter | None = None,
) -> tuple[float, float]:
    policy.eval()
    value.eval()
    move_sum = value_sum = 0.0
    for index in range(0, len(samples), batch_size):
        batch = samples[index : index + batch_size]
        move, wdl = batch_losses(policy, value, batch, meter=meter)
        move_sum += move.item() * len(batch)
        value_sum += wdl.item() * len(batch)
    return move_sum / len(samples), value_sum / len(samples)


def select_openings(
    pool: list[tuple[int, ...]], fraction: float, games: int, rng: Random,
) -> list[tuple[int, ...]] | None:
    if not pool:
        return None
    openings = [()] * games
    for slot in rng.sample(range(games), round(fraction * games)):
        openings[slot] = rng.choice(pool)
    return openings


def round_seeds(config: RunConfig, index: int) -> tuple[Random, list[int]]:
    rng = Random(f"{config.seed}:{index}")
    return rng, [rng.getrandbits(64) for _ in range(config.games)]


def validation_samples(
    path: Path, gather_games: Callable[..., tuple[list[Game], float]],
    config: RunConfig, has_history: bool,
    opening_pool: list[tuple[int, ...]],
) -> list[Sample]:
    if config.validation_games == 0:
        return []
    if not path.is_file():
        if has_history:
            raise FileNotFoundError(f"fixed validation set is missing: {path}")
        rng = Random(f"{config.seed}:validation")
        seeds = [rng.getrandbits(64) for _ in range(config.validation_games)]
        print(f"Generating {len(seeds)} held-out games for fixed validation", flush=True)
        openings = select_openings(
            opening_pool, config.opening_fraction, len(seeds), Random(f"{config.seed}:validation:openings"),
        )
        games, _ = gather_games(seeds, openings=openings)
        with TemporaryDirectory(dir=path.parent) as temporary:
            staged = Path(temporary) / path.name
            write_games(staged, games)
            staged.rename(path)
    samples = list(read_samples(path))
    if not samples:
        raise ValueError(f"validation set is empty: {path}")
    return samples


def save_round(
    output: Path,
    games: list[Game] | Path,
    metrics: RoundMetrics,
    policy: torch.nn.Module,
    value: ValueNetwork | Forecast,
    policy_optimizer: torch.optim.Optimizer,
    value_optimizer: torch.optim.Optimizer,
    budget: tuple[float, float] | None = None,
    *,
    teacher: Forecast | None = None,
) -> bool:
    with TemporaryDirectory(dir=output.parent) as temporary:
        stage = Path(temporary) / "round"
        stage.mkdir()
        records = stage / "games.jsonl"
        if isinstance(games, Path):
            records.hardlink_to(games)
        else:
            write_games(records, games)
        policy_weights, value_weights = network_weights(policy, value)
        if policy_weights:
            torch.save(policy_weights, stage / "policy.pt")
        torch.save(value_weights, stage / "value.pt")
        states = {"policy": policy_optimizer.state_dict(), "value": value_optimizer.state_dict()}
        if teacher is not None:
            states["teacher"] = teacher.state_dict()
        torch.save(states, stage / "optimizers.pt")
        if budget is not None:
            started, deadline = budget
            metrics["budget_elapsed_seconds"] = perf_counter() - started
            if perf_counter() >= deadline:
                return False
        (stage / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
        if budget is not None and perf_counter() >= budget[1]:
            return False
        if output.exists():
            raise FileExistsError(output)
        stage.rename(output)
        return True


def main() -> None:
    parser = argparse.ArgumentParser(description="Run AlphaZero self-play and train Policy and Value")
    parser.add_argument("--config", type=Path, required=True, help="TOML configuration file")
    try:
        config = RunConfig.load(parser.parse_args().config)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    config.output.mkdir(parents=True, exist_ok=True)
    try:
        with output_lock(config.output):
            run(config, parser)
    except KeyboardInterrupt:
        print("已停止。已保存的检查点和待训练棋谱可用于续训。", flush=True)


def run(config: RunConfig, parser: argparse.ArgumentParser) -> None:
    completed = sorted(
        (int(folder.name[6:]), folder, json.loads((folder / "metrics.json").read_text(encoding="utf-8")))
        for folder in config.output.glob("round-*")
        if folder.is_dir() and folder.name[6:].isascii() and folder.name[6:].isdigit()
    )
    timed = config.max_training_seconds is not None
    continuous = not timed
    if timed and any((config.output / "pending").glob("round-*/games.jsonl")):
        parser.error("max_training_seconds cannot consume pending batches from continuous self-play")
    progress = TrainingPlateau(config.early_stop)
    for index, _, metrics in completed:
        if config.policy == "lite" and metrics.get("value_target") != VALUE_TARGET:
            continue
        if index >= config.early_stop_start_round and metrics.get("policy_kind", "cnn") == config.policy:
            progress.observe(index, metrics["policy_loss"] + metrics["value_loss"])
    opening_pool = []
    if config.opening_pool is not None:
        rows = json.loads(config.opening_pool.read_text(encoding="utf-8"))
        if not isinstance(rows, list) or not rows or any(
            not isinstance(row, list) or not 1 <= len(row) < CELL_COUNT
            or any(type(cell) is not int or not 0 <= cell < CELL_COUNT for cell in row)
            for row in rows
        ):
            parser.error("opening_pool must be a nonempty JSON list of legal move sequences")
        opening_pool = [tuple(row) for row in rows]
    if completed:
        latest_round = completed[-1][0]
        if config.max_rounds is not None and latest_round >= config.max_rounds:
            print_round_limit(latest_round)
            return

    try:
        rules_lib = config.training_rules_library()
    except (OSError, ValueError, CalledProcessError) as error:
        parser.error(str(error))
    if not rules_lib.is_file():
        parser.error(f"Rust rules library missing: {rules_lib}")
    with rules_lib.open("rb") as source:
        rules_sha256 = file_digest(source, "sha256").hexdigest()

    max_games = max(config.games, config.validation_games)
    workers = config.selfplay_workers if continuous else min(config.selfplay_workers, max_games)
    use_pool = workers > 1 or continuous
    coordinator_slots = workers if use_pool else max_games

    torch.set_num_threads(config.torch_threads)
    torch.manual_seed(config.seed)
    lite = config.policy == "lite"
    if completed or lite:
        policy, value = load_networks(completed[-1][1] if completed else config.initial_weights or LITE_WEIGHTS)
        if isinstance(value, Forecast) != lite:
            parser.error("训练网络与已有检查点不一致，请为新网络指定独立的 output 目录")
    else:
        policy, value = PolicyNetwork(), ValueNetwork()
    if config.training_device == "cuda" and not torch.cuda.is_available():
        parser.error("training_device = cuda requires an available CUDA device")
    inference_policy, inference_value = policy, value
    if config.training_device == "cuda":
        if config.cuda_memory_limit_mb is not None:
            limit = config.cuda_memory_limit_mb * 1024**2
            free, total = torch.cuda.mem_get_info()
            if limit > free:
                parser.error(f"CUDA has only {free // 1024**2} MiB free for the configured allocator limit")
            torch.cuda.set_per_process_memory_fraction(limit / total)
        inference_policy, inference_value = deepcopy((policy, value))
        inference_policy.eval()
        inference_value.eval()
        if not lite:
            policy.to("cuda")
        value.to("cuda")
        print(f"CUDA 参数更新 | {torch.cuda.get_device_name()}", flush=True)
    # Lite 塔也被 Value14 用于预测两步应手，同一组参数只能由一个优化器更新。
    initial_rate = 0.0003 if lite else LEARNING_RATE
    if config.initial_weights is not None:
        initial_rate = MIN_LEARNING_RATE
    policy_scale = 0.4 if lite else 1.0
    value_head = value.correction if isinstance(value, Forecast) else value
    policy_optimizer = torch.optim.AdamW(policy.parameters(), lr=initial_rate * policy_scale)
    value_optimizer = torch.optim.AdamW(value_head.parameters(), lr=initial_rate)
    replay = Replay(config.replay_capacity)
    remaining = config.replay_capacity
    replay_paths = []
    for _, folder, metrics in reversed(completed):
        replay_paths.append(folder / "games.jsonl")
        remaining -= metrics["positions"]
        if remaining <= 0:
            break
    for path in reversed(replay_paths):
        replay.extend(read_samples(path))
    previous_round = 0
    states = None
    if completed:
        previous_round, checkpoint, _ = completed[-1]
        optimizer_file = checkpoint / "optimizers.pt"
        if optimizer_file.is_file():
            states = torch.load(optimizer_file, map_location="cpu", weights_only=True)
            policy_optimizer.load_state_dict(states["policy"])
        else:
            print(f"{checkpoint}: optimizer state unavailable; initializing optimizers", flush=True)
    # 冻结版的优化器只有修正头一组，先恢复其动量，再注册首次解冻的参数。
    if states and len(states["value"]["param_groups"]) == 1:
        value_optimizer.load_state_dict(states["value"])
    if isinstance(value, Forecast):
        value_optimizer.add_param_group({
            "params": [value.lines, *value.head.parameters()],
            "lr": initial_rate * BASE_RATE_SCALE,
            "weight_decay": 0.0,
        })
    if states and len(states["value"]["param_groups"]) > 1:
        value_optimizer.load_state_dict(states["value"])
    teacher = None
    if isinstance(value, Forecast):
        teacher = deepcopy(value).eval().requires_grad_(False)
        if states and "teacher" in states:
            teacher.load_state_dict(states["teacher"])

    previous_learning_rate = completed[-1][2].get("learning_rate") if completed else None
    terminal_history = deque(
        (m["value_terminal_loss"] for _, _, m in completed if "value_terminal_loss" in m),
        maxlen=10,
    )

    with Rules(rules_lib, coordinator_slots, expected_sha256=rules_sha256) as rules, ExitStack() as stack:
        print(f"本次训练进程规则库 {rules_lib} | SHA256 {rules_sha256}", flush=True)
        for start in range(0, len(opening_pool), coordinator_slots):
            requests = [(i, list(path)) for i, path in enumerate(opening_pool[start:start + coordinator_slots])]
            if any(position.outcome != "live" for position in rules.positions(requests)):
                parser.error("opening_pool contains a terminal board")
        mcts = Mcts(rules, inference_policy, inference_value, config.exploration)
        worker_threads = config.selfplay_worker_threads if workers > 1 else config.torch_threads
        context = get_context("spawn")
        stop = context.Event() if continuous else None
        inbox = context.Queue(maxsize=2 * workers) if continuous else None
        if inbox is not None:
            stack.callback(inbox.close)
        published = None
        if continuous:
            published = PublishedWeights(
                context.Value("q", previous_round), *network_weights(inference_policy, inference_value),
            )
        executor = stack.enter_context(ProcessPoolExecutor(
            max_workers=workers, mp_context=context,
            initializer=configure_worker, initargs=(worker_threads, stop, inbox, published, rules_sha256),
        )) if use_pool else None

        def gather_games(
            seeds: list[int], deadline: float | None = None,
            openings: list[tuple[int, ...]] | None = None,
        ) -> tuple[list[Game], float]:
            if executor is None:
                return collect_games(mcts, seeds, config.simulations, deadline, openings), 0.0
            return collect_parallel_games(
                executor, mcts, rules_lib, seeds, config.simulations, workers, deadline, openings,
            )

        policy.eval()
        value.eval()
        if executor is not None:
            warmup_rng = Random(f"{config.seed}:worker-warmup")
            warmup_seeds = [warmup_rng.getrandbits(64) for _ in range(workers)]
            started = perf_counter()
            collect_parallel_games(
                executor, mcts, rules_lib, warmup_seeds,
                min(config.simulations, 8), workers,
                openings=select_openings(opening_pool, config.opening_fraction, len(warmup_seeds),
                                         Random(f"{config.seed}:warmup:openings")),
            )
            print(f"已预热 {workers} 个自博弈进程 | {perf_counter() - started:.1f} 秒", flush=True)
        held_out = validation_samples(
            config.output / "validation.jsonl", gather_games, config,
            any("validation_loss" in metrics for _, _, metrics in completed),
            opening_pool,
        )
        index = previous_round
        budget_start = perf_counter()
        deadline = None if not timed else budget_start + config.max_training_seconds
        reserve = 5.0
        active_workers = workers if continuous else min(workers, config.games)
        per_worker, extra = (STREAM_GAMES_PER_WORKER, 0) if continuous else divmod(config.games, active_workers)
        workload = f"{per_worker}–{per_worker + 1}" if extra else str(per_worker)
        pipeline = None
        if continuous:
            assert executor is not None and stop is not None and inbox is not None
            actors = []
            pipeline = stack.enter_context(SelfplayPipeline(
                config.output, previous_round, stop, config.games, replay, inbox, actors,
            ))
            recovered_games = pipeline.games_received()
            for worker in range(workers):
                actors.append(executor.submit(
                    stream_games, rules_lib, config.exploration, previous_round, recovered_games, worker,
                    config.seed, config.simulations, opening_pool, config.opening_fraction,
                ))
            print(
                f"持续自博弈 | {workers} 个进程，每进程 {STREAM_GAMES_PER_WORKER} 盘 | "
                f"每收到 {config.games:,} 局触发训练",
                flush=True,
            )
        while config.max_rounds is None or index < config.max_rounds:
            game_deadline = None if deadline is None else deadline - reserve
            if game_deadline is not None and perf_counter() >= game_deadline:
                break
            index += 1
            rng = Random(f"{config.seed}:{index}")
            print(
                f"第 {index:03d} 轮开始 | {config.games} 局 | "
                f"{active_workers} 个自博弈进程，每进程 {workload} 局",
                flush=True,
            )
            if pipeline is None:
                rng, seeds = round_seeds(config, index)
                started, cpu_started = perf_counter(), process_time()
                openings = select_openings(
                    opening_pool, config.opening_fraction, len(seeds), Random(f"{config.seed}:openings:{index}"),
                )
                games, child_cpu = gather_games(seeds, game_deadline, openings)
                if not games:
                    break
                seconds = perf_counter() - started
                game_stats = {**summarize_games(games), "source_round": index - 1,
                              "selfplay_seconds": seconds,
                              "selfplay_cpu_cores": (process_time() - cpu_started + child_cpu) / seconds}
                records = games
                replay.extend(sample for game in games for sample in game.samples)
            else:
                records, game_stats = pipeline.get(index)
                games_before_update = pipeline.games_received()
            updates_started = perf_counter()
            new_positions = int(game_stats["positions"])

            learning_rate = initial_rate if previous_learning_rate is None else max(
                MIN_LEARNING_RATE, float(previous_learning_rate) * LEARNING_RATE_DECAY,
            )
            policy_optimizer.param_groups[0]["lr"] = learning_rate * policy_scale
            value_optimizer.param_groups[0]["lr"] = learning_rate
            if lite:
                value_optimizer.param_groups[1]["lr"] = learning_rate * BASE_RATE_SCALE
            policy.train()
            value.train()
            losses = []
            meter = ValueLossMeter() if lite else None
            td_samples = pair_samples = 0
            steps = config.steps_for_positions(new_positions)
            if config.training_sample_ratio is not None:
                print(f"收到 {game_stats['games']:,} 局 · 新增 {new_positions:,} 个局面 | "
                      f"准备抽样训练 {steps * config.batch_size:,} 个样本（{steps:,} 步）", flush=True)
            for _ in range(steps):
                if deadline is not None and perf_counter() >= deadline - 1:
                    break
                batch = replay.sample_batch(rng, config.batch_size)
                if lite:
                    td_samples += sum(s.td is not None for s in batch)
                    pair_samples += sum(s.pair is not None for s in batch)
                losses.append(train_batch(policy, value, policy_optimizer, value_optimizer, batch, teacher, meter))
            if not losses:
                break
            if teacher is not None:
                update_teacher(teacher, value, new_positions, config.replay_capacity)
            if config.training_device == "cuda":
                torch.cuda.synchronize()
            optimizer_seconds = perf_counter() - updates_started
            move_loss, value_loss = (mean(values) for values in zip(*losses))
            training_loss = move_loss + value_loss
            if index >= config.early_stop_start_round:
                progress.observe(index, training_loss)
            metrics = {
                **game_stats,
                "training_process_rules_sha256": rules_sha256,
                "policy_kind": config.policy,
                "training_device": config.training_device,
                "cuda_peak_reserved_mb": (
                    torch.cuda.max_memory_reserved() / 1024**2 if config.training_device == "cuda" else None
                ),
                "optimizer_seconds": optimizer_seconds,
                "learning_rate": learning_rate,
                "policy_learning_rate": learning_rate * policy_scale,
                "replay_positions": len(replay),
                "replay_capacity": config.replay_capacity,
                "games_per_worker_min": per_worker,
                "games_per_worker_max": per_worker + bool(extra),
                "torch_threads": config.torch_threads,
                "selfplay_workers": active_workers,
                "selfplay_threads_per_worker": worker_threads,
                "seed": config.seed,
                "simulations_per_move": config.simulations,
                "search_budget": "fixed",
                "exploration_parameters": asdict(config.exploration),
                "policy_target_search": "mcts_visits",
                "dirichlet_fraction": config.exploration.dirichlet_fraction,
                "exploration": "katagomo",
                "temperature": config.exploration.temperature,
                "temperature_final": config.exploration.temperature_final,
                "temperature_halflife_19x19": config.exploration.temperature_halflife_19x19,
                "root_temperature": config.exploration.root_temperature,
                "root_temperature_final": config.exploration.root_temperature_final,
                "dirichlet_total_concentration": config.exploration.dirichlet_total_concentration,
                "simulations_per_second": new_positions * config.simulations / game_stats["selfplay_seconds"],
                "updates": len(losses),
                "training_samples": len(losses) * config.batch_size,
                "training_sample_ratio": config.training_sample_ratio,
                "policy_loss": move_loss,
                "value_loss": value_loss,
                "training_loss": training_loss,
                "training_loss_average": progress.average,
                "training_loss_best": progress.best,
                "training_loss_best_round": progress.best_round,
                "training_loss_stale_rounds": progress.stale_rounds,
            }
            if meter is not None:
                metrics.update(meter.metrics())
                terminal_history.append(metrics["value_terminal_loss"])
                metrics.update(
                    value_terminal_loss_avg=mean(terminal_history),
                    value_terminal_loss_avg_rounds=len(terminal_history),
                    value_target=VALUE_TARGET,
                    teacher_half_life_positions=config.replay_capacity,
                    base_learning_rate=learning_rate * BASE_RATE_SCALE,
                    td_samples=td_samples, pair_samples=pair_samples,
                )
            if pipeline is not None:
                metrics["selfplay_during_update_games"] = pipeline.games_received() - games_before_update
            if held_out:
                val_meter = ValueLossMeter() if lite else None
                val_policy, val_value = validate(policy, value, held_out, config.batch_size, val_meter)
                if val_meter is not None:
                    metrics.update(val_meter.metrics("validation_"))
                validation_loss = val_policy + val_value
                if not isfinite(validation_loss):
                    raise RuntimeError(f"non-finite validation loss: {validation_loss}")
                metrics.update(
                    validation_positions=len(held_out),
                    validation_policy_loss=val_policy,
                    validation_value_loss=val_value,
                    validation_loss=validation_loss,
                )
            output = config.output / f"round-{index:03d}"
            budget = (budget_start, deadline) if deadline is not None else None
            if not save_round(output, records, metrics, policy, value, policy_optimizer, value_optimizer,
                              budget, teacher=teacher):
                break
            if pipeline is not None:
                assert published is not None
                published.publish(index, *network_weights(policy, value))
                pipeline.committed(index)
            elif config.training_device == "cuda":
                if not lite:
                    inference_policy.load_state_dict(policy.state_dict())
                inference_value.load_state_dict(value.state_dict())
            reserve = max(3.0, (perf_counter() - updates_started) * 1.3)
            previous_round = index
            previous_learning_rate = learning_rate
            print_round_summary(output, metrics)
    if config.max_rounds is not None and previous_round == config.max_rounds:
        print_round_limit(previous_round)
    elif timed:
        print(f"已结束 {config.max_training_seconds} 秒训练预算 | 最新权重 第 {previous_round:03d} 轮", flush=True)


def print_round_limit(latest_round: int) -> None:
    print(f"已达到轮数上限 | 最新权重 第 {latest_round:03d} 轮", flush=True)


def print_round_summary(output: Path, metrics: RoundMetrics) -> None:
    budget_elapsed = metrics.get("budget_elapsed_seconds")
    status = []
    if "value_loss_parts" in metrics:
        rounds = metrics["value_terminal_loss_avg_rounds"]
        trend = f" · 近 {rounds} 轮均值 {metrics['value_terminal_loss_avg']:.5f}" if rounds > 1 else ""
        status.append(
            f"  原终局 loss {metrics['value_terminal_loss']:.5f}{trend}"
            f" | 四线头终局 {metrics['value_base_terminal_loss']:.5f}\n"
        )
        parts = metrics["value_loss_parts"]
        for key, label in (("full", "完整头"), ("base", "四线头")):
            status.append(
                f"  Value {label}加权 | 终局 {parts[key + '_terminal']:.5f} · TD {parts[key + '_td']:.5f}"
                f" · 排序 {parts[key + '_pair']:.5f} · EMA {parts[key + '_kl']:.5f}\n"
            )
    if "validation_loss" in metrics:
        validation = f"  验证 loss {metrics['validation_loss']:.4f}"
        if "validation_value_terminal_loss" in metrics:
            validation += (
                f" | 固定 {metrics['validation_positions']:,} 局面"
                f" · 原终局 {metrics['validation_value_terminal_loss']:.5f}"
                f" · 四线头终局 {metrics['validation_value_base_terminal_loss']:.5f}"
            )
        status.append(validation + "\n")
    if metrics.get("continuous_selfplay"):
        status.append(
            f"  参数更新期间新完成 {metrics['selfplay_during_update_games']:,} 局 | "
            f"本批使用第 {metrics['source_round']:03d}–{metrics['latest_source_round']:03d} 轮权重\n"
        )
    if budget_elapsed is not None:
        status.append(f"  训练计时 {budget_elapsed:.1f} 秒\n")
    print(
        f"{output.name} 完成 | {metrics['games']:,} 局 | "
        f"黑胜 {metrics['black_wins']:,} · 白胜 {metrics['white_wins']:,} · 和 {metrics['draws']:,}\n"
        f"  对局长度 平均 {metrics['average_game_plies']:.1f} 手，"
        f"最短 {metrics['min_game_plies']} 手，最长 {metrics['max_game_plies']} 手\n"
        f"  新增 {metrics['positions']:,} 个样本 | 经验池 {metrics['replay_positions']:,} | "
        f"自博弈 {metrics['selfplay_seconds']:.1f} 秒，"
        f"{metrics['simulations_per_second']:,.0f} 次模拟/秒，"
        f"CPU {metrics['selfplay_cpu_cores']:.1f} 核当量\n"
        f"  训练 loss | Policy {metrics['policy_loss']:.4f} · Value {metrics['value_loss']:.4f}"
        f" | 学习率 {metrics['learning_rate']:.6g}"
        f" | {metrics['training_device']} 更新 {metrics['optimizer_seconds']:.1f} 秒\n"
        f"{''.join(status)}"
        f"  已保存 {output}",
        flush=True,
    )


if __name__ == "__main__":
    main()
