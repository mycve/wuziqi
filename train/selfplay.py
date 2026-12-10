import argparse
from collections import deque
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
from copy import deepcopy
from dataclasses import asdict
import json
from math import isfinite
from multiprocessing import get_context
from pathlib import Path
from random import Random
from statistics import mean
from tempfile import TemporaryDirectory
from time import perf_counter, process_time

import torch
from torch.nn import functional as F

from .mcts import Mcts
from .policy import ConvolutionPolicy, DilatedPolicyNetwork, PolicyNetwork, SplitPolicyNetwork, policy_planes
from .replay import Replay, Sample, read_samples
from .rules import CELL_COUNT, SIZE, Rules
from .run_config import EarlyStopConfig, RunConfig
from .selfplay_games import (
    STREAM_GAMES_PER_WORKER, Game, PublishedWeights, collect_games, collect_parallel_games,
    configure_worker, stream_games, summarize_games, write_games,
)
from .selfplay_pipeline import SelfplayPipeline, output_lock
from .sparse_policy import SparsePolicyNetwork
from .value import (
    CenteredValueNetwork, D4ValueNetwork, MotifValueNetwork, PointValueNetwork, RegionalValueNetwork,
    ThreatValueNetwork, ValueNetwork,
    export_value, load_value,
)

PolicyModel = ConvolutionPolicy | SparsePolicyNetwork
RoundMetrics = dict[str, str | int | float | None | dict[str, float | None]]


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

    def summary(self) -> str:
        if self.average is None:
            return f"  训练 loss 滚动窗口 {len(self.losses)}/{self.config.window} 轮"
        return (
            f"  训练 loss 滚动均值 {self.average:.4f} | "
            f"最佳 {self.best:.4f}（第 {self.best_round:03d} 轮）| "
            f"早停计数 {self.stale_rounds}/{self.config.patience}"
        )


def batch_losses(
    policy: PolicyModel, value: ValueNetwork, batch: list[Sample], rules: Rules | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    stones = torch.tensor([sample.stones for sample in batch])
    turns = torch.tensor([sample.to_move for sample in batch])
    legal = stones == 0
    visits = torch.tensor([s.visits for s in batch], dtype=torch.float32)
    target_policy = visits / visits.sum(dim=1, keepdim=True)
    wdl = torch.tensor([s.wdl for s in batch])
    device = value.accumulator_bias.device

    legal = legal.to(device)
    target_policy = target_policy.to(device)
    if isinstance(policy, SparsePolicyNetwork):
        if rules is None:
            raise ValueError("sparse Policy training requires Rust rules")
        logits = policy(stones, turns, rules)
    else:
        planes = policy_planes(stones, turns).to(device)
        if isinstance(policy, (DilatedPolicyNetwork, SplitPolicyNetwork)):
            planes = planes.reshape(-1, 2, SIZE, SIZE).contiguous(memory_format=torch.channels_last)
        logits = policy(planes)
    move_loss = F.cross_entropy(
        logits.masked_fill(~legal, torch.finfo(logits.dtype).min), target_policy,
    )
    if isinstance(policy, SplitPolicyNetwork):
        root_logits = policy.root(planes)
        root_loss = F.cross_entropy(
            root_logits.masked_fill(~legal, torch.finfo(root_logits.dtype).min), target_policy,
        )
        move_loss = (move_loss + root_loss) / 2
    value_loss = F.cross_entropy(value(value.encode(stones, turns)), wdl.to(device))
    return move_loss, value_loss


def train_batch(
    policy: PolicyModel,
    value: ValueNetwork,
    policy_optimizer: torch.optim.Optimizer,
    value_optimizer: torch.optim.Optimizer,
    batch: list[Sample],
    rules: Rules | None = None,
) -> tuple[float, float]:
    move_loss, value_loss = batch_losses(policy, value, batch, rules)
    policy_optimizer.zero_grad()
    value_optimizer.zero_grad()
    move_loss.backward()
    value_loss.backward()
    losses = tuple(torch.stack((move_loss.detach(), value_loss.detach())).tolist())
    if not all(map(isfinite, losses)):
        raise RuntimeError(f"non-finite training loss: {losses}")
    policy_optimizer.step()
    value_optimizer.step()
    return losses


@torch.inference_mode()
def validate(
    policy: PolicyModel, value: ValueNetwork, samples: list[Sample], batch_size: int,
    rules: Rules | None = None,
) -> tuple[float, float]:
    policy.eval()
    value.eval()
    move_sum = value_sum = 0.0
    for index in range(0, len(samples), batch_size):
        batch = samples[index : index + batch_size]
        move, wdl = batch_losses(policy, value, batch, rules)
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
    policy: PolicyModel,
    value: ValueNetwork,
    policy_optimizer: torch.optim.Optimizer,
    value_optimizer: torch.optim.Optimizer,
    budget: tuple[float, float] | None = None,
) -> bool:
    with TemporaryDirectory(dir=output.parent) as temporary:
        stage = Path(temporary) / "round"
        stage.mkdir()
        records = stage / "games.jsonl"
        if isinstance(games, Path):
            records.hardlink_to(games)
        else:
            write_games(records, games)
        weights = policy.weights.detach() if isinstance(policy, SparsePolicyNetwork) else policy.state_dict()
        torch.save(weights, stage / "policy.pt")
        torch.save(value.state_dict(), stage / "value.pt")
        torch.save(
            {"policy": policy_optimizer.state_dict(), "value": value_optimizer.state_dict()},
            stage / "optimizers.pt",
        )
        export_value(value, stage / "value.bin")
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
    if not config.rules_lib.is_file():
        parser.error("Rust rules library missing; run cargo build --release -p wuziqi-rules or set rules_lib")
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
    has_pending = any((config.output / "pending").glob("round-*/games.jsonl"))
    if (completed or has_pending) and not config.resume:
        parser.error("output already has training data; set resume = true or use a fresh output directory")
    if has_pending and not config.async_selfplay:
        parser.error("set async_selfplay = true to consume the pending self-play batches")
    progress = TrainingPlateau(config.early_stop)
    for index, _, metrics in completed:
        if index >= config.early_stop_start_round and metrics.get("policy_kind", "cnn") == config.policy:
            progress.observe(index, metrics["policy_loss"] + metrics["value_loss"])
    timed = config.max_training_seconds is not None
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
        if progress.stopped and not (timed or config.async_selfplay):
            print_stop(progress, latest_round)
            return

    max_games = max(config.games, config.validation_games)
    workers = config.selfplay_workers if config.async_selfplay else min(config.selfplay_workers, max_games)
    use_pool = workers > 1 or config.async_selfplay
    coordinator_slots = workers if use_pool else max_games

    torch.set_num_threads(config.torch_threads)
    torch.manual_seed(config.seed)
    # Keep the original seed-to-Value initialization across Policy choices.
    policy = PolicyNetwork()
    if config.motif_value:
        value = MotifValueNetwork()
    elif config.d4_value:
        value = D4ValueNetwork()
    elif config.point_value:
        value = PointValueNetwork()
    elif config.value_threats:
        value = ThreatValueNetwork()
    elif config.regional_value:
        value = RegionalValueNetwork()
    elif config.center_value:
        value = CenteredValueNetwork()
    else:
        value = ValueNetwork()
    if config.policy == "cnn32":
        policy = PolicyNetwork(channels=32)
    elif config.policy == "cnn_dilated48x8":
        policy = DilatedPolicyNetwork()
    elif config.policy in ("cnn_root128", "cnn_d4_root128"):
        policy = SplitPolicyNetwork(d4=config.policy == "cnn_d4_root128")
    elif config.policy != "cnn":
        policy = SparsePolicyNetwork(vector=config.policy == "sparse_vector")
    if not completed and config.init_checkpoint is not None:
        try:
            initial = torch.load(config.init_checkpoint, map_location="cpu", weights_only=True)
            policy.load_state_dict(initial["policy"])
            if type(value) is D4ValueNetwork and "d4_invariant" not in initial["value"]:
                value.initialize_centered(initial["value"])
            else:
                value.load_state_dict(initial["value"])
        except (OSError, KeyError, RuntimeError) as error:
            parser.error(f"cannot initialize from {config.init_checkpoint}: {error}")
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
        inference_policy = deepcopy(policy).eval()
        inference_value = deepcopy(value).eval()
        if isinstance(policy, (DilatedPolicyNetwork, SplitPolicyNetwork)):
            policy.to(device="cuda", memory_format=torch.channels_last)
        else:
            policy.to("cuda")
        value.to("cuda")
        print(f"CUDA 参数更新 | {torch.cuda.get_device_name()}", flush=True)
    policy_optimizer = torch.optim.AdamW(policy.parameters(), lr=0.001)
    value_optimizer = torch.optim.AdamW(value.parameters(), lr=0.001)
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
    if completed:
        previous_round, checkpoint, previous_metrics = completed[-1]
        same_policy = previous_metrics.get("policy_kind", "cnn") == config.policy
        if same_policy:
            if isinstance(policy, SparsePolicyNetwork):
                policy.load(checkpoint / "policy.pt")
            else:
                policy.load_state_dict(torch.load(checkpoint / "policy.pt", map_location="cpu", weights_only=True))
        elif isinstance(policy, SparsePolicyNetwork) and config.sparse_policy_init is not None:
            policy.load(config.sparse_policy_init)
        else:
            parser.error("use a new output directory when changing Policy; a sparse Policy can also use sparse_policy_init")
        load_value(checkpoint / "value.pt", value)
        optimizer_file = checkpoint / "optimizers.pt"
        if optimizer_file.is_file():
            states = torch.load(optimizer_file, map_location="cpu", weights_only=True)
            if same_policy:
                policy_optimizer.load_state_dict(states["policy"])
            value_optimizer.load_state_dict(states["value"])
        else:
            print(f"{checkpoint}: optimizer state unavailable; initializing optimizers", flush=True)
    elif isinstance(policy, SparsePolicyNetwork) and config.sparse_policy_init is not None:
        policy.load(config.sparse_policy_init)

    with Rules(config.rules_lib, coordinator_slots) as rules, ExitStack() as stack:
        for start in range(0, len(opening_pool), coordinator_slots):
            requests = [(i, list(path)) for i, path in enumerate(opening_pool[start:start + coordinator_slots])]
            if any(position.outcome != "live" for position in rules.positions(requests)):
                parser.error("opening_pool contains a terminal board")
        sparse = isinstance(inference_policy, SparsePolicyNetwork)
        if config.training_device == "cuda":
            inference_policy.load_state_dict(policy.state_dict())
            inference_value.load_state_dict(value.state_dict())
        mcts = Mcts(
            rules, None if sparse else inference_policy, inference_value, config.exploration,
            sparse_weights=inference_policy.weights.detach() if sparse else None,
        )
        worker_threads = config.selfplay_worker_threads if workers > 1 else config.torch_threads
        context = get_context("spawn")
        stop = context.Event() if config.async_selfplay else None
        inbox = context.Queue(maxsize=2 * workers) if config.async_selfplay else None
        if inbox is not None:
            stack.callback(inbox.close)
        published = None
        if config.async_selfplay:
            seed_policy = inference_policy.weights if sparse else inference_policy.state_dict()
            published = PublishedWeights(
                context.Value("q", previous_round), seed_policy, inference_value.state_dict(),
            )
        executor = stack.enter_context(ProcessPoolExecutor(
            max_workers=workers, mp_context=context,
            initializer=configure_worker, initargs=(worker_threads, stop, inbox, published),
        )) if use_pool else None

        def gather_games(
            seeds: list[int], deadline: float | None = None,
            openings: list[tuple[int, ...]] | None = None,
        ) -> tuple[list[Game], float]:
            if executor is None:
                return collect_games(mcts, seeds, config.simulations, deadline, openings), 0.0
            return collect_parallel_games(
                executor, mcts, config.rules_lib, seeds, config.simulations, workers, deadline, openings,
            )

        policy.eval()
        value.eval()
        if executor is not None:
            warmup_rng = Random(f"{config.seed}:worker-warmup")
            warmup_seeds = [warmup_rng.getrandbits(64) for _ in range(workers)]
            started = perf_counter()
            collect_parallel_games(
                executor, mcts, config.rules_lib, warmup_seeds,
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
        active_workers = workers if config.async_selfplay else min(workers, config.games)
        per_worker, extra = (STREAM_GAMES_PER_WORKER, 0) if config.async_selfplay else divmod(config.games, active_workers)
        workload = f"{per_worker}–{per_worker + 1}" if extra else str(per_worker)
        pipeline = None
        if config.async_selfplay:
            assert executor is not None and stop is not None and inbox is not None
            actors = []
            pipeline = stack.enter_context(SelfplayPipeline(
                config.output, previous_round, stop, config.games, replay, inbox, actors,
            ))
            recovered_games = pipeline.games_received()
            for worker in range(workers):
                actors.append(executor.submit(
                    stream_games, config.rules_lib, config.exploration, previous_round, recovered_games, worker,
                    config.seed, config.simulations, opening_pool, config.opening_fraction,
                ))
            print(
                f"持续自博弈 | {workers} 个进程，每进程 {STREAM_GAMES_PER_WORKER} 盘 | "
                f"每收到 {config.games:,} 局触发训练",
                flush=True,
            )
        while (timed or config.async_selfplay or not progress.stopped) and (
            config.max_rounds is None or index < config.max_rounds
        ):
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

            policy.train()
            value.train()
            losses = []
            steps = config.steps_for_positions(new_positions)
            if config.training_sample_ratio is not None:
                print(f"收到 {game_stats['games']:,} 局 · 新增 {new_positions:,} 个局面 | "
                      f"准备抽样训练 {steps * config.batch_size:,} 个样本（{steps:,} 步）", flush=True)
            for _ in range(steps):
                if deadline is not None and perf_counter() >= deadline - 1:
                    break
                batch = replay.sample_batch(rng, config.batch_size)
                losses.append(train_batch(policy, value, policy_optimizer, value_optimizer, batch, rules))
            if not losses:
                break
            if config.training_device == "cuda":
                torch.cuda.synchronize()
            optimizer_seconds = perf_counter() - updates_started
            move_loss, value_loss = (mean(values) for values in zip(*losses))
            training_loss = move_loss + value_loss
            if index >= config.early_stop_start_round:
                progress.observe(index, training_loss)
            metrics = {
                **game_stats,
                "policy_kind": config.policy,
                "training_device": config.training_device,
                "async_selfplay": config.async_selfplay,
                "cuda_peak_reserved_mb": (
                    torch.cuda.max_memory_reserved() / 1024**2 if config.training_device == "cuda" else None
                ),
                "optimizer_seconds": optimizer_seconds,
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
            if pipeline is not None:
                metrics["selfplay_during_update_games"] = pipeline.games_received() - games_before_update
            if held_out:
                val_policy, val_value = validate(policy, value, held_out, config.batch_size, rules)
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
            if not save_round(output, records, metrics, policy, value, policy_optimizer, value_optimizer, budget):
                break
            if pipeline is not None:
                assert published is not None
                next_policy = policy.weights if sparse else policy.state_dict()
                published.publish(index, next_policy, value.state_dict())
                pipeline.committed(index)
            elif config.training_device == "cuda":
                inference_policy.load_state_dict(policy.state_dict())
                inference_value.load_state_dict(value.state_dict())
            reserve = max(3.0, (perf_counter() - updates_started) * 1.3)
            previous_round = index
            print_round_summary(output, metrics, progress)
    if config.max_rounds is not None and previous_round == config.max_rounds:
        print_round_limit(previous_round)
    elif timed:
        print(f"已结束 {config.max_training_seconds} 秒训练预算 | 最新权重 第 {previous_round:03d} 轮", flush=True)
    elif not config.async_selfplay:
        print_stop(progress, previous_round)


def print_round_limit(latest_round: int) -> None:
    print(f"已达到轮数上限 | 最新权重 第 {latest_round:03d} 轮", flush=True)


def print_round_summary(
    output: Path, metrics: RoundMetrics, progress: TrainingPlateau
) -> None:
    budget_elapsed = metrics.get("budget_elapsed_seconds")
    status = []
    if "validation_loss" in metrics:
        status.append(f"  验证 loss {metrics['validation_loss']:.4f}\n")
    if metrics.get("continuous_selfplay"):
        status.append(
            f"  参数更新期间新完成 {metrics['selfplay_during_update_games']:,} 局 | "
            f"本批使用第 {metrics['source_round']:03d}–{metrics['latest_source_round']:03d} 轮权重\n"
        )
    if budget_elapsed is not None:
        status.append(f"  训练计时 {budget_elapsed:.1f} 秒\n")
    elif not metrics.get("async_selfplay"):
        status.append(progress.summary() + "\n")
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
        f" | {metrics['training_device']} 更新 {metrics['optimizer_seconds']:.1f} 秒\n"
        f"{''.join(status)}"
        f"  已保存 {output}",
        flush=True,
    )


def print_stop(progress: TrainingPlateau, latest_round: int) -> None:
    print(
        f"已停止 | 训练 loss 滚动均值连续 {progress.stale_rounds} 轮未明显改善 | "
        f"最新权重 第 {latest_round:03d} 轮",
        flush=True,
    )


if __name__ == "__main__":
    main()
