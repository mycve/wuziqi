from dataclasses import dataclass, fields
from math import ceil, isfinite
from pathlib import Path
import tomllib

from .rules import rules_library


@dataclass(frozen=True, slots=True)
class Exploration:
    temperature: float = 0.75
    temperature_final: float = 0.15
    temperature_halflife_19x19: float = 6.0
    root_temperature: float = 1.8
    root_temperature_final: float = 1.2
    dirichlet_fraction: float = 0.25
    dirichlet_total_concentration: float = 10.83
    vcf_sampling_guard: bool = False
    nn_policy_temperature: float = 1.0
    cpuct: float = 1.5
    cpuct_log: float = 0.0
    cpuct_base: float = 500.0
    cpuct_visit_offset: float = 0.0
    fpu_reduction: float | None = None
    root_fpu_reduction: float | None = None

    def __post_init__(self) -> None:
        if type(self.vcf_sampling_guard) is not bool:
            raise ValueError("exploration.vcf_sampling_guard must be a boolean")
        if type(self.dirichlet_fraction) not in (int, float) or not 0 <= self.dirichlet_fraction <= 1:
            raise ValueError("exploration.dirichlet_fraction must be between 0 and 1")
        for key in ("temperature", "temperature_final", "temperature_halflife_19x19",
                    "root_temperature", "root_temperature_final", "dirichlet_total_concentration",
                    "nn_policy_temperature", "cpuct", "cpuct_base"):
            value = getattr(self, key)
            if type(value) not in (int, float) or not isfinite(value) or value <= 0:
                raise ValueError(f"exploration.{key} must be positive and finite")
        for key in ("cpuct_log", "cpuct_visit_offset", "fpu_reduction", "root_fpu_reduction"):
            value = getattr(self, key)
            if value is None and key in ("fpu_reduction", "root_fpu_reduction"):
                continue
            if type(value) not in (int, float) or not isfinite(value) or value < 0:
                raise ValueError(f"exploration.{key} must be nonnegative and finite")


@dataclass(frozen=True, slots=True)
class ArenaConfig:
    pairs: int = 32
    max_pairs: int = 64
    time_ms: int = 50
    workers: int = 8
    lookback_rounds: int = 4
    target_score: float = 0.55
    confidence: float = 0.95

    def __post_init__(self) -> None:
        for key in ("pairs", "max_pairs", "time_ms", "workers", "lookback_rounds"):
            value = getattr(self, key)
            if type(value) is not int or value < 1:
                raise ValueError(f"arena.{key} must be a positive integer")
        if not 2 <= self.pairs <= self.max_pairs:
            raise ValueError("arena requires 2 <= pairs <= max_pairs")
        if self.time_ms > 2**32 - 1:
            raise ValueError("arena.time_ms exceeds the Rust time representation")
        for key in ("target_score", "confidence"):
            value = getattr(self, key)
            if type(value) not in (int, float) or not 0.5 < value < 1.0:
                raise ValueError(f"arena.{key} must be strictly between 0.5 and 1")


@dataclass(frozen=True, slots=True)
class EarlyStopConfig:
    window: int = 5
    patience: int = 8
    min_delta: float = 0.005

    def __post_init__(self) -> None:
        for key in ("window", "patience"):
            value = getattr(self, key)
            if type(value) is not int or value < 1:
                raise ValueError(f"early_stop.{key} must be a positive integer")
        if type(self.min_delta) not in (int, float) or not isfinite(self.min_delta) or self.min_delta < 0:
            raise ValueError("early_stop.min_delta must be finite and nonnegative")


@dataclass(frozen=True, slots=True)
class RunConfig:
    output: Path
    rules_lib: Path
    resume: bool = True
    center_value: bool = False
    d4_value: bool = False
    motif_value: bool = False
    regional_value: bool = False
    value_threats: bool = False
    point_value: bool = False
    seed: int = 42
    games: int = 16
    torch_threads: int = 4
    selfplay_workers: int = 1
    selfplay_worker_threads: int = 2
    simulations: int = 128
    replay_capacity: int = 500_000
    steps: int = 24
    batch_size: int = 32
    training_sample_ratio: float | None = None
    async_selfplay: bool = False
    validation_games: int = 8
    max_rounds: int | None = None
    early_stop_start_round: int = 1
    policy: str = "cnn"
    init_checkpoint: Path | None = None
    sparse_policy_init: Path | None = None
    max_training_seconds: int | None = None
    training_device: str = "cpu"
    cuda_memory_limit_mb: int | None = None
    opening_pool: Path | None = None
    opening_fraction: float = 0.0
    exploration: Exploration = Exploration()
    early_stop: EarlyStopConfig = EarlyStopConfig()

    def steps_for_positions(self, positions: int) -> int:
        if self.training_sample_ratio is None:
            return self.steps
        return max(1, ceil(positions * self.training_sample_ratio / self.batch_size))

    @classmethod
    def load(cls, path: Path) -> "RunConfig":
        with path.open("rb") as source:
            data = tomllib.load(source)
        unknown = data.keys() - {item.name for item in fields(cls)}
        if unknown:
            raise ValueError(f"unknown configuration keys: {', '.join(sorted(unknown))}")
        for key, schema in (("exploration", Exploration), ("early_stop", EarlyStopConfig)):
            table = data.get(key, {})
            if not isinstance(table, dict):
                raise ValueError(f"{key} must be a TOML table")
            unknown = table.keys() - {item.name for item in fields(schema)}
            if unknown:
                raise ValueError(f"unknown {key} keys: {', '.join(sorted(unknown))}")
            data[key] = schema(**table)
        repo = Path(__file__).resolve().parent.parent
        default_rules = rules_library(repo / "target" / "release")
        for key, default in (("output", "target/alphazero-13x13-policy9"), ("rules_lib", str(default_rules))):
            value = data.get(key, default)
            if not isinstance(value, str) or not value:
                raise ValueError(f"{key} must be a nonempty path")
            data[key] = (path.resolve().parent / value).resolve()
        for key in ("init_checkpoint", "sparse_policy_init", "opening_pool"):
            if key in data:
                value = data[key]
                if not isinstance(value, str) or not value:
                    raise ValueError(f"{key} must be a nonempty path")
                data[key] = (path.resolve().parent / value).resolve()

        config = cls(**data)
        if type(config.resume) is not bool:
            raise ValueError("resume must be a boolean")
        if type(config.async_selfplay) is not bool:
            raise ValueError("async_selfplay must be a boolean")
        if config.async_selfplay and config.max_training_seconds is not None:
            raise ValueError("async_selfplay supports max_rounds instead of max_training_seconds")
        if type(config.center_value) is not bool:
            raise ValueError("center_value must be a boolean")
        if type(config.d4_value) is not bool:
            raise ValueError("d4_value must be a boolean")
        if type(config.motif_value) is not bool:
            raise ValueError("motif_value must be a boolean")
        if config.motif_value and (config.d4_value or config.center_value or config.regional_value
                                   or config.value_threats or config.point_value):
            raise ValueError("motif_value cannot be combined with other Value architectures")
        if config.d4_value and (config.center_value or config.regional_value or config.value_threats or config.point_value):
            raise ValueError("d4_value cannot be combined with other Value architectures")
        if type(config.regional_value) is not bool:
            raise ValueError("regional_value must be a boolean")
        if type(config.value_threats) is not bool:
            raise ValueError("value_threats must be a boolean")
        if type(config.point_value) is not bool:
            raise ValueError("point_value must be a boolean")
        if config.point_value and (config.regional_value or config.value_threats or config.center_value):
            raise ValueError("point_value cannot be combined with other Value architectures")
        if config.policy not in (
            "cnn", "cnn32", "cnn_dilated48x8", "cnn_root128", "cnn_d4_root128", "sparse", "sparse_vector",
        ):
            raise ValueError("unknown policy architecture")
        if config.training_device not in ("cpu", "cuda"):
            raise ValueError('training_device must be "cpu" or "cuda"')
        if config.cuda_memory_limit_mb is not None and (
            type(config.cuda_memory_limit_mb) is not int or config.cuda_memory_limit_mb < 1
            or config.training_device != "cuda"
        ):
            raise ValueError("cuda_memory_limit_mb requires CUDA and a positive MiB limit")
        if (type(config.opening_fraction) not in (int, float)
                or not 0 <= config.opening_fraction <= 1):
            raise ValueError("opening_fraction must be between 0 and 1")
        if (config.opening_pool is None) != (config.opening_fraction == 0):
            raise ValueError("opening_pool requires a positive opening_fraction")
        if config.sparse_policy_init is not None and not config.policy.startswith("sparse"):
            raise ValueError("sparse_policy_init requires a sparse Policy")
        if config.init_checkpoint is not None and config.policy.startswith("sparse"):
            raise ValueError("init_checkpoint requires a CNN Policy")
        if config.max_training_seconds is not None and (
            type(config.max_training_seconds) is not int or config.max_training_seconds < 1
        ):
            raise ValueError("max_training_seconds must be a positive integer")
        ratio = config.training_sample_ratio
        if ratio is not None and (type(ratio) not in (int, float) or not isfinite(ratio) or ratio <= 0):
            raise ValueError("training_sample_ratio must be finite and positive")
        if config.max_rounds is not None and (
            type(config.max_rounds) is not int or config.max_rounds < 1
        ):
            raise ValueError("max_rounds must be a positive integer")
        if type(config.seed) is not int or not 0 <= config.seed < 2**64:
            raise ValueError("seed must be an unsigned 64-bit integer")
        for item in (
            "games", "torch_threads", "selfplay_workers", "selfplay_worker_threads",
            "simulations", "replay_capacity", "steps",
            "batch_size",
            "early_stop_start_round",
        ):
            value = getattr(config, item)
            if type(value) is not int or value < 1:
                raise ValueError(f"{item} must be a positive integer")
        if config.simulations > 65_535:
            raise ValueError("simulations must fit the 16-bit replay visit counters")
        if type(config.validation_games) is not int or config.validation_games < 0:
            raise ValueError("validation_games must be a nonnegative integer")
        return config
