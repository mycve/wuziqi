from dataclasses import dataclass, fields
import json
from math import ceil, isfinite
from pathlib import Path
import subprocess
import tomllib

from .rules import rules_library


def build_rules_library(repo: Path) -> Path:
    result = subprocess.run(
        ["cargo", "build", "--release", "-p", "wuziqi-rules", "--lib",
         "--message-format=json-render-diagnostics"],
        cwd=repo, check=True, stdout=subprocess.PIPE, encoding="utf-8",
    )
    name = rules_library(Path()).name
    for line in result.stdout.splitlines():
        item = json.loads(line)
        if item["reason"] == "compiler-artifact" and "cdylib" in item["target"]["kind"]:
            for filename in item["filenames"]:
                if Path(filename).name == name:
                    return Path(filename)
    raise ValueError(f"Cargo did not produce the native rules library {name}")


@dataclass(frozen=True, slots=True)
class Exploration:
    temperature: float = 0.75
    temperature_final: float = 0.15
    temperature_halflife_19x19: float = 6.0
    root_temperature: float = 1.8
    root_temperature_final: float = 1.2
    dirichlet_fraction: float = 0.25
    dirichlet_total_concentration: float = 10.83
    nn_policy_temperature: float = 1.0
    cpuct: float = 1.5
    cpuct_log: float = 0.0
    cpuct_base: float = 500.0
    cpuct_visit_offset: float = 0.0
    fpu_reduction: float | None = None
    root_fpu_reduction: float | None = None

    def __post_init__(self) -> None:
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
    validation_games: int = 8
    max_rounds: int | None = None
    early_stop_start_round: int = 1
    policy: str = "cnn32"
    initial_weights: Path | None = None
    max_training_seconds: int | None = None
    training_device: str = "cpu"
    cuda_memory_limit_mb: int | None = None
    opening_pool: Path | None = None
    opening_fraction: float = 0.0
    exploration: Exploration = Exploration()
    early_stop: EarlyStopConfig = EarlyStopConfig()
    _uses_repository_rules: bool = False

    def training_rules_library(self) -> Path:
        if self._uses_repository_rules:
            return build_rules_library(Path(__file__).resolve().parent.parent)
        return self.rules_lib

    def steps_for_positions(self, positions: int) -> int:
        if self.training_sample_ratio is None:
            return self.steps
        return max(1, ceil(positions * self.training_sample_ratio / self.batch_size))

    @classmethod
    def load(cls, path: Path) -> "RunConfig":
        with path.open("rb") as source:
            data = tomllib.load(source)
        unknown = data.keys() - {item.name for item in fields(cls) if not item.name.startswith("_")}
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
        data["_uses_repository_rules"] = "rules_lib" not in data
        default_rules = rules_library(repo / "target" / "release")
        for key, default in (("output", "target/alphazero-13x13-policy9"), ("rules_lib", str(default_rules))):
            value = data.get(key, default)
            if not isinstance(value, str) or not value:
                raise ValueError(f"{key} must be a nonempty path")
            data[key] = (path.resolve().parent / value).resolve()
        for key in ("opening_pool", "initial_weights"):
            if key in data:
                value = data[key]
                if not isinstance(value, str) or not value:
                    raise ValueError(f"{key} must be a nonempty path")
                data[key] = (path.resolve().parent / value).resolve()

        config = cls(**data)
        if config.policy not in ("cnn32", "lite"):
            raise ValueError("policy must be 'cnn32' or 'lite'")
        if config.initial_weights is not None and config.policy != "lite":
            raise ValueError("initial_weights requires a joint lite model")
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
