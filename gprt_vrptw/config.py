from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path


CONFIG_DIR = Path(__file__).resolve().parents[1] / "configs"
CONFIG_PREFIX = "dvrpsim_drone_"


def _read_config(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def _preset_settings(name: str) -> dict[str, object]:
    if name in {"additive", "smoke"}:
        return _read_config(CONFIG_DIR / f"{CONFIG_PREFIX}{name}.json")

    catalog = _read_config(CONFIG_DIR / "drone_experiments.json")
    overrides = {}
    visited = set()
    while name != "additive":
        if name in visited:
            raise ValueError(f"Preset inheritance cycle at {name!r}")
        if name not in catalog:
            choices = ", ".join(("additive", "smoke", *catalog))
            raise ValueError(f"Unknown preset {name!r}. Choose from: {choices}")
        visited.add(name)
        settings = dict(catalog[name])
        name = settings.pop("extends")
        overrides = settings | overrides
    return _read_config(CONFIG_DIR / f"{CONFIG_PREFIX}additive.json") | overrides


@dataclass(slots=True)
class GPRTConfig:
    # Transformer (project adaptation; not claimed as paper-original hyperparameters).
    d_model: int = 64
    nhead: int = 4
    num_layers: int = 2
    dim_feedforward: int = 128
    dropout: float = 0.1
    max_tokens: int = 63
    max_depth: int = 6
    learning_rate: float = 1e-3
    gradient_clip: float = 1.0
    temperature: float = 1.0

    # Neural-GP loop.
    population_size: int = 64
    transformer_samples: int = 32
    tournament_size: int = 5
    elite_count: int = 2
    crossover_rate: float = 0.6
    mutation_rate: float = 0.3
    reproduction_rate: float = 0.1
    gp_generations: int = 3
    cycles: int = 32
    batch_size_instances: int = 4
    validation_interval: int = 4
    validation_candidates: int = 16
    screening_train_size: int = 8
    elite_screening_candidates: int = 8
    behavior_probe_size: int = 1
    archive_seed_count: int = 0
    reuse_screened_elites: bool = False
    complexity_penalty: float = 1e-4

    # Policy optimization.
    alpha: float = 0.1
    beta: float = 0.001
    elite_fraction: float = 0.10
    baseline_decay: float = 0.9
    advantage_mode: str = "batch_standardize"
    imitation_warmup_steps: int = 0
    guided_samples: int = 0
    guided_mode: str = "complete_prefix"
    gain_weighted_elites: bool = False
    reserve_initial_validation: bool = False
    online_edit_lr: float = 0.0
    learn_edit_sites: bool = False
    use_reinforce: bool = True
    edit_reward: str = "parent"

    # Training coverage.
    require_full_train_coverage: bool = True
    stress_train_fleet: int | None = None

    @classmethod
    def load(cls, source: str | Path) -> GPRTConfig:
        """Load a named preset, a former preset path, or a standalone JSON file."""
        path = Path(source)
        if path.is_file():
            settings = _read_config(path)
        elif path.parent == Path(".") and not path.suffix:
            settings = _preset_settings(path.name)
        elif (path.suffix == ".json" and path.stem.startswith(CONFIG_PREFIX)
              and path.resolve().parent == CONFIG_DIR):
            settings = _preset_settings(path.stem.removeprefix(CONFIG_PREFIX))
        else:
            settings = _read_config(path)
        config = cls(**settings)
        config.validate()
        return config

    def validate(self) -> None:
        if self.d_model % self.nhead:
            raise ValueError("d_model must be divisible by nhead")
        if self.transformer_samples > self.population_size:
            raise ValueError("transformer_samples cannot exceed population_size")
        rates = self.crossover_rate + self.mutation_rate + self.reproduction_rate
        if abs(rates - 1.0) > 1e-9:
            raise ValueError("GP crossover/mutation/reproduction rates must sum to 1")
        if min(self.max_tokens, self.population_size, self.cycles) < 1:
            raise ValueError("positive token, population, and cycle limits are required")
        if min(
            self.batch_size_instances,
            self.validation_candidates,
            self.screening_train_size,
            self.elite_screening_candidates,
            self.behavior_probe_size,
        ) < 1:
            raise ValueError("screening, validation, batch, and probe sizes must be positive")
        if self.archive_seed_count < 0:
            raise ValueError("archive_seed_count cannot be negative")
        if self.imitation_warmup_steps < 0:
            raise ValueError("imitation_warmup_steps cannot be negative")
        if not 0 <= self.guided_samples <= self.transformer_samples:
            raise ValueError("guided_samples must fit the Transformer sample budget")
        if self.guided_mode not in {"complete_prefix", "additive_feature", "subtree_replacement"}:
            raise ValueError("Unknown guided_mode")
        random_seed_slots = self.population_size - self.transformer_samples
        if self.archive_seed_count > random_seed_slots:
            raise ValueError("archive seeds must replace random seeds, not increase the population")
        if self.advantage_mode not in {"ewma_scale", "batch_standardize", "none", "parent_delta", "reference_delta"}:
            raise ValueError("Unknown advantage_mode")
        if self.stress_train_fleet is not None and self.stress_train_fleet < 1:
            raise ValueError("The stress fleet must be positive")
        if self.advantage_mode == "parent_delta":
            if (self.guided_mode not in {"additive_feature", "subtree_replacement"} or not self.guided_samples
                    or self.guided_samples != self.transformer_samples):
                raise ValueError("parent_delta requires a paired edit for every sample")
            if self.max_depth < 1 or self.max_tokens < 3 or self.gp_generations < 1:
                raise ValueError("parent_delta requires space for an edit and at least one GP generation")
        if not 0 < self.elite_fraction <= 1:
            raise ValueError("elite_fraction must be in (0, 1]")
        if not 0 <= self.online_edit_lr < float("inf"):
            raise ValueError("online_edit_lr must be finite and nonnegative")
        if self.online_edit_lr and self.advantage_mode != "parent_delta":
            raise ValueError("online updates require parent_delta")
        if self.online_edit_lr and self.guided_mode == "subtree_replacement":
            raise ValueError("Paired subtree replacement uses batched updates")
        if self.learn_edit_sites and not self.online_edit_lr:
            raise ValueError("learning edit locations requires the online parent editor")
        if self.edit_reward not in {"parent", "gp_best", "gp_margin"}:
            raise ValueError("Unknown edit_reward")
        paired_subtrees = self.advantage_mode == "parent_delta" and self.guided_mode == "subtree_replacement"
        if self.edit_reward != "parent" and not (self.online_edit_lr or paired_subtrees):
            raise ValueError("A GP-relative reward requires an online editor or paired subtree replacement")

    def to_dict(self) -> dict[str, object]:
        return asdict(self)
