"""Load config.yaml and resolve paths relative to the repo root."""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]


@dataclass
class Config:
    raw: dict[str, Any]
    root: Path

    def __getitem__(self, key: str) -> Any:
        return self.raw[key]

    def path(self, key: str) -> Path:
        p = Path(self.raw["paths"][key])
        return p if p.is_absolute() else self.root / p

    @property
    def raw_dir(self) -> Path:
        return self.path("raw_dir")

    @property
    def db_path(self) -> Path:
        return self.path("db_path")

    @property
    def models_dir(self) -> Path:
        d = self.path("models_dir")
        d.mkdir(parents=True, exist_ok=True)
        return d

    @property
    def outputs_dir(self) -> Path:
        d = self.path("outputs_dir")
        d.mkdir(parents=True, exist_ok=True)
        return d

    def years(self, split: str) -> tuple[int, int]:
        lo, hi = self.raw["split"][f"{split}_years"]
        return int(lo), int(hi)


def load_config(path: str | os.PathLike | None = None) -> Config:
    path = Path(path or os.environ.get("FLOOD_CONFIG", REPO_ROOT / "config.yaml"))
    with open(path) as f:
        raw = yaml.safe_load(f)
    cfg = Config(raw=raw, root=path.resolve().parent)
    _validate(cfg)
    return cfg


def _validate(cfg: Config) -> None:
    spans = {s: cfg.years(s) for s in ("train", "calib", "test")}
    order = sorted(spans.items(), key=lambda kv: kv[1][0])
    for (a, (_, a_hi)), (b, (b_lo, _)) in zip(order, order[1:]):
        if a_hi >= b_lo:
            raise ValueError(f"split years overlap: {a} ends {a_hi}, {b} starts {b_lo}")
    if not (spans["train"][1] < spans["calib"][0] <= spans["calib"][1] < spans["test"][0]):
        raise ValueError("expected train < calib < test in time (out-of-time design)")
