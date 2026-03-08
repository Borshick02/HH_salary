from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import torch
from torch import nn


class _MLP(nn.Module):
    def __init__(self, in_features: int, hidden: list[int]) -> None:
        super().__init__()

        layers: list[nn.Module] = []
        prev = in_features
        for h in hidden:
            layers.append(nn.Linear(prev, h))
            layers.append(nn.ReLU())
            prev = h
        layers.append(nn.Linear(prev, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


@dataclass(slots=True)
class NeuralNetRegressor:
    """Simple MLP regressor wrapper (PyTorch).

    The model is saved as a Torch checkpoint with:
    - state_dict
    - input_dim
    - hidden
    - feature_names (optional)
    """

    input_dim: int
    hidden: list[int]
    state_dict: dict
    feature_names: list[str] | None = None

    @staticmethod
    def _build_model(input_dim: int, hidden: list[int]) -> _MLP:
        return _MLP(in_features=input_dim, hidden=hidden)

    def predict(self, x: np.ndarray, batch_size: int = 4096) -> np.ndarray:
        x64 = np.asarray(x, dtype=np.float32)
        if x64.ndim != 2 or x64.shape[1] != self.input_dim:
            raise ValueError(
                f"x must be 2D with shape (N,{self.input_dim}), got {x64.shape}"
            )

        model = self._build_model(self.input_dim, self.hidden)
        model.load_state_dict(self.state_dict)
        model.eval()

        preds: list[np.ndarray] = []
        with torch.inference_mode():
            for i in range(0, x64.shape[0], batch_size):
                xb = torch.from_numpy(x64[i : i + batch_size])
                yb = model(xb).cpu().numpy()
                preds.append(yb)
        return np.concatenate(preds, axis=0).astype(np.float64)

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        ckpt = {
            "input_dim": int(self.input_dim),
            "hidden": list(self.hidden),
            "state_dict": self.state_dict,
            "feature_names": self.feature_names or [],
        }
        torch.save(ckpt, path)

    @classmethod
    def load(cls, path: Path) -> "NeuralNetRegressor":
        ckpt = torch.load(path, map_location="cpu")
        feature_names = ckpt.get("feature_names")
        names = [str(x) for x in feature_names] if feature_names else None
        return cls(
            input_dim=int(ckpt["input_dim"]),
            hidden=[int(x) for x in ckpt["hidden"]],
            state_dict=ckpt["state_dict"],
            feature_names=names,
        )
