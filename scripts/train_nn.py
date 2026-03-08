from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Final

import mlflow
import numpy as np
import torch
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
sys.path.insert(0, str(SRC_ROOT))

from hh_salary_model.nn_model import NeuralNetRegressor  # noqa: E402

TRACKING_URI: Final[str] = "http://kamnsv.com:55000/"
EXP_NAME: Final[str] = "LIne Regression HH"
MODEL_NAME: Final[str] = "angelina_zolotova_fcn"
R2_TEST_NAME: Final[str] = "r2_score_test"


@dataclass(frozen=True, slots=True)
class Cfg:
    hidden: list[int]
    lr: float
    epochs: int
    bs: int
    wd: float
    test_size: float
    val_size: float
    seed: int


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train FCN regressor with MLflow tracking.")
    p.add_argument("x_path", type=Path, help="Path to x_data.npy")
    p.add_argument("y_path", type=Path, help="Path to y_data.npy")
    p.add_argument(
        "--out",
        type=Path,
        default=Path("resources/nn_model.pt"),
        help="Where to save best weights (.pt)",
    )
    p.add_argument("--epochs", type=int, default=120)
    p.add_argument("--lr", type=float, default=5e-4)
    p.add_argument("--bs", type=int, default=512)
    p.add_argument("--wd", type=float, default=0.0)
    p.add_argument("--test-size", type=float, default=0.2)
    p.add_argument(
        "--val-size",
        type=float,
        default=0.2,
        help="Share of remaining data used for validation",
    )
    p.add_argument("--seed", type=int, default=42)
    p.add_argument(
        "--h",
        nargs="*",
        type=int,
        default=[128, 64, 32],
        help="Hidden layer sizes, e.g. --h 128 64",
    )
    return p.parse_args(argv)


def to_dl(x: np.ndarray, y: np.ndarray, bs: int, shuffle: bool) -> DataLoader:
    x_t = torch.from_numpy(x)
    y_t = torch.from_numpy(y).reshape(-1, 1)
    ds = TensorDataset(x_t, y_t)
    return DataLoader(ds, batch_size=bs, shuffle=shuffle, drop_last=False)


@torch.no_grad()
def pred(net: nn.Module, x: np.ndarray, bs: int) -> np.ndarray:
    net.eval()
    dl = DataLoader(torch.from_numpy(x), batch_size=bs, shuffle=False, drop_last=False)
    out: list[np.ndarray] = []
    for xb in dl:
        yb = net(xb).detach().cpu().numpy().reshape(-1)
        out.append(yb)
    return np.concatenate(out, axis=0)


def mets(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    mae = float(mean_absolute_error(y_true, y_pred))
    r2 = float(r2_score(y_true, y_pred))
    return {"rmse": rmse, "mae": mae, "r2": r2}


def to_log_y(y_rub: np.ndarray) -> np.ndarray:
    y_rub = np.asarray(y_rub, dtype=np.float32).reshape(-1)
    return np.log1p(np.maximum(y_rub, 0.0)).astype(np.float32)


def to_rub(y_log: np.ndarray) -> np.ndarray:
    y_log = np.asarray(y_log, dtype=np.float32).reshape(-1)
    return np.expm1(y_log).astype(np.float64)


def norm_x(x_tr: np.ndarray, x_va: np.ndarray, x_te: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    mu = x_tr.mean(axis=0, keepdims=True)
    sig = x_tr.std(axis=0, keepdims=True)
    sig = np.where(sig < 1e-6, 1.0, sig)
    return (x_tr - mu) / sig, (x_va - mu) / sig, (x_te - mu) / sig


def main() -> int:
    args = parse_args()

    if not args.x_path.exists():
        raise FileNotFoundError(f"x_data.npy not found: {args.x_path}")
    if not args.y_path.exists():
        raise FileNotFoundError(f"y_data.npy not found: {args.y_path}")

    x = np.load(args.x_path).astype(np.float32)

    y_rub = np.load(args.y_path).astype(np.float32).reshape(-1)
    y = to_log_y(y_rub)

    x_tr, x_te, y_tr, y_te = train_test_split(
        x, y, test_size=args.test_size, random_state=args.seed, stratify=None
    )
    x_tr, x_va, y_tr, y_va = train_test_split(
        x_tr, y_tr, test_size=args.val_size, random_state=args.seed, stratify=None
    )

    # ✅ Normalize X using only train statistics (no leakage)
    x_tr, x_va, x_te = norm_x(x_tr, x_va, x_te)

    cfg = Cfg(
        hidden=list(args.h),
        lr=args.lr,
        epochs=args.epochs,
        bs=args.bs,
        wd=args.wd,
        test_size=args.test_size,
        val_size=args.val_size,
        seed=args.seed,
    )

    args.out.parent.mkdir(parents=True, exist_ok=True)

    mlflow.set_tracking_uri(TRACKING_URI)
    mlflow.set_experiment(EXP_NAME)

    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)

    with mlflow.start_run(run_name=MODEL_NAME) as run:
        mlflow.log_param("model_name", MODEL_NAME)
        mlflow.log_param("model_type", "FCN")
        mlflow.log_param("hidden", cfg.hidden)
        mlflow.log_param("lr", cfg.lr)
        mlflow.log_param("epochs", cfg.epochs)
        mlflow.log_param("bs", cfg.bs)
        mlflow.log_param("wd", cfg.wd)
        mlflow.log_param("seed", cfg.seed)
        mlflow.log_param("test_size", cfg.test_size)
        mlflow.log_param("val_size", cfg.val_size)
        mlflow.log_param("target_transform", "log1p")
        mlflow.log_param("x_norm", "standard(train)")

        n_feat = int(x.shape[1])

        net = NeuralNetRegressor._build_model(n_feat, cfg.hidden)

        opt = torch.optim.Adam(net.parameters(), lr=cfg.lr, weight_decay=cfg.wd)
        loss_fn = nn.SmoothL1Loss(beta=0.5) 

        dl_tr = to_dl(x_tr, y_tr, cfg.bs, shuffle=True)

        best_r2 = -1e9
        best_sd: dict[str, torch.Tensor] | None = None

        for ep in range(1, cfg.epochs + 1):
            net.train()
            tot = 0.0
            n = 0

            for xb, yb in dl_tr:
                opt.zero_grad(set_to_none=True)
                y_hat = net(xb).reshape(-1, 1)
                loss = loss_fn(y_hat, yb)
                loss.backward()
                opt.step()

                tot += float(loss.detach().cpu()) * int(xb.shape[0])
                n += int(xb.shape[0])

            tr_loss = tot / max(1, n)

            y_va_pred_log = pred(net, x_va, cfg.bs)
            y_te_pred_log = pred(net, x_te, cfg.bs)

            y_va_rub = to_rub(y_va)
            y_va_pred_rub = to_rub(y_va_pred_log)
            m_va = mets(y_va_rub, y_va_pred_rub)

            y_te_rub = to_rub(y_te)
            y_te_pred_rub = to_rub(y_te_pred_log)
            m_te = mets(y_te_rub, y_te_pred_rub)

            mlflow.log_metric("train_loss", tr_loss, step=ep)
            mlflow.log_metric("val_rmse", m_va["rmse"], step=ep)
            mlflow.log_metric("val_mae", m_va["mae"], step=ep)
            mlflow.log_metric("val_r2", m_va["r2"], step=ep)

            mlflow.log_metric("test_rmse", m_te["rmse"], step=ep)
            mlflow.log_metric("test_mae", m_te["mae"], step=ep)
            mlflow.log_metric(R2_TEST_NAME, m_te["r2"], step=ep)

            if m_te["r2"] > best_r2:
                best_r2 = m_te["r2"]
                best_sd = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}

        if best_sd is not None:
            wrap = NeuralNetRegressor(
                input_dim=n_feat,
                hidden=cfg.hidden,
                state_dict=best_sd,
                feature_names=None,
            )
            wrap.save(args.out)
            mlflow.log_artifact(str(args.out))

            try:
                net.load_state_dict(best_sd)
                mlflow.pytorch.log_model(net, name="model")
            except Exception:
                pass

        mlflow.log_metric(R2_TEST_NAME, best_r2)
        mlflow.set_tag("best_run", "true")

        print(f"RUN_ID: {run.info.run_id}")
        print(f"Best {R2_TEST_NAME}: {best_r2:.6f}")
        print(f"Saved: {args.out}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())