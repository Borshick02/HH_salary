from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Final

import numpy as np

from hh_salary_model.model import LinearRegressionModel
from hh_salary_model.nn_model import NeuralNetRegressor

EXIT_OK: Final[int] = 0
EXIT_USAGE: Final[int] = 2
EXIT_NOT_FOUND: Final[int] = 3
EXIT_PREDICT: Final[int] = 4
EXIT_UNEXPECTED: Final[int] = 1


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="hh-salary-model",
        description="Predict salaries (RUB) from x_data.npy using saved linear regression weights.",
    )
    parser.add_argument("x_path", type=Path, help="Path to x_data.npy")
    parser.add_argument(
        "--model-type",
        choices=["nn", "linear"],
        default="nn",
        help="Which model to use: nn | linear (default: nn).",
    )
    parser.add_argument(
        "--model",
        type=Path,
        default=None,
        help=(
            "Path to model weights. Default depends on --model-type: "
            "resources/nn_model.pt or resources/model.npz"
        ),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional output file (preds.json / preds.txt). If omitted, prints JSON list to stdout.",
    )
    return parser.parse_args()


def _save_predictions(pred: np.ndarray, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)

    pred_f64 = pred.astype(np.float64)
    suffix = output_path.suffix.lower()

    if suffix == ".json":
        with output_path.open("w", encoding="utf-8") as f:
            json.dump(pred_f64.tolist(), f, ensure_ascii=False, indent=2)
        return

  
    np.savetxt(output_path, pred_f64, fmt="%.6f")


def _validate_paths(x_path: Path, model_path: Path) -> None:
    if not x_path.exists():
        raise FileNotFoundError(f"x_data.npy not found: {x_path}")
    if not model_path.exists():
        raise FileNotFoundError(
            f"Model weights not found: {model_path}. "
            f"Train the model first: python scripts/train.py X.npy Y.npy --out resources/model.npz"
        )


def _predict(x_path: Path, model_path: Path, model_type: str) -> np.ndarray:
    x = np.load(x_path)
    if not isinstance(x, np.ndarray) or x.ndim != 2:
        raise ValueError(f"x_data.npy must be a 2D numpy array, got: {getattr(x, 'shape', None)}")

    if model_type == "linear":
        model = LinearRegressionModel.load(model_path)
        return model.predict(x)

    model = NeuralNetRegressor.load(model_path)
    return model.predict(x)


def run(argv: list[str] | None = None) -> int:
    try:
        args = _parse_args() if argv is None else _parse_args_from(argv)

        model_path = args.model
        if model_path is None:
            default_name = "nn_model.pt" if args.model_type == "nn" else "model.npz"
            model_path = Path(__file__).resolve().parents[2] / "resources" / default_name

        _validate_paths(args.x_path, model_path)
        pred = _predict(args.x_path, model_path, args.model_type)

        if args.output is None:
            # Requirement: return list of float (RUB) to stdout
            print(json.dumps(pred.astype(float).tolist(), ensure_ascii=False))
            return EXIT_OK

        _save_predictions(pred, args.output)
        print(f"Saved {len(pred)} predictions to: {args.output}")
        return EXIT_OK

    except FileNotFoundError as e:
        print(f"ERROR: {e}")
        return EXIT_NOT_FOUND
    except (ValueError, np.linalg.LinAlgError) as e:
       
        print(f"ERROR: {e}")
        return EXIT_PREDICT
    except SystemExit as e:
        
        code = int(e.code) if isinstance(e.code, int) else EXIT_USAGE
        return code if code != 0 else EXIT_USAGE
    except Exception as e:
        print(f"ERROR: Unexpected error: {e}")
        return EXIT_UNEXPECTED


def _parse_args_from(argv: list[str]) -> argparse.Namespace:
    
    parser = argparse.ArgumentParser(
        prog="hh-salary-model",
        description="Predict salaries (RUB) from x_data.npy using saved linear regression weights.",
    )
    parser.add_argument("x_path", type=Path, help="Path to x_data.npy")
    parser.add_argument(
        "--model-type",
        choices=["nn", "linear"],
        default="nn",
        help="Which model to use: nn | linear (default: nn).",
    )
    parser.add_argument(
        "--model",
        type=Path,
        default=None,
        help=(
            "Path to model weights. Default depends on --model-type: "
            "resources/nn_model.pt or resources/model.npz"
        ),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional output file (preds.json / preds.txt). If omitted, prints JSON list to stdout.",
    )
    return parser.parse_args(argv)


def main() -> int:
   
    return run()
