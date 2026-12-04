"""Calibration of the predicted probabilities (ISIC 2024).

The competition score (partial AUC) only looks at the RANKING of the predictions,
so calibration does not change it. It does make the probabilities honest: if the
model says 0.05, about 5 % of those lesions should be malignant. That matters
because training uses far fewer benign lesions than the real data has
(--neg-ratio in main.py), which makes the model's probabilities too high.

Method (Guo et al., 2017, "On calibration of modern neural networks"):
fit a monotone map on the VALIDATION predictions only,

    calibrated logit = a * logit(p) + b          with a > 0

- "temperature": b = 0, so only the scale a = 1/T is fitted (temperature scaling).
- "platt": a and b are both fitted. This is the better default here, because
  a single temperature cannot correct the shift caused by the benign subsampling.

Because a > 0 the map is increasing, so the ranking (and the partial AUC) stays
the same, apart from ties that appear when probabilities are exactly 0 or 1.

Usage (after training, with the checkpoint from main.py):

    python calibration.py --data-dir data --checkpoint outputs/model.pt
    python calibration.py --self-test        # no data needed

To use it in run_prediction (main.py), after `predict(...)`:

    from calibration import apply_calibrator, load_calibrator
    probs = apply_calibrator(probs, load_calibrator("outputs/calibration.json"))
"""
import argparse
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.model_selection import StratifiedGroupKFold

from metrics import partial_auc

EPS = 1e-9  # probabilities are clipped to [EPS, 1 - EPS] before taking the logit


# ---------------------------------------------------------------- measuring

def to_logit(probs, eps=EPS):
    """Probability -> logit, safe for exact 0 and 1."""
    p = np.clip(np.asarray(probs, dtype=float), eps, 1 - eps)
    return np.log(p / (1 - p))


def brier_score(y_true, probs):
    """Mean squared error of the probabilities (lower is better)."""
    y = np.asarray(y_true, dtype=float)
    return float(np.mean((np.asarray(probs, dtype=float) - y) ** 2))


def log_loss(y_true, probs):
    """Binary cross-entropy of the probabilities (lower is better)."""
    y = np.asarray(y_true, dtype=float)
    p = np.clip(np.asarray(probs, dtype=float), EPS, 1 - EPS)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def reliability_table(y_true, probs, n_bins=10):
    """Mean predicted probability versus observed fraction malignant per bin.

    Bins have (almost) the same number of lesions, not the same width: with
    about 0.1 % malignant lesions, equal-width bins would put nearly everything
    in the first bin.
    """
    y = np.asarray(y_true, dtype=float)
    p = np.asarray(probs, dtype=float)
    rows = []
    for idx in np.array_split(np.argsort(p, kind="stable"), n_bins):
        if len(idx):
            rows.append({"mean_pred": p[idx].mean(), "frac_pos": y[idx].mean(),
                         "n": len(idx), "n_pos": int(y[idx].sum())})
    return pd.DataFrame(rows)


def expected_calibration_error(y_true, probs, n_bins=10):
    """Weighted average gap between predicted probability and observed fraction."""
    t = reliability_table(y_true, probs, n_bins)
    return float((t["n"] * (t["mean_pred"] - t["frac_pos"]).abs()).sum() / t["n"].sum())


# ---------------------------------------------------------------- fitting

def fit_calibrator(y_true, probs, method="platt"):
    """Fit the calibration map on (y_true, probs) by minimising the log loss.

    Returns a dict with a and b (calibrated logit = a * logit(p) + b).
    """
    if method not in ("platt", "temperature"):
        raise ValueError("method must be 'platt' or 'temperature'")
    y = np.asarray(y_true, dtype=float)
    z = to_logit(probs)
    if y.min() == y.max():
        raise ValueError("y_true must contain both classes")

    def loss(params):
        a = params[0]
        b = params[1] if method == "platt" else 0.0
        s = a * z + b
        return float(np.mean(np.logaddexp(0.0, s) - y * s))  # stable log loss

    start, bounds = [1.0], [(1e-3, 100.0)]  # a > 0 keeps the ranking intact
    if method == "platt":
        start, bounds = [1.0, 0.0], [(1e-3, 100.0), (-50.0, 50.0)]
    result = minimize(loss, start, method="L-BFGS-B", bounds=bounds)
    if any(np.isclose(v, edge) for v, bound in zip(result.x, bounds) for edge in bound):
        warnings.warn(
            "calibration parameter at its limit: the predictions are (almost) perfectly "
            "separable or there are too few malignant lesions. Do not trust this calibration.",
            RuntimeWarning,
        )

    a = float(result.x[0])
    b = float(result.x[1]) if method == "platt" else 0.0
    out = {"method": method, "a": a, "b": b}
    if method == "temperature":
        out["temperature"] = 1.0 / a
    return out


def apply_calibrator(probs, params):
    """Return the calibrated probabilities (numpy array)."""
    return expit(params["a"] * to_logit(probs) + params["b"])


def save_calibrator(params, path):
    Path(path).write_text(json.dumps(params, indent=2), encoding="utf-8")


def load_calibrator(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


# ---------------------------------------------------------------- reporting

def summarize(y_true, probs, n_bins=10):
    """All numbers we report for one set of predictions."""
    return {
        "pAUC": partial_auc(y_true, probs),
        "Brier": brier_score(y_true, probs),
        "log loss": log_loss(y_true, probs),
        "ECE": expected_calibration_error(y_true, probs, n_bins),
        "mean prob": float(np.mean(probs)),
        "real rate": float(np.mean(y_true)),
    }


def cross_check(preds, method, n_bins, seed):
    """Honest before/after numbers: fit on one half of the patients, test on the other.

    Fitting and testing on the same predictions would make the calibration look
    better than it is. Returns a DataFrame with the mean over both directions.
    """
    folds = StratifiedGroupKFold(n_splits=2, shuffle=True, random_state=seed)
    rows_before, rows_after = [], []
    for fit_idx, test_idx in folds.split(preds, preds["target"], groups=preds["patient_id"]):
        fit, test = preds.iloc[fit_idx], preds.iloc[test_idx]
        if fit["target"].nunique() < 2 or test["target"].nunique() < 2:
            raise ValueError("elke helft moet beide klassen bevatten (te weinig kwaadaardige letsels)")
        params = fit_calibrator(fit["target"], fit["prob"], method)
        y, p = test["target"].to_numpy(), test["prob"].to_numpy()
        rows_before.append(summarize(y, p, n_bins))
        rows_after.append(summarize(y, apply_calibrator(p, params), n_bins))
    return pd.DataFrame({"before": pd.DataFrame(rows_before).mean(),
                         "after": pd.DataFrame(rows_after).mean()})


def plot_reliability(y_true, curves, path, n_bins=10):
    """Save a reliability diagram (log-log axes). `curves` maps a label to probabilities.

    Points on the diagonal are perfectly calibrated. Bins without any malignant
    lesion are drawn at the lower edge of the plot.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    low = 1e-4
    fig, ax = plt.subplots(figsize=(5.5, 5.5))
    for label, probs in curves.items():
        t = reliability_table(y_true, probs, n_bins)
        ax.plot(np.maximum(t["mean_pred"], low), np.maximum(t["frac_pos"], low), "o-", label=label)
    ax.plot([low, 1], [low, 1], "k--", label="perfect")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(low, 1)
    ax.set_ylim(low, 1)
    ax.set_xlabel("mean predicted probability")
    ax.set_ylabel("observed fraction malignant")
    ax.set_title(f"Reliability diagram ({n_bins} equal-size bins)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------- predictions

def validation_predictions(args):
    """Predict the validation split (same split as main.py) with the trained checkpoint."""
    # zware imports pas hier, zodat --self-test en de maten hierboven zonder torch werken
    import torch
    from torch.utils.data import DataLoader
    from dataset import ISICDataset, build_transforms, read_metadata, split_metadata
    from model import SkinLesionClassifier, predict

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data_dir = Path(args.data_dir)
    meta = read_metadata(data_dir / "train-metadata.csv", training=True)
    _, val = split_metadata(meta, seed=args.seed)

    dataset = ISICDataset(val, data_dir / "train-image.hdf5",
                          build_transforms(args.image_size, training=False))
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False,
                        num_workers=args.num_workers)
    model = SkinLesionClassifier()
    model.load_state_dict(torch.load(args.checkpoint, map_location=device))
    ids, probs = predict(model, loader, device, use_tta=args.tta)

    target = dict(zip(val["isic_id"], val["target"]))
    patient = dict(zip(val["isic_id"], val["patient_id"]))
    return pd.DataFrame({"isic_id": ids, "patient_id": [patient[i] for i in ids],
                         "target": [target[i] for i in ids], "prob": probs})


# ---------------------------------------------------------------- self test

def self_test():
    """Check the code on made-up predictions whose miscalibration we know."""
    rng = np.random.default_rng(0)
    n = 200_000
    z_true = rng.normal(-5.0, 1.5, n)                    # echte logits
    y = (rng.random(n) < expit(z_true)).astype(int)      # echte uitkomsten
    patient = rng.integers(0, 2_000, n)
    z_model = 2.0 * z_true + 3.0                         # model: te zeker en te hoog
    probs = expit(z_model)
    print(f"{n} voorbeelden, {y.sum()} kwaadaardig ({y.mean():.2%})")

    # 1. Platt moet de fout terugvinden: z_true = 0.5 * z_model - 1.5
    params = fit_calibrator(y, probs, "platt")
    print(f"platt: a = {params['a']:.3f} (verwacht 0.5), b = {params['b']:.3f} (verwacht -1.5)")
    assert abs(params["a"] - 0.5) < 0.05 and abs(params["b"] + 1.5) < 0.3

    # 2. Temperature (zonder verschuiving) vindt alleen de schaal
    temp = fit_calibrator(y, expit(2.0 * z_true), "temperature")
    print(f"temperature: T = {temp['temperature']:.3f} (verwacht 2.0)")
    assert abs(temp["temperature"] - 2.0) < 0.2

    # 3. Na calibratie klopt de kans beter, en de ranking is hetzelfde
    after = apply_calibrator(probs, params)
    before_ece = expected_calibration_error(y, probs)
    after_ece = expected_calibration_error(y, after)
    print(f"ECE {before_ece:.4f} -> {after_ece:.4f} | Brier {brier_score(y, probs):.5f} -> "
          f"{brier_score(y, after):.5f}")
    assert after_ece < before_ece / 5
    assert abs(partial_auc(y, probs) - partial_auc(y, after)) < 1e-9
    print(f"pAUC voor en na: {partial_auc(y, probs):.6f} en {partial_auc(y, after):.6f}")

    # 4. De eerlijke vergelijking (helft van de patienten fitten, andere helft testen)
    preds = pd.DataFrame({"patient_id": patient, "target": y, "prob": probs})
    table = cross_check(preds, "platt", 10, seed=0)
    assert table.loc["ECE", "after"] < table.loc["ECE", "before"] / 5
    print("OK: calibration.py werkt")


# ---------------------------------------------------------------- command line

def run(args):
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)

    if args.val_predictions:
        preds = pd.read_csv(args.val_predictions)
    else:
        preds = validation_predictions(args)
        preds.to_csv(out / "val_predictions.csv", index=False)
        print(f"val_predictions.csv geschreven: {len(preds)} rijen")
    print(f"validatie: {len(preds)} letsels, {int(preds['target'].sum())} kwaadaardig")

    # 1. eerlijke vergelijking
    table = cross_check(preds, args.method, args.bins, args.seed)
    print(f"\nvoor en na calibratie ({args.method}; fit op de ene helft, test op de andere):")
    print(table.to_string(float_format=lambda v: f"{v:.5f}"))

    # 2. definitieve calibratie op de hele validatieset
    params = fit_calibrator(preds["target"], preds["prob"], args.method)
    save_calibrator(params, out / "calibration.json")
    print(f"\ncalibration.json geschreven: {params}")

    # 3. betrouwbaarheidsdiagram (in-sample: de calibratie is op deze data gefit)
    after = apply_calibrator(preds["prob"].to_numpy(), params)
    plot_reliability(preds["target"].to_numpy(),
                     {"before": preds["prob"].to_numpy(), "after": after},
                     out / "reliability.png", args.bins)
    print(f"reliability.png geschreven in {out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Calibrate the probabilities of a trained model")
    parser.add_argument("--self-test", action="store_true", help="check the code on made-up data")
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--checkpoint", type=Path, default=Path("outputs/model.pt"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"))
    parser.add_argument("--val-predictions", type=Path, default=None,
                        help="csv with columns patient_id, target, prob (skips running the model)")
    parser.add_argument("--method", choices=("platt", "temperature"), default="platt")
    parser.add_argument("--bins", type=int, default=10)
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--tta", action=argparse.BooleanOptionalAction, default=True,
                        help="flip-averaging, same as run_prediction (default: on)")
    cli = parser.parse_args()

    if cli.self_test:
        self_test()
    else:
        run(cli)
