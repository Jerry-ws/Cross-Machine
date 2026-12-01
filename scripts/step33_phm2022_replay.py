"""Replay a saved PHM2022 model pair on held-out cycles.

The target test labels are used only for the optional final report. Model
selection and predictions require only the saved source and k-shot models.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from step29_phm2022_waveform_fusion import FusionNet, DEVICE, score

ROOT = Path(__file__).resolve().parent.parent


def load_model(path: Path):
    payload = torch.load(path, map_location="cpu", weights_only=True)
    model = FusionNet(len(payload["feature_columns"]), payload["modality"]).to(DEVICE)
    model.load_state_dict(payload["state_dict"])
    model.eval()
    return model, payload


@torch.no_grad()
def infer(model, payload, wave, features):
    refw = np.asarray(payload["wave_ref_mean"], dtype=np.float32)
    refs = np.asarray(payload["feature_ref_mean"], dtype=np.float32)
    w_mu = np.asarray(payload["wave_source_mean"], dtype=np.float32)
    w_sd = np.asarray(payload["wave_source_std"], dtype=np.float32)
    f_mu = np.asarray(payload["feature_source_mean"], dtype=np.float32)
    f_sd = np.asarray(payload["feature_source_std"], dtype=np.float32)
    xw = torch.as_tensor(((wave - refw) - w_mu) / w_sd, device=DEVICE)
    xf = torch.as_tensor(((features - refs) - f_mu) / f_sd, device=DEVICE)
    out = []
    for wi, fi in zip(xw.split(512), xf.split(512)):
        out.append(model(wi, fi).softmax(1).cpu().numpy())
    return np.concatenate(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", type=Path, required=True)
    ap.add_argument("--target", type=int, required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--out", type=Path, default=ROOT / "results/phm2022_step33_replay")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    base, base_config = load_model(args.models / f"target{args.target}_seed{args.seed}_source.pt")
    tuned, tuned_config = load_model(args.models / f"target{args.target}_seed{args.seed}_k{args.k}.pt")
    assert base_config["feature_columns"] == tuned_config["feature_columns"]
    assert base_config["target"] == args.target == tuned_config["target"]
    df = pd.read_csv(ROOT / "data/processed/phm2022_features.csv")
    with np.load(ROOT / "data/processed/phm2022_cycles.npz", allow_pickle=True) as z:
        wave = z["X"].astype(np.float32)
        assert np.array_equal(df.label.to_numpy(), z["y"])
    mask = ((df.individual == args.target) & (df.is_ref == 0) &
            (df.split == "test") & (df.label > 0)).to_numpy()
    subset = df.loc[mask]
    features = subset[base_config["feature_columns"]].to_numpy(np.float32)
    probs_base = infer(base, base_config, wave[mask], features)
    probs_tuned = infer(tuned, tuned_config, wave[mask], features)
    source = probs_base.argmax(1) + 1
    fine = probs_tuned.argmax(1) + 1
    two_stage = np.where(source == 1, 1, np.where(fine == 1, source, fine))
    assert np.array_equal(two_stage == 1, source == 1)
    out = pd.DataFrame({"target": args.target, "seed": args.seed, "row": subset.row.to_numpy(),
                        "source_pred": source, "finetune_pred": fine,
                        "two_stage_pred": two_stage,
                        "source_confidence": probs_base.max(1),
                        "finetune_confidence": probs_tuned.max(1)})
    out.to_csv(args.out / "replay_predictions.csv", index=False)
    for name, pred in [("source", source), ("finetune", fine), ("two_stage", two_stage)]:
        print(name, score(subset.label.to_numpy(), pred))
    print("Saved", args.out / "replay_predictions.csv")


if __name__ == "__main__":
    main()
