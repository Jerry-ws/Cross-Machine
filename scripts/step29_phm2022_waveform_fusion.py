"""PHM2022 waveform + engineered-feature neural baseline.

Trains on four labeled source machines, tests on the fifth. The optional
few-shot stage uses five labeled cycles per class from Target Adapt only.
No Target Test labels are used for fitting or model selection.
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import random
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, recall_score
from torch import nn
from torch.nn import functional as F

import step20_phm2022_uda as old
import step21_phm2022_fewshot as few

ROOT = Path(__file__).resolve().parent.parent
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class FusionNet(nn.Module):
    def __init__(self, n_features: int, modality: str = "both"):
        super().__init__()
        self.modality = modality
        self.wave = nn.Sequential(
            nn.Conv1d(3, 32, 11, stride=2, padding=5), nn.BatchNorm1d(32), nn.GELU(),
            nn.Conv1d(32, 64, 9, stride=2, padding=4), nn.BatchNorm1d(64), nn.GELU(),
            nn.Conv1d(64, 96, 7, stride=2, padding=3), nn.BatchNorm1d(96), nn.GELU(),
            nn.Conv1d(96, 128, 5, stride=2, padding=2), nn.BatchNorm1d(128), nn.GELU(),
            nn.AvgPool1d(4, stride=4), nn.Flatten(),
            nn.Linear(128 * 8, 128), nn.GELU(), nn.Dropout(0.2),
        )
        self.features = nn.Sequential(nn.Linear(n_features, 128), nn.GELU(), nn.Dropout(0.2),
                                      nn.Linear(128, 64), nn.GELU())
        self.head = nn.Sequential(nn.Linear(192, 128), nn.GELU(), nn.Dropout(0.2),
                                  nn.Linear(128, 11))

    def forward(self, wave: torch.Tensor, features: torch.Tensor) -> torch.Tensor:
        wz = (self.wave(wave) if self.modality != "features"
              else features.new_zeros((len(features), 128)))
        fz = (self.features(features) if self.modality != "waveform"
              else features.new_zeros((len(features), 64)))
        return self.head(torch.cat([wz, fz], dim=1))


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True)
    if DEVICE.type == "cuda":
        torch.cuda.manual_seed_all(seed)


def train_epoch(net, opt, waves, feats, labels, indices, batch, rng, steps=None):
    net.train()
    losses = []
    n = len(indices)
    if steps is None:
        order = rng.permutation(indices)
        batches = [order[i:i + batch] for i in range(0, n, batch)]
    else:
        batches = [rng.choice(indices, min(batch, n), replace=n < batch) for _ in range(steps)]
    for ids in batches:
        if len(ids) < 2:
            continue
        opt.zero_grad(set_to_none=True)
        loss = F.cross_entropy(net(waves[ids], feats[ids]), labels[ids])
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 5.0)
        opt.step()
        losses.append(float(loss.detach()))
    return float(np.mean(losses))


@torch.no_grad()
def predict(net, waves, feats, indices):
    net.eval()
    out = []
    for ids in np.array_split(indices, max(1, int(np.ceil(len(indices) / 512)))):
        out.append(net(waves[ids], feats[ids]).softmax(1).cpu().numpy())
    return np.concatenate(out)


def score(y, pred):
    r = recall_score(y, pred, labels=list(range(1, 12)), average=None, zero_division=0)
    cm = confusion_matrix(y, pred, labels=list(range(1, 12)))
    fault_tpr = float(cm[1:, 1:].sum() / max(1, cm[1:, :].sum()))
    fpr = float(1 - r[0])
    precision_1pct = float(0.01 * fault_tpr / (0.01 * fault_tpr + 0.99 * fpr)) if 0.01 * fault_tpr + 0.99 * fpr else 0.0
    return {"accuracy": accuracy_score(y, pred),
            "macro_f1": f1_score(y, pred, labels=list(range(1, 12)), average="macro", zero_division=0),
            "normal_recall": float(r[0]), "fault_recall_mean": float(r[1:].mean()),
            "false_alarms_per_1000_normal": float(1000 * (1 - r[0])),
            "binary_fault_recall": fault_tpr,
            "projected_fault_precision_at_1pct": precision_1pct,
            "confusion_matrix": json.dumps(cm.tolist())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--targets", type=int, nargs="*")
    ap.add_argument("--seeds", type=int, nargs="*", default=[0, 1, 2])
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--fine-epochs", type=int, default=25)
    ap.add_argument("--shots", type=int, nargs="*", default=[1, 5])
    ap.add_argument("--modality", choices=["both", "waveform", "features"], default="both")
    ap.add_argument("--save-models", action="store_true")
    ap.add_argument("--out", type=Path, default=ROOT / "results/phm2022_step29_waveform_fusion")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(ROOT / "data/processed/phm2022_features.csv")
    with np.load(ROOT / "data/processed/phm2022_cycles.npz", allow_pickle=True) as z:
        wave = z["X"].astype(np.float32)
        assert np.array_equal(df.individual.to_numpy(), z["individual"])
        assert np.array_equal(df.label.to_numpy(), z["y"])
        assert np.array_equal(df.is_ref.to_numpy(), z["is_ref"])
    cols = old.feature_cols(df)
    centered = old.ref_center(df, df[df.is_ref == 1], cols)
    feat = centered[cols].to_numpy(np.float32)
    machine = df.individual.to_numpy()
    is_ref = df.is_ref.to_numpy()
    labels = df.label.to_numpy()
    split = df.split.to_numpy()
    ref_wave_means = {}
    ref_feature_means = {}
    for m in np.unique(machine):
        ref = (machine == m) & (is_ref == 1)
        ref_wave_means[int(m)] = wave[ref].mean(axis=0).copy()
        ref_feature_means[int(m)] = df.loc[ref, cols].mean().to_numpy(np.float32)
        wave[machine == m] -= ref_wave_means[int(m)]
    targets = args.targets or sorted(int(m) for m in np.unique(machine[(is_ref == 0) & (labels > 0)]))
    rows, predictions = [], []
    for target in targets:
        source = np.flatnonzero((machine != target) & (is_ref == 0) & (labels > 0))
        adapt = np.flatnonzero((machine == target) & (is_ref == 0) & (labels > 0) & (split == "adapt"))
        test = np.flatnonzero((machine == target) & (is_ref == 0) & (labels > 0) & (split == "test"))
        assert set(source).isdisjoint(test) and set(adapt).isdisjoint(test)
        w_mu = wave[source].mean(axis=(0, 2), keepdims=True)
        w_sd = wave[source].std(axis=(0, 2), keepdims=True) + 1e-5
        f_mu, f_sd = feat[source].mean(0), feat[source].std(0) + 1e-5
        all_idx = np.r_[source, adapt, test]
        xw = torch.as_tensor((wave[all_idx] - w_mu) / w_sd, device=DEVICE)
        xf = torch.as_tensor((feat[all_idx] - f_mu) / f_sd, device=DEVICE)
        yy = torch.as_tensor(labels[all_idx] - 1, dtype=torch.long, device=DEVICE)
        ns, na = len(source), len(adapt)
        src_idx = np.arange(ns)
        test_idx = np.arange(ns + na, len(all_idx))
        for seed in args.seeds:
            seed_everything(seed)
            rng = np.random.default_rng(seed)
            net = FusionNet(len(cols), args.modality).to(DEVICE)
            opt = torch.optim.AdamW(net.parameters(), lr=7e-4, weight_decay=3e-4)
            for epoch in range(args.epochs):
                loss = train_epoch(net, opt, xw, xf, yy, src_idx, 256, rng)
            def save_model(model, tag):
                if not args.save_models:
                    return
                payload = {
                    "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                    "target": int(target), "seed": int(seed), "tag": tag,
                    "modality": args.modality, "feature_columns": cols,
                    "wave_ref_mean": ref_wave_means[int(target)].tolist(),
                    "feature_ref_mean": ref_feature_means[int(target)].tolist(),
                    "wave_source_mean": w_mu.tolist(), "wave_source_std": w_sd.tolist(),
                    "feature_source_mean": f_mu.tolist(), "feature_source_std": f_sd.tolist(),
                }
                torch.save(payload, args.out / f"target{target}_seed{seed}_{tag}.pt")
            save_model(net, "source")
            source_train_accuracy = float((predict(net, xw, xf, src_idx).argmax(1) + 1 == labels[source]).mean())
            pred = predict(net, xw, xf, test_idx).argmax(1) + 1
            rows.append({"target": target, "seed": seed, "modality": args.modality, "method": "fusion_e1",
                         "n_target_labels": 0, "source_train_accuracy": source_train_accuracy,
                         "source_train_loss": loss, **score(labels[test], pred)})
            predictions.extend({"target": target, "seed": seed, "modality": args.modality, "method": "fusion_e1",
                                "row": int(df.row.iloc[j]), "true": int(labels[j]), "pred": int(p)}
                               for j, p in zip(test, pred))
            for k in args.shots:
                labeled = few.sample_k(df.iloc[adapt], k, 1000 * target + 10 * k + seed)
                # The support frame preserves the original dataframe indices.
                support = np.flatnonzero(np.isin(all_idx, labeled.index.to_numpy()))
                assert len(support) == 11 * k and set(support).isdisjoint(test_idx)
                fine = copy.deepcopy(net)
                fine_opt = torch.optim.AdamW(fine.parameters(), lr=1.5e-4, weight_decay=3e-4)
                fine_rng = np.random.default_rng(seed + 100 * k)
                for epoch in range(args.fine_epochs):
                    train_epoch(fine, fine_opt, xw, xf, yy, support, 55, fine_rng, steps=1)
                save_model(fine, f"k{k}")
                pred = predict(fine, xw, xf, test_idx).argmax(1) + 1
                method = f"fusion_e1_k{k}"
                rows.append({"target": target, "seed": seed, "modality": args.modality, "method": method,
                             "n_target_labels": len(support), "source_train_accuracy": source_train_accuracy,
                             "source_train_loss": loss, **score(labels[test], pred)})
                predictions.extend({"target": target, "seed": seed, "modality": args.modality, "method": method,
                                    "row": int(df.row.iloc[j]), "true": int(labels[j]), "pred": int(p)}
                                   for j, p in zip(test, pred))
            pd.DataFrame(rows).to_csv(args.out / "scores.csv", index=False)
            print(target, seed, args.modality,
                  {r["method"]: round(r["accuracy"], 4) for r in rows if r["target"] == target and r["seed"] == seed},
                  flush=True)
        del xw, xf, yy
        if DEVICE.type == "cuda":
            torch.cuda.empty_cache()
    pd.DataFrame(predictions).to_csv(args.out / "predictions.csv", index=False)
    summary = pd.DataFrame(rows).groupby("method")[["accuracy", "macro_f1", "normal_recall",
        "binary_fault_recall", "false_alarms_per_1000_normal", "projected_fault_precision_at_1pct"]].agg(["mean", "std"])
    summary.to_csv(args.out / "summary.csv")
    print(summary.round(3).to_string())


if __name__ == "__main__":
    main()
