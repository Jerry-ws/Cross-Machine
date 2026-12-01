"""A deployment-oriented two-stage alarm rule for PHM2022.

The source-only fusion model makes the healthy/fault decision. A model adapted
with k labeled target cycles per class names the fault when the first model
raises an alarm. Thus adaptation cannot increase binary false alarms. The
rule does not inspect labels or other test examples at inference time.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, recall_score

ROOT = Path(__file__).resolve().parent.parent


def evaluate(y, pred):
    cm = confusion_matrix(y, pred, labels=list(range(1, 12)))
    recall = recall_score(y, pred, labels=list(range(1, 12)), average=None, zero_division=0)
    binary_recall = float(cm[1:, 1:].sum() / cm[1:, :].sum())
    fpr = float(1 - recall[0])
    projected_precision = 0.01 * binary_recall / (0.01 * binary_recall + 0.99 * fpr)
    return {"accuracy": accuracy_score(y, pred),
            "macro_f1": f1_score(y, pred, labels=list(range(1, 12)), average="macro", zero_division=0),
            "normal_recall": float(recall[0]),
            "fault_recall_mean": float(recall[1:].mean()),
            "binary_fault_recall": binary_recall,
            "false_alarms_per_1000_normal": 1000 * fpr,
            "projected_fault_precision_at_1pct": projected_precision}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--predictions", type=Path,
                        default=ROOT / "results/phm2022_final_fusion/predictions.csv")
    parser.add_argument("--out", type=Path,
                        default=ROOT / "results/phm2022_step31_two_stage")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    p = pd.read_csv(args.predictions)
    rows, outputs = [], []
    for (target, seed), g in p.groupby(["target", "seed"]):
        wide = g.pivot(index="row", columns="method", values="pred")
        truth = g.drop_duplicates("row").set_index("row").loc[wide.index, "true"].to_numpy()
        assert len(wide) == len(g) // g.method.nunique()
        assert not wide.isna().any().any()
        source = wide["fusion_e1"].to_numpy(dtype=int)
        for k in [1, 5]:
            tuned = wide[f"fusion_e1_k{k}"].to_numpy(dtype=int)
            two_stage = np.where(source == 1, 1, np.where(tuned == 1, source, tuned))
            assert np.array_equal(two_stage == 1, source == 1)
            for name, pred in [("source_only", source), (f"finetune_k{k}", tuned),
                               (f"two_stage_k{k}", two_stage)]:
                rows.append({"target": target, "seed": seed, "method": name,
                             "n_target_labels": 0 if name == "source_only" else 11 * k,
                             **evaluate(truth, pred)})
                outputs.extend({"target": target, "seed": seed, "method": name,
                                "row": int(row), "true": int(y), "pred": int(pr)}
                               for row, y, pr in zip(wide.index, truth, pred))
    pd.DataFrame(rows).to_csv(args.out / "scores.csv", index=False)
    pd.DataFrame(outputs).to_csv(args.out / "predictions.csv", index=False)
    metrics = ["accuracy", "macro_f1", "normal_recall", "binary_fault_recall",
               "false_alarms_per_1000_normal", "projected_fault_precision_at_1pct"]
    summary = pd.DataFrame(rows).groupby("method")[metrics].agg(["mean", "std"])
    summary.to_csv(args.out / "summary.csv")
    print(summary.round(4).to_string())
    print("1% precision is a prior-shift projection, not measured field precision.")


if __name__ == "__main__":
    main()
