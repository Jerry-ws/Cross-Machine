"""Step 18:PHM 2022 鑿岩機 —— 同領域上限 vs 直接泛化(確認跨機台 shift 有多大)

留一台機台測試:有標籤的 5 台(1、2、4、5、6)輪流當「新機台」,其他 4 台當「舊機台」

  in_domain(上限):用新機台自己的 adapt 半部(全部標籤)訓練 → 測新機台的 test 半部
  zero_shot(E0)  :只用 4 台舊機台的全部資料訓練           → 測新機台的 test 半部
  兩者測試資料完全相同,比較才公平

特徵:3 個感測器 x 21 個特徵(統計量 + 10 頻帶能量比例)
  排除 orig_length / length:波形長度隨機台系統性改變,會洩漏機台身分
模型:隨機森林(超參數固定,不用目標標籤調參)
指標:accuracy、macro-F1(11 類)、各類召回率

輸出:results/step18_baseline.csv、results/figures/step18_baseline.png、step18_confusion.png
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.ensemble import RandomForestClassifier  # noqa: E402
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, recall_score  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "processed" / "phm2022_features.csv"
OUT = ROOT / "results"
FIG = OUT / "figures"
FIG.mkdir(parents=True, exist_ok=True)
SEED = 42
LABELS = list(range(1, 12))

plt.rcParams["font.sans-serif"] = ["Microsoft JhengHei", "Microsoft YaHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def feature_cols(df):
    cols = [c for c in df.columns if c.split("_")[0] in ("pin", "pdmp", "po")]
    cols = [c for c in cols if not c.endswith("_length")]
    assert "orig_length" not in cols and "individual" not in cols and "label" not in cols
    return cols


def fit_predict(tr, te, cols):
    m = RandomForestClassifier(n_estimators=200, min_samples_leaf=2, max_features="sqrt",
                               n_jobs=-1, random_state=SEED)
    m.fit(tr[cols], tr.label)
    return m.predict(te[cols])


def main():
    t0 = time.time()
    if not DATA.exists():
        sys.exit(f"找不到 {DATA},請先執行 prepare_phm2022.py")
    df = pd.read_csv(DATA)
    cols = feature_cols(df)
    lab = df[(df.is_ref == 0) & (df.label > 0)]
    inds = sorted(int(i) for i in lab.individual.unique())
    print(f"有標籤機台 {inds};特徵 {len(cols)} 個(已排除長度相關欄位)")

    rows, cms = [], {}
    for tgt in inds:
        te = lab[(lab.individual == tgt) & (lab.split == "test")]
        y = te.label.to_numpy()
        settings = {
            "in_domain": lab[(lab.individual == tgt) & (lab.split == "adapt")],
            "zero_shot": lab[lab.individual != tgt],
        }
        line = []
        for name, tr in settings.items():
            p = fit_predict(tr, te, cols)
            acc = accuracy_score(y, p)
            f1 = f1_score(y, p, labels=LABELS, average="macro", zero_division=0)
            rec = recall_score(y, p, labels=LABELS, average=None, zero_division=0)
            rows.append({"target": tgt, "setting": name, "n_train": len(tr), "n_test": len(te),
                         "accuracy": acc, "macro_f1": f1,
                         **{f"recall_{c}": r for c, r in zip(LABELS, rec)}})
            cms[(tgt, name)] = confusion_matrix(y, p, labels=LABELS, normalize="true")
            line.append(f"{'上限' if name == 'in_domain' else '直接泛化'} acc {acc:.1%} / F1 {f1:.3f}")
        print(f"  新機台 {tgt}:" + "   ".join(line) + f"   ({time.time() - t0:.0f}s)")

    res = pd.DataFrame(rows)
    res.to_csv(OUT / "step18_baseline.csv", index=False, encoding="utf-8-sig")
    piv = res.pivot(index="target", columns="setting", values="accuracy")
    piv["差距"] = piv["in_domain"] - piv["zero_shot"]
    piv.loc["平均"] = piv.mean()
    print("\nAccuracy(新機台 test 半部):")
    print(piv.round(3).to_string())
    print("\n直接泛化時,各類平均召回率(哪些故障最難跨機台):")
    zs = res[res.setting == "zero_shot"][[f"recall_{c}" for c in LABELS]].mean()
    print(" ".join(f"類{c}:{zs[f'recall_{c}']:.2f}" for c in LABELS))

    # 圖 1:每台新機台的上限 vs 直接泛化
    fig, ax = plt.subplots(figsize=(9, 4.5))
    x = np.arange(len(inds))
    for i, (name, color, lb) in enumerate((("in_domain", "#7f7f7f", "同領域上限"),
                                            ("zero_shot", "#d62728", "直接泛化(舊機台訓練)"))):
        v = [piv.loc[t, name] for t in inds]
        b = ax.bar(x + (i - .5) * .38, v, .38, color=color, label=lb)
        ax.bar_label(b, fmt="%.2f", fontsize=8)
    ax.axhline(1 / 11, color="gray", ls=":", lw=1, label="亂猜(1/11)")
    ax.set_xticks(x, [f"新機台 {t}" for t in inds])
    ax.set_ylim(0, 1.1)
    ax.set_ylabel("Accuracy")
    ax.set_title("PHM 2022 鑿岩機:跨機台的效能落差")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIG / "step18_baseline.png", dpi=150)
    plt.close(fig)

    # 圖 2:直接泛化的混淆矩陣
    fig, axes = plt.subplots(1, len(inds), figsize=(4 * len(inds), 4))
    for ax, t in zip(np.atleast_1d(axes), inds):
        ax.imshow(cms[(t, "zero_shot")], cmap="Blues", vmin=0, vmax=1)
        ax.set_xticks(range(11), LABELS, fontsize=7)
        ax.set_yticks(range(11), LABELS, fontsize=7)
        ax.set_title(f"新機台 {t}:直接泛化")
        ax.set_xlabel("預測")
        ax.set_ylabel("真實")
    fig.tight_layout()
    fig.savefig(FIG / "step18_confusion.png", dpi=120)
    plt.close(fig)
    print(f"\n圖:{FIG}\\step18_baseline.png、step18_confusion.png")
    print(f"完成,耗時 {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
