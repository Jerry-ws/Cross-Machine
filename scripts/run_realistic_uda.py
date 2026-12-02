"""Step 22:部署情境驗證 —— 新機台的無標籤資料「大部分是正常」時,DA 還有效嗎?

Step 20、21 的限制:新機台 adapt 半部 11 類數量平均(約 91% 是故障),比真實工廠樂觀。
真實新機台剛裝好時幾乎都是正常運轉,故障很少。
這裡改變「無標籤資料裡的故障比例」,同時驗證無標籤 DA(E2)和少量有標籤 DA(E3):

  fault_ratio = 0%       只有正常資料(剛部署)
                1% / 5% / 20%
                balanced = Step 20、21 的設定(adapt 半部全部,約 91% 故障)
  無標籤資料 = 新機台 adapt 半部「全部正常」+ 依比例隨機抽的故障(標籤一律不用)
  test 半部和 Step 18～21 完全相同

方法(皆含 E1 參考校正):
  E1   mlp_e1        : 不做適應(不受無標籤資料影響,基準線)
  E2   mmd_mlp       : + MMD(無標籤)
       dann_mlp      : + DANN(無標籤)
  E3   finetune_k1/5 : 舊機台預訓練 → 用每類 1 / 5 筆有標籤微調(不用無標籤資料,不受比例影響)
       ssda_k1/5     : 每類 1 / 5 筆有標籤 + MMD(無標籤資料依比例組成)
每個設定 3 個隨機種子

需要 domain_adaptation.py、fewshot_adaptation.py 放在同一個資料夾
輸出:results/step22_realistic_uda.csv、results/figures/step22_realistic_uda.png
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
from sklearn.metrics import accuracy_score, recall_score  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import domain_adaptation as s20  # noqa: E402
import fewshot_adaptation as s21  # noqa: E402

if not s20.HAS_TORCH:
    sys.exit("需要 PyTorch")

OUT, FIG = s20.OUT, s20.FIG
SEEDS = s20.NN_SEEDS
RATIOS = [0.0, 0.01, 0.05, 0.20, "balanced"]
FEW_K = [1, 5]
METHODS = {
    "mlp_e1": ("MLP + E1(不適應)", "#7f7f7f", "-"),
    "mmd_mlp": ("E2:MMD", "#d62728", "-"),
    "dann_mlp": ("E2:DANN", "#1f77b4", "-"),
    "finetune_k1": ("E3:微調 k=1", "#ff7f0e", ":"),
    "finetune_k5": ("E3:微調 k=5", "#ff7f0e", "--"),
    "ssda_k1": ("E3:k=1 + MMD", "#2ca02c", ":"),
    "ssda_k5": ("E3:k=5 + MMD", "#2ca02c", "--"),
}


def rlabel(r):
    return "平均(Step 20)" if r == "balanced" else f"{r:.0%}"


def unlabeled_pool(adapt, r, seed):
    if r == "balanced":
        return adapt
    norm = adapt[adapt.label == 1]
    faults = adapt[adapt.label != 1]
    n_f = int(round(r / (1 - r) * len(norm)))
    if r > 0:
        n_f = max(n_f, 1)
    pick = np.random.default_rng(seed).choice(faults.index.to_numpy(), size=n_f, replace=False)
    return pd.concat([norm, faults.loc[pick]])


def main():
    t0 = time.time()
    df = pd.read_csv(s20.DATA)
    cols = s20.feature_cols(df)
    lab = df[(df.is_ref == 0) & (df.label > 0)]
    ref = df[df.is_ref == 1]
    inds = sorted(int(i) for i in lab.individual.unique())
    lab_c = s20.ref_center(lab, ref, cols)
    print(f"新機台 {inds};無標籤資料故障比例 {[rlabel(r) for r in RATIOS]};有標籤 k = {FEW_K};"
          f"裝置 {s20.DEVICE}")

    upper = {}
    s18 = OUT / "step18_baseline.csv"
    if s18.exists():
        b = pd.read_csv(s18)
        upper = b[b.setting == "in_domain"].set_index("target").accuracy.to_dict()

    rows = []

    def record(tgt, r, s, m, y, p, pool):
        rec = recall_score(y, p, labels=s20.LABELS, average=None, zero_division=0)
        rows.append({"target": tgt, "ratio": rlabel(r), "seed": s, "method": m,
                     "n_unlabeled": len(pool), "n_fault_unlabeled": int((pool.label != 1).sum()),
                     "accuracy": accuracy_score(y, p), "recall_normal": rec[0],
                     "recall_fault_mean": rec[1:].mean()})

    for tgt in inds:
        src = lab_c[lab_c.individual != tgt]
        adapt = lab_c[(lab_c.individual == tgt) & (lab_c.split == "adapt")]
        te = lab_c[(lab_c.individual == tgt) & (lab_c.split == "test")]
        Xs, ys = src[cols].to_numpy(float), src.label.to_numpy()
        Xte, y = te[cols].to_numpy(float), te.label.to_numpy()

        # 不受無標籤資料影響的方法:每台、每個種子只算一次
        sc = s21.Scaler(Xs)
        Xs_t, ys_t, Xte_t = sc(Xs), s21.to_y(ys), sc(Xte)
        fixed = {}
        for s in SEEDS:
            fixed[("mlp_e1", s)] = s20.train_mlp(Xs, ys, Xs[:2], Xte, s, "source")
            pre = s21.train_joint(Xs_t, ys_t, None, None, Xs_t[:2], s, use_mmd=False)
            for k in FEW_K:
                few = s21.sample_k(adapt, k, seed=1000 * tgt + 10 * k + s)
                fixed[("few", k, s)] = few
                net = s21.finetune(pre, sc(few[cols].to_numpy(float)), s21.to_y(few.label), s)
                fixed[(f"finetune_k{k}", s)] = s21.predict(net, Xte_t)

        for r in RATIOS:
            for s in SEEDS:
                pool = unlabeled_pool(adapt, r, seed=100 * tgt + s)
                Xu = pool[cols].to_numpy(float)
                Xu_t = sc(Xu)
                for m in ("mlp_e1", "finetune_k1", "finetune_k5"):
                    record(tgt, r, s, m, y, fixed[(m, s)], pool)
                for m, mode in (("mmd_mlp", "mmd"), ("dann_mlp", "dann")):
                    record(tgt, r, s, m, y, s20.train_mlp(Xs, ys, Xu, Xte, s, mode), pool)
                for k in FEW_K:
                    few = fixed[("few", k, s)]
                    net = s21.train_joint(Xs_t, ys_t, sc(few[cols].to_numpy(float)), s21.to_y(few.label),
                                          Xu_t, s, use_mmd=True)
                    record(tgt, r, s, f"ssda_k{k}", y, s21.predict(net, Xte_t), pool)
            cur = pd.DataFrame(rows)
            cur = cur[(cur.target == tgt) & (cur.ratio == rlabel(r))]
            print(f"  新機台 {tgt}  故障比例 {rlabel(r):<12}(無標籤 {cur.n_unlabeled.iloc[0]} 筆,"
                  f"故障 {int(cur.n_fault_unlabeled.iloc[0])}):"
                  + "  ".join(f"{METHODS[m][0]} {cur[cur.method == m].accuracy.mean():.1%}" for m in METHODS)
                  + f"  ({time.time() - t0:.0f}s)")

    res = pd.DataFrame(rows)
    res.to_csv(OUT / "step22_realistic_uda.csv", index=False, encoding="utf-8-sig")
    order_r = [rlabel(r) for r in RATIOS]
    per_t = res.groupby(["method", "ratio", "target"])[["accuracy", "recall_normal", "recall_fault_mean"]].mean()
    avg = per_t.groupby(["method", "ratio"]).mean()
    names = {m: v[0] for m, v in METHODS.items()}
    for col, title in (("accuracy", "平均 accuracy"), ("recall_normal", "「正常」召回率(越低 = 誤報越多)"),
                       ("recall_fault_mean", "故障類平均召回率(越低 = 漏報越多)")):
        print(f"\n{title}(5 台新機台平均;欄 = 無標籤資料的故障比例):")
        t = avg[col].unstack("ratio")[order_r].reindex(list(METHODS))
        print(t.rename(index=names).round(3).to_string())
    hard = min(inds, key=lambda t: per_t.loc[("mlp_e1", order_r[0], t), "accuracy"])
    print(f"\n最難的新機台 {hard} 的 accuracy:")
    print(per_t.xs(hard, level="target").accuracy.unstack("ratio")[order_r].reindex(list(METHODS))
          .rename(index=names).round(3).to_string())
    if upper:
        print(f"\n參考:同領域上限平均 {np.mean([upper[t] for t in inds]):.1%}")

    fig, axes = plt.subplots(1, 3, figsize=(17, 4.8))
    x = np.arange(len(order_r))
    for ax, col, title in ((axes[0], "accuracy", "Accuracy"),
                           (axes[1], "recall_normal", "「正常」召回率(誤報)"),
                           (axes[2], "recall_fault_mean", "故障類平均召回率(漏報)")):
        for m, (nm, c, ls) in METHODS.items():
            v = avg[col].unstack("ratio").loc[m, order_r].to_numpy()
            ax.plot(x, v, marker="o", color=c, ls=ls, label=nm)
        if col == "accuracy" and upper:
            ax.axhline(np.mean([upper[t] for t in inds]), color="black", ls="--", lw=1, label="同領域上限")
        ax.set_xticks(x, order_r, fontsize=8)
        ax.set_xlabel("新機台無標籤資料中的故障比例")
        ax.set_title(title)
        ax.set_ylim(0, 1.02)
        ax.grid(alpha=.3)
    axes[0].legend(fontsize=7, loc="lower right")
    fig.suptitle("部署情境:新機台無標籤資料大多是正常時,DA 還有效嗎?(5 台平均,皆含 E1)")
    fig.tight_layout()
    fig.savefig(FIG / "step22_realistic_uda.png", dpi=150)
    plt.close(fig)
    print(f"\n圖:{FIG / 'step22_realistic_uda.png'}")
    print(f"完成,耗時 {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
