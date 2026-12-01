"""Step 20:E2 —— 無標籤域適應(UDA:CORAL、MMD、DANN),PHM 2022 鑿岩機

工廠情境:新機台運轉了一段時間,累積了大量振動/壓力資料,但沒人標註哪些是故障。
能不能用這些「沒標籤的新資料」讓模型再進步?

建立在 E1 之上:所有方法的輸入都是「參考平均校正」後的特徵(E1 的主要方法)
  每台機台的特徵減去自己 20 筆正常參考資料的平均

新機台資料使用規則:
  adapt 半部:只拿「特徵」做適應,標籤完全不看
  test 半部 :只用來評估(和 Step 18、19 完全相同)
  注意:adapt 半部各類比例平均,比真實工廠樂觀(現場多半是正常運轉),報告時要說明

方法:
  rf_e1        : 隨機森林 + E1(= Step 19 參考平均校正,對照組)
  coral_rf     : E1 + CORAL(把舊機台特徵的共變異數對齊到新機台的無標籤資料)
  mlp_e1       : 神經網路 + E1,不做適應(MMD、DANN 的公平對照組)
  mmd_mlp      : 神經網路 + E1 + MMD 損失(讓新舊機台的隱藏層特徵分布接近)
  dann_mlp     : 神經網路 + E1 + 對抗式域分類器(梯度反轉)
神經網路類方法跑 3 個隨機種子取平均;超參數事先固定,不用目標標籤調參

需要 PyTorch:pip install torch --index-url https://download.pytorch.org/whl/cpu
輸出:results/step20_uda.csv、results/figures/step20_uda.png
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
from sklearn.metrics import accuracy_score, f1_score, recall_score  # noqa: E402

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    HAS_TORCH = True
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
except ImportError:
    HAS_TORCH = False
    DEVICE = None

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "processed" / "phm2022_features.csv"
OUT = ROOT / "results"
FIG = OUT / "figures"
FIG.mkdir(parents=True, exist_ok=True)
LABELS = list(range(1, 12))
SEED = 42
NN_SEEDS = [0, 1, 2]
EPOCHS, BATCH, LR = 20, 256, 1e-3
LAMBDA_MMD, LAMBDA_DANN = 1.0, 1.0
NAMES = {"rf_e1": "RF + E1", "coral_rf": "RF + E1 + CORAL", "mlp_e1": "MLP + E1",
         "mmd_mlp": "MLP + E1 + MMD", "dann_mlp": "MLP + E1 + DANN"}

plt.rcParams["font.sans-serif"] = ["Microsoft JhengHei", "Microsoft YaHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def feature_cols(df):
    cols = [c for c in df.columns if c.split("_")[0] in ("pin", "pdmp", "po")]
    return [c for c in cols if not c.endswith("_length")]


def ref_center(df, ref, cols):
    out = df.copy()
    for ind, g in df.groupby("individual"):
        out.loc[g.index, cols] = g[cols] - ref[ref.individual == ind][cols].mean()
    return out


def zstats(X):
    return X.mean(0), X.std(0) + 1e-8


def rf_fit_predict(Xs, ys, Xte):
    m = RandomForestClassifier(n_estimators=200, min_samples_leaf=2, max_features="sqrt",
                               n_jobs=-1, random_state=SEED)
    return m.fit(Xs, ys).predict(Xte)


def _sqrtm(C, inverse=False):
    w, V = np.linalg.eigh(C)
    w = np.clip(w, 1e-8, None)
    return (V * w ** (-0.5 if inverse else 0.5)) @ V.T


def coral(Xs, Xu, Xte):
    mu_s, sd_s = zstats(Xs)
    mu_t, sd_t = zstats(Xu)
    zs, zu, zte = (Xs - mu_s) / sd_s, (Xu - mu_t) / sd_t, (Xte - mu_t) / sd_t
    d = zs.shape[1]
    Cs = np.cov(zs, rowvar=False) + np.eye(d)
    Ct = np.cov(zu, rowvar=False) + np.eye(d)
    return zs @ _sqrtm(Cs, inverse=True) @ _sqrtm(Ct), zte


if HAS_TORCH:
    class GradReverse(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x, lam):
            ctx.lam = lam
            return x.view_as(x)

        @staticmethod
        def backward(ctx, grad):
            return -ctx.lam * grad, None

    class Net(nn.Module):
        def __init__(self, d, k):
            super().__init__()
            self.feat = nn.Sequential(nn.Linear(d, 256), nn.ReLU(), nn.Dropout(0.2),
                                      nn.Linear(256, 128), nn.ReLU())
            self.clf = nn.Linear(128, k)
            self.dom = nn.Sequential(nn.Linear(128, 64), nn.ReLU(), nn.Linear(64, 1))

    def mmd_rbf(a, b):
        x = torch.cat([a, b])
        d2 = torch.cdist(x, x).pow(2)
        pos = d2.detach()[d2.detach() > 0]
        bw = pos.median().clamp(min=1e-6) if pos.numel() else torch.tensor(1.0, device=x.device)
        k = sum(torch.exp(-d2 / (bw * s)) for s in (0.25, 0.5, 1.0, 2.0, 4.0))
        n = len(a)
        return k[:n, :n].mean() + k[n:, n:].mean() - 2 * k[:n, n:].mean()

    def train_mlp(Xs, ys, Xu, Xte, seed, mode):
        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)
        mu, sd = zstats(Xs)
        to_t = lambda X: torch.tensor((X - mu) / sd, dtype=torch.float32, device=DEVICE)  # noqa: E731
        Xs_t, Xu_t, Xte_t = to_t(Xs), to_t(Xu), to_t(Xte)
        y_t = torch.tensor(ys - 1, dtype=torch.long, device=DEVICE)   # 標籤 1～11 → 0～10
        net = Net(Xs.shape[1], len(LABELS)).to(DEVICE)
        opt = torch.optim.Adam(net.parameters(), lr=LR, weight_decay=1e-4)
        ns, nu = len(Xs_t), len(Xu_t)
        steps = int(np.ceil(ns / BATCH))
        total, it = EPOCHS * steps, 0
        for _ in range(EPOCHS):
            perm = rng.permutation(ns)
            for s in range(steps):
                bi = perm[s * BATCH:(s + 1) * BATCH]
                p = it / total
                it += 1
                if len(bi) < 2:
                    continue
                lam = 2.0 / (1.0 + np.exp(-10 * p)) - 1.0
                net.train()
                bi_t = torch.from_numpy(bi).to(DEVICE)
                hs = net.feat(Xs_t[bi_t])
                loss = F.cross_entropy(net.clf(hs), y_t[bi_t])
                if mode != "source":
                    ti = torch.from_numpy(rng.choice(nu, size=len(bi), replace=nu < len(bi))).to(DEVICE)
                    ht = net.feat(Xu_t[ti])
                    if mode == "mmd":
                        loss = loss + LAMBDA_MMD * lam * mmd_rbf(hs, ht)
                    else:
                        h = torch.cat([hs, ht])
                        dl = torch.cat([torch.ones(len(hs), device=DEVICE),
                                        torch.zeros(len(ht), device=DEVICE)])
                        logit = net.dom(GradReverse.apply(h, LAMBDA_DANN * lam)).squeeze(1)
                        loss = loss + F.binary_cross_entropy_with_logits(logit, dl)
                opt.zero_grad()
                loss.backward()
                opt.step()
        net.eval()
        with torch.no_grad():
            return net.clf(net.feat(Xte_t)).argmax(1).cpu().numpy() + 1


def main():
    t0 = time.time()
    if not DATA.exists():
        sys.exit(f"找不到 {DATA},請先執行 step17_prepare_phm2022.py")
    df = pd.read_csv(DATA)
    cols = feature_cols(df)
    lab = df[(df.is_ref == 0) & (df.label > 0)]
    ref = df[df.is_ref == 1]
    inds = sorted(int(i) for i in lab.individual.unique())
    lab_c = ref_center(lab, ref, cols)
    print(f"有標籤機台 {inds};特徵 {len(cols)} 個(皆已做 E1 參考平均校正)")
    if HAS_TORCH:
        print(f"PyTorch {torch.__version__},運算裝置:{DEVICE}"
              + (f"({torch.cuda.get_device_name(0)})" if DEVICE.type == "cuda" else ""))
    if not HAS_TORCH:
        print("[提示] 沒有安裝 PyTorch,只跑 RF 類方法。安裝:\n"
              "  pip install torch --index-url https://download.pytorch.org/whl/cpu")

    upper, zs_acc = {}, {}
    s18 = OUT / "step18_baseline.csv"
    if s18.exists():
        b = pd.read_csv(s18)
        upper = b[b.setting == "in_domain"].set_index("target").accuracy.to_dict()
        zs_acc = b[b.setting == "zero_shot"].set_index("target").accuracy.to_dict()

    rows = []
    for tgt in inds:
        src = lab_c[lab_c.individual != tgt]
        Xs, ys = src[cols].to_numpy(float), src.label.to_numpy()
        Xu = lab_c[(lab_c.individual == tgt) & (lab_c.split == "adapt")][cols].to_numpy(float)
        te = lab_c[(lab_c.individual == tgt) & (lab_c.split == "test")]
        Xte, y = te[cols].to_numpy(float), te.label.to_numpy()

        preds = {"rf_e1": [rf_fit_predict(Xs, ys, Xte)]}
        Xs_c, Xte_c = coral(Xs, Xu, Xte)
        preds["coral_rf"] = [rf_fit_predict(Xs_c, ys, Xte_c)]
        if HAS_TORCH:
            for name, mode in (("mlp_e1", "source"), ("mmd_mlp", "mmd"), ("dann_mlp", "dann")):
                preds[name] = [train_mlp(Xs, ys, Xu, Xte, s, mode) for s in NN_SEEDS]
        line = []
        for name, plist in preds.items():
            for r, p in enumerate(plist):
                rows.append({"target": tgt, "method": name, "seed": r,
                             "accuracy": accuracy_score(y, p),
                             "macro_f1": f1_score(y, p, labels=LABELS, average="macro", zero_division=0),
                             "recall_normal": recall_score(y, p, labels=[1], average=None, zero_division=0)[0]})
            line.append(f"{NAMES[name]} {np.mean([accuracy_score(y, p) for p in plist]):.1%}")
        print(f"  新機台 {tgt}:" + "  ".join(line) + f"  ({time.time() - t0:.0f}s)")

    res = pd.DataFrame(rows)
    res.to_csv(OUT / "step20_uda.csv", index=False, encoding="utf-8-sig")
    order = [m for m in NAMES if m in res.method.unique()]
    acc = res.groupby(["target", "method"]).accuracy.mean().unstack()[order]
    if zs_acc:
        acc.insert(0, "直接泛化", [zs_acc.get(t, np.nan) for t in acc.index])
    if upper:
        acc["上限"] = [upper.get(t, np.nan) for t in acc.index]
    acc.loc["平均"] = acc.mean()
    print("\nAccuracy(新機台 test 半部;神經網路為 3 個種子平均):")
    print(acc.rename(columns=NAMES).round(3).to_string())
    summ = res.groupby(["method", "seed"])[["accuracy", "macro_f1", "recall_normal"]].mean() \
              .groupby("method").agg(["mean", "std"]).reindex(order)
    print("\n整體(先對機台平均,再看種子間的變異):")
    for m in order:
        a, f, r = summ.loc[m, "accuracy"], summ.loc[m, "macro_f1"], summ.loc[m, "recall_normal"]
        print(f"  {NAMES[m]:<16} acc {a['mean']:.1%} ± {0 if np.isnan(a['std']) else a['std']:.1%}   "
              f"macro-F1 {f['mean']:.3f}   正常召回率 {r['mean']:.2f}")

    fig, ax = plt.subplots(figsize=(11, 4.6))
    cols_plot = [c for c in acc.columns if c != "上限"]
    x = np.arange(len(inds))
    w = 0.8 / len(cols_plot)
    for i, c in enumerate(cols_plot):
        v = [acc.loc[t, c] for t in inds]
        b = ax.bar(x + (i - (len(cols_plot) - 1) / 2) * w, v, w,
                   color="#bbbbbb" if c == "直接泛化" else None, label=NAMES.get(c, c))
        ax.bar_label(b, fmt="%.2f", fontsize=6)
    if upper:
        for j, t in enumerate(inds):
            ax.hlines(upper.get(t, np.nan), j - .45, j + .45, color="black", ls="--", lw=1)
    ax.set_xticks(x, [f"新機台 {t}" for t in inds])
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("Accuracy")
    ax.set_title("E2 無標籤域適應(皆含 E1 參考校正;黑虛線 = 同領域上限)")
    ax.legend(fontsize=8, ncol=6, loc="lower center")
    fig.tight_layout()
    fig.savefig(FIG / "step20_uda.png", dpi=150)
    plt.close(fig)
    print(f"\n圖:{FIG / 'step20_uda.png'}")
    print(f"完成,耗時 {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()