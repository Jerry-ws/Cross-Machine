"""Step 21:E3 —— 少量有標籤的域適應(Few-shot DA),PHM 2022 鑿岩機

工廠情境:新機台運轉一段時間後,維修人員確認了「少數幾次」故障(每類 k 筆有標籤)。
只靠這幾筆夠不夠?舊機台的資料還有沒有幫助?要幾筆才追得上同領域上限?

所有方法都建立在 E1 之上(每台機台的特徵減去自己 20 筆正常參考資料的平均)
k = 每一類(含正常)給幾筆新機台的有標籤資料:0、1、3、5、10
  這 k 筆從新機台的 adapt 半部抽;test 半部只用來評估(和 Step 18～20 完全相同)
  每個 k 抽 3 次不同的樣本(抽樣運氣會影響結果),取平均

方法:
  tgt_only_rf : 只用新機台的 k 筆訓練隨機森林(沒有舊機台 → 看「從零開始」要幾筆)
  src_tgt_rf  : 舊機台全部 + 新機台 k 筆(新機台樣本權重 x10)一起訓練隨機森林
  finetune    : 神經網路先用舊機台訓練(= Step 20 的 MLP + E1),再用新機台 k 筆微調
  ssda_mmd    : 半監督域適應,一次訓練三種損失:
                舊機台分類損失 + 新機台 k 筆分類損失 + MMD(新機台 adapt 半部,不看標籤)
                (k = 0 時就等於 Step 20 的 MLP + E1 + MMD)
超參數全部事先固定,不用新機台 test 標籤調參

需要 PyTorch(沒有的話只跑 RF 類方法)
輸出:results/step21_fewshot.csv、results/figures/step21_fewshot.png
"""
from __future__ import annotations

import copy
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
KS = [0, 1, 3, 5, 10]
DRAWS = [0, 1, 2]
TGT_WEIGHT = 10.0
EPOCHS, BATCH, LR = 20, 256, 1e-3
FT_EPOCHS, FT_LR = 50, 3e-4
LAMBDA_MMD = 1.0
NAMES = {"tgt_only_rf": "只用新機台 k 筆(RF)", "src_tgt_rf": "舊機台 + 新 k 筆(RF)",
         "finetune": "舊機台預訓練 → 微調(MLP)", "ssda_mmd": "半監督 DA:k 筆 + MMD(MLP)"}
COLORS = {"tgt_only_rf": "#7f7f7f", "src_tgt_rf": "#1f77b4", "finetune": "#ff7f0e", "ssda_mmd": "#d62728"}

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


def rf_fit_predict(X, y, Xte, w=None):
    m = RandomForestClassifier(n_estimators=200, min_samples_leaf=1 if len(X) < 200 else 2,
                               max_features="sqrt", n_jobs=-1, random_state=SEED)
    return m.fit(X, y, sample_weight=w).predict(Xte)


def sample_k(adapt, k, seed):
    """每一類從 adapt 半部隨機抽 k 筆(有標籤)"""
    if k == 0:
        return adapt.iloc[:0]
    rng = np.random.default_rng(seed)
    idx = [rng.choice(g.index.to_numpy(), size=min(k, len(g)), replace=False)
           for _, g in adapt.groupby("label")]
    return adapt.loc[np.concatenate(idx)]


if HAS_TORCH:
    class Net(nn.Module):
        def __init__(self, d, k):
            super().__init__()
            self.feat = nn.Sequential(nn.Linear(d, 256), nn.ReLU(), nn.Dropout(0.2),
                                      nn.Linear(256, 128), nn.ReLU())
            self.clf = nn.Linear(128, k)

        def forward(self, x):
            return self.clf(self.feat(x))

    def mmd_rbf(a, b):
        x = torch.cat([a, b])
        d2 = torch.cdist(x, x).pow(2)
        pos = d2.detach()[d2.detach() > 0]
        bw = pos.median().clamp(min=1e-6) if pos.numel() else torch.tensor(1.0, device=x.device)
        k = sum(torch.exp(-d2 / (bw * s)) for s in (0.25, 0.5, 1.0, 2.0, 4.0))
        n = len(a)
        return k[:n, :n].mean() + k[n:, n:].mean() - 2 * k[:n, n:].mean()

    class Scaler:
        def __init__(self, Xs):
            self.mu, self.sd = zstats(Xs)

        def __call__(self, X):
            return torch.tensor((X - self.mu) / self.sd, dtype=torch.float32, device=DEVICE)

    def to_y(y):
        return torch.tensor(np.asarray(y) - 1, dtype=torch.long, device=DEVICE)   # 1～11 → 0～10

    def predict(net, Xte_t):
        net.eval()
        with torch.no_grad():
            return net(Xte_t).argmax(1).cpu().numpy() + 1

    def train_joint(Xs_t, ys_t, Xl_t, yl_t, Xu_t, seed, use_mmd):
        """舊機台 CE + (新機台 k 筆 CE) + (MMD 對齊新機台無標籤資料)"""
        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)
        net = Net(Xs_t.shape[1], len(LABELS)).to(DEVICE)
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
                loss = F.cross_entropy(net.clf(hs), ys_t[bi_t])
                if Xl_t is not None and len(Xl_t) > 0:
                    loss = loss + F.cross_entropy(net(Xl_t), yl_t)   # k 筆每一步都用
                if use_mmd:
                    ti = torch.from_numpy(rng.choice(nu, size=len(bi), replace=nu < len(bi))).to(DEVICE)
                    loss = loss + LAMBDA_MMD * lam * mmd_rbf(hs, net.feat(Xu_t[ti]))
                opt.zero_grad()
                loss.backward()
                opt.step()
        return net

    def finetune(pre, Xl_t, yl_t, seed):
        torch.manual_seed(seed)
        net = copy.deepcopy(pre)
        opt = torch.optim.Adam(net.parameters(), lr=FT_LR, weight_decay=1e-4)
        for _ in range(FT_EPOCHS):        # k 筆很少,整批一起訓練
            net.train()
            loss = F.cross_entropy(net(Xl_t), yl_t)
            opt.zero_grad()
            loss.backward()
            opt.step()
        return net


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
    print(f"k(每類有標籤筆數)= {KS};每個 k 抽 {len(DRAWS)} 次")
    if HAS_TORCH:
        print(f"PyTorch {torch.__version__},運算裝置:{DEVICE}"
              + (f"({torch.cuda.get_device_name(0)})" if DEVICE.type == "cuda" else ""))
    else:
        print("[提示] 沒有 PyTorch,只跑 RF 類方法")

    upper, zs_acc = {}, {}
    s18 = OUT / "step18_baseline.csv"
    if s18.exists():
        b = pd.read_csv(s18)
        upper = b[b.setting == "in_domain"].set_index("target").accuracy.to_dict()
        zs_acc = b[b.setting == "zero_shot"].set_index("target").accuracy.to_dict()

    rows = []

    def record(tgt, k, draw, method, y, p):
        rows.append({"target": tgt, "k": k, "draw": draw, "method": method,
                     "accuracy": accuracy_score(y, p),
                     "macro_f1": f1_score(y, p, labels=LABELS, average="macro", zero_division=0),
                     "recall_normal": recall_score(y, p, labels=[1], average=None, zero_division=0)[0]})

    for tgt in inds:
        src = lab_c[lab_c.individual != tgt]
        adapt = lab_c[(lab_c.individual == tgt) & (lab_c.split == "adapt")]
        te = lab_c[(lab_c.individual == tgt) & (lab_c.split == "test")]
        Xs, ys = src[cols].to_numpy(float), src.label.to_numpy()
        Xte, y = te[cols].to_numpy(float), te.label.to_numpy()

        if HAS_TORCH:
            sc = Scaler(Xs)
            Xs_t, ys_t, Xu_t, Xte_t = sc(Xs), to_y(ys), sc(adapt[cols].to_numpy(float)), sc(Xte)
            pre = {d: train_joint(Xs_t, ys_t, None, None, Xu_t, d, use_mmd=False) for d in DRAWS}

        for k in KS:
            for d in DRAWS:
                few = sample_k(adapt, k, seed=1000 * tgt + 10 * k + d)
                Xl, yl = few[cols].to_numpy(float), few.label.to_numpy()
                if k > 0:
                    record(tgt, k, d, "tgt_only_rf", y, rf_fit_predict(Xl, yl, Xte))
                w = np.r_[np.ones(len(Xs)), np.full(len(Xl), TGT_WEIGHT)]
                record(tgt, k, d, "src_tgt_rf", y,
                       rf_fit_predict(np.vstack([Xs, Xl]) if k else Xs, np.r_[ys, yl], Xte,
                                      w if k else None))
                if HAS_TORCH:
                    Xl_t, yl_t = (sc(Xl), to_y(yl)) if k else (None, None)
                    net = finetune(pre[d], Xl_t, yl_t, d) if k else pre[d]
                    record(tgt, k, d, "finetune", y, predict(net, Xte_t))
                    net = train_joint(Xs_t, ys_t, Xl_t, yl_t, Xu_t, d, use_mmd=True)
                    record(tgt, k, d, "ssda_mmd", y, predict(net, Xte_t))
            cur = pd.DataFrame(rows)
            cur = cur[(cur.target == tgt) & (cur.k == k)].groupby("method").accuracy.mean()
            print(f"  新機台 {tgt}  k={k:>2}:" + "  ".join(f"{NAMES[m]} {cur[m]:.1%}"
                                                         for m in NAMES if m in cur)
                  + f"  ({time.time() - t0:.0f}s)")

    res = pd.DataFrame(rows)
    res.to_csv(OUT / "step21_fewshot.csv", index=False, encoding="utf-8-sig")
    order = [m for m in NAMES if m in res.method.unique()]

    per_t = res.groupby(["method", "k", "target"])[["accuracy", "recall_normal"]].mean()
    avg = per_t.groupby(["method", "k"]).mean()
    acc_tab = avg.accuracy.unstack("k").reindex(order)
    print("\n平均 accuracy(5 台新機台平均;欄 = 每類有標籤筆數 k):")
    print(acc_tab.rename(index=NAMES).round(3).to_string())
    print("\n平均「正常」召回率(越高 = 誤報越少):")
    print(avg.recall_normal.unstack("k").reindex(order).rename(index=NAMES).round(2).to_string())
    m1 = per_t.xs(min(inds, key=lambda t: zs_acc.get(t, 1)), level="target").accuracy.unstack("k") \
        .reindex(order) if zs_acc else None
    if m1 is not None:
        hard = min(inds, key=lambda t: zs_acc.get(t, 1))
        print(f"\n最難的新機台 {hard}(直接泛化 {zs_acc[hard]:.1%},上限 {upper.get(hard, np.nan):.1%}):")
        print(m1.rename(index=NAMES).round(3).to_string())
    if upper:
        u = np.mean([upper[t] for t in inds])
        print(f"\n參考:直接泛化平均 {np.mean([zs_acc[t] for t in inds]):.1%};同領域上限平均 {u:.1%}"
              f"(上限 = 用新機台 adapt 半部全部標籤,每類約 150～400 筆)")
        for m in order:
            hit = [k for k in KS if acc_tab.loc[m].get(k, np.nan) >= u - 0.01]
            print(f"  {NAMES[m]:<22} 追到上限 1 分以內需要 k = {hit[0] if hit else '> ' + str(KS[-1])}")

    # ---------- 圖 ----------
    panels = [("5 台新機台平均", None)]
    if m1 is not None:
        panels.append((f"最難的新機台 {hard}", hard))
    fig, axes = plt.subplots(1, len(panels), figsize=(6.2 * len(panels), 4.6), sharey=True)
    for ax, (title, t) in zip(np.atleast_1d(axes), panels):
        for m in order:
            s = (avg.accuracy if t is None else per_t.xs(t, level="target").accuracy).loc[m]
            ax.plot(s.index, s.values, "o-", color=COLORS[m], label=NAMES[m])
        up = (np.mean([upper[i] for i in inds]) if t is None else upper.get(t)) if upper else None
        zs = (np.mean([zs_acc[i] for i in inds]) if t is None else zs_acc.get(t)) if zs_acc else None
        if up:
            ax.axhline(up, color="black", ls="--", lw=1, label="同領域上限")
        if zs:
            ax.axhline(zs, color="gray", ls=":", lw=1, label="直接泛化")
        ax.set_xticks(KS)
        ax.set_xlabel("新機台每類有標籤筆數 k")
        ax.set_title(title)
        ax.grid(alpha=.3)
    np.atleast_1d(axes)[0].set_ylabel("Accuracy(新機台 test 半部)")
    np.atleast_1d(axes)[0].set_ylim(0, 1.02)
    np.atleast_1d(axes)[-1].legend(fontsize=8, loc="lower right")
    fig.suptitle("E3 少量有標籤 DA:要幾筆新機台故障資料才追上上限?(皆含 E1 參考校正)")
    fig.tight_layout()
    fig.savefig(FIG / "step21_fewshot.png", dpi=150)
    plt.close(fig)
    print(f"\n圖:{FIG / 'step21_fewshot.png'}")
    print(f"完成,耗時 {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()