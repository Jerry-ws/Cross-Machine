"""Step 17:PHM 2022 鑿岩機資料 —— 讀取、檢查、清理、特徵萃取、切分

資料:8 台機台個體(以控制參數模擬不同機台設定),3 個壓力感測器(pin、pdmp、po),50 kHz
  每一列 = 一次衝擊循環:第 1 欄是標籤(1 = 正常、2～11 = 10 種故障、0 = 未公開),
  後面是壓力波形(長度 556～748 點,每列不同)
  data_<感測器><機台>.csv:故障分類資料
  ref_<感測器><機台>.csv :該機台的正常參考資料(新機台校正用)
  有標籤的機台:training 資料夾裡的 5 台;testing / validation 的機台標籤未公開

清理與檢查:
  1. 三個感測器的列數、標籤是否一致(同一列 = 同一次衝擊)
  2. NaN / 空值 / 長度異常
  3. 每台機台每一類的樣本數
  4. 參考資料是否帶標籤欄(自動判斷:第 1 欄在三個感測器完全相同且為整數 → 視為標籤)

輸出:
  data/processed/phm2022_cycles.npz    固定長度波形 X (N, 3, L)、標籤、機台、是否參考資料、切分
  data/processed/phm2022_features.csv  每次衝擊一列,3 感測器 x 22 個特徵
  data/processed/phm2022_inspect.csv   每台機台每類樣本數
  results/figures/phm2022_waveforms.png 同一類在不同機台的平均波形(看跨機台差異)

切分(之後做 DA 用,避免拿測試資料做適應):
  每台機台、每一類,依原始順序:前 50% = adapt(適應用),後 50% = test(只能評估)
"""
from __future__ import annotations

import csv
import re
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import kurtosis, skew  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw" / "PHM2022"
OUT = ROOT / "data" / "processed"
FIG = ROOT / "results" / "figures"
OUT.mkdir(parents=True, exist_ok=True)
FIG.mkdir(parents=True, exist_ok=True)

SENSORS = ["pin", "pdmp", "po"]
FS = 50000
N_BANDS = 10
PAT = re.compile(r"(data|ref)_(pdmp|pin|po)(\d+)\.csv$", re.I)

plt.rcParams["font.sans-serif"] = ["Microsoft JhengHei", "Microsoft YaHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def read_rows(path):
    rows = []
    with open(path, newline="") as f:
        for r in csv.reader(f):
            vals = [v for v in r if v.strip() != ""]
            if vals:
                rows.append(np.asarray(vals, dtype=float))
    return rows


def first_col_is_label(rows_by_sensor):
    """第 1 欄在三個感測器完全相同、且都是 0～11 的整數 → 是標籤欄"""
    firsts = [np.array([r[0] for r in rows]) for rows in rows_by_sensor]
    same = all(len(f) == len(firsts[0]) and np.array_equal(f, firsts[0]) for f in firsts)
    integral = np.all(np.mod(firsts[0], 1) == 0) and firsts[0].min() >= 0 and firsts[0].max() <= 11
    return bool(same and integral)


def features(x):
    n = len(x)
    d = np.abs(np.diff(x))
    spec = np.abs(np.fft.rfft(x - x.mean())) ** 2
    bands = np.array_split(spec[1:], N_BANDS)
    tot = spec[1:].sum() + 1e-12
    out = {"mean": x.mean(), "std": x.std(), "min": x.min(), "max": x.max(),
           "p2p": x.max() - x.min(), "rms": np.sqrt(np.mean(x ** 2)),
           "skew": skew(x), "kurt": kurtosis(x, fisher=False),
           "argmax": np.argmax(x) / n, "argmin": np.argmin(x) / n,
           "mean_abs_diff": d.mean(), "length": n}
    for i, b in enumerate(bands):
        out[f"band{i}"] = b.sum() / tot
    return out


def main():
    t0 = time.time()
    files = {}
    unknown = []
    for p in RAW.rglob("*.csv"):
        m = PAT.search(p.name)
        if m:
            files[(m.group(1).lower(), m.group(2).lower(), int(m.group(3)))] = p
        else:
            unknown.append(p.name)
    if not files:
        sys.exit(f"[錯誤] 在 {RAW} 找不到 data_/ref_ 開頭的 csv")
    if unknown:
        print(f"[注意] 無法辨識的檔案(略過):{unknown[:10]}")
    inds = sorted({k[2] for k in files})
    print(f"找到機台:{inds}")

    records, waves = [], []
    report = []
    for ind in inds:
        for kind in ("data", "ref"):
            if not all((kind, s, ind) in files for s in SENSORS):
                miss = [s for s in SENSORS if (kind, s, ind) not in files]
                print(f"  [注意] 機台 {ind} 的 {kind} 缺少感測器 {miss}")
                continue
            rows = {s: read_rows(files[(kind, s, ind)]) for s in SENSORS}
            n = {s: len(rows[s]) for s in SENSORS}
            if len(set(n.values())) != 1:
                print(f"  [錯誤] 機台 {ind} {kind} 三個感測器列數不同:{n},略過")
                continue
            has_label = first_col_is_label([rows[s] for s in SENSORS])
            if kind == "data" and not has_label:
                print(f"  [錯誤] 機台 {ind} data 的第 1 欄不像標籤,請檢查格式")
                continue
            nrow = n["pin"]
            bad = 0
            for i in range(nrow):
                lab = int(rows["pin"][i][0]) if has_label else 1   # 參考資料 = 正常
                sigs = [rows[s][i][1:] if has_label else rows[s][i] for s in SENSORS]
                L = min(len(z) for z in sigs)
                if L < 100 or any(not np.isfinite(z).all() for z in sigs):
                    bad += 1
                    continue
                sigs = [z[:L] for z in sigs]
                waves.append(sigs)
                records.append({"individual": ind, "is_ref": int(kind == "ref"), "label": lab,
                                "row": i, "orig_length": L,
                                "labeled": int(lab != 0)})
            lens = [len(rows["pin"][i]) - int(has_label) for i in range(nrow)]
            print(f"  機台 {ind} {kind:<4} {nrow:>6} 列  標籤欄={'有' if has_label else '無(視為正常)'}  "
                  f"長度 {min(lens)}～{max(lens)}  壞列 {bad}")

    meta = pd.DataFrame(records)
    if meta.empty:
        sys.exit("[錯誤] 沒有讀到任何資料")

    # ---------- 切分:每台機台、每類,前 50% adapt、後 50% test ----------
    meta["order_in_class"] = meta.groupby(["individual", "is_ref", "label"]).cumcount()
    cnt = meta.groupby(["individual", "is_ref", "label"]).row.transform("size")
    meta["split"] = np.where(meta.order_in_class < cnt / 2, "adapt", "test")
    meta.loc[meta.is_ref == 1, "split"] = "ref"

    # ---------- 固定長度波形 ----------
    L_fix = int(meta.orig_length.min())
    X = np.stack([[z[:L_fix] for z in w] for w in waves]).astype(np.float32)
    np.savez_compressed(OUT / "phm2022_cycles.npz", X=X, y=meta.label.to_numpy(),
                        individual=meta.individual.to_numpy(), is_ref=meta.is_ref.to_numpy(),
                        split=meta.split.to_numpy(), sensors=np.array(SENSORS), L=L_fix)
    print(f"\n固定長度波形:{X.shape}(截到最短長度 {L_fix} 點 = {L_fix / FS * 1000:.1f} ms)")

    # ---------- 特徵 ----------
    print("計算特徵中…")
    feats = []
    for w in waves:
        r = {}
        for s, z in zip(SENSORS, w):
            r.update({f"{s}_{k}": v for k, v in features(z[:L_fix]).items()})
        feats.append(r)
    F = pd.concat([meta.reset_index(drop=True), pd.DataFrame(feats)], axis=1)
    F.to_csv(OUT / "phm2022_features.csv", index=False, encoding="utf-8-sig")

    # ---------- 檢查報告 ----------
    tab = meta[meta.is_ref == 0].pivot_table(index="individual", columns="label",
                                             values="row", aggfunc="size", fill_value=0)
    tab["總數"] = tab.sum(axis=1)
    ref_n = meta[meta.is_ref == 1].groupby("individual").size().rename("參考資料")
    tab = tab.join(ref_n)
    tab.to_csv(OUT / "phm2022_inspect.csv", encoding="utf-8-sig")
    print("\n每台機台各類樣本數(欄 = 標籤;0 = 未公開):")
    print(tab.to_string())
    labeled_inds = sorted(int(i) for i in meta[(meta.is_ref == 0) & (meta.label > 0)].individual.unique())
    print(f"\n有標籤的機台:{labeled_inds}(之後做留一台測試)")
    print("切分筆數:")
    print(meta[meta.individual.isin(labeled_inds)].groupby(["individual", "split"]).size()
          .unstack(fill_value=0).to_string())

    # ---------- 圖:同一類在不同機台的平均波形 ----------
    show = [1, 2, 6, 11]
    fig, axes = plt.subplots(len(show), 1, figsize=(10, 2.6 * len(show)), sharex=True)
    t_ms = np.arange(L_fix) / FS * 1000
    for ax, lab in zip(axes, show):
        for ind in labeled_inds:
            m = ((meta.individual == ind) & (meta.label == lab) & (meta.is_ref == 0)).to_numpy()
            if m.any():
                ax.plot(t_ms, X[m, 0].mean(0), lw=1, label=f"機台 {ind}")
        ax.set_title(f"類別 {lab}{'(正常)' if lab == 1 else ''}:pin 感測器平均波形")
        ax.grid(alpha=.3)
        ax.legend(fontsize=7, ncol=5)
    axes[-1].set_xlabel("時間 (ms)")
    fig.suptitle("同一類別在不同機台的波形:差異越大,跨機台越難", fontsize=12)
    fig.tight_layout()
    fig.savefig(FIG / "phm2022_waveforms.png", dpi=130)
    plt.close(fig)

    print(f"\n輸出:{OUT / 'phm2022_features.csv'}({len(F)} 列 x {F.shape[1]} 欄)")
    print(f"圖:{FIG / 'phm2022_waveforms.png'}")
    print(f"完成,耗時 {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()