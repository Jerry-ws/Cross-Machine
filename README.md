# PHM2022 — 跨機台故障診斷

[English](README.en.md)

一台鑿岩機的正常壓力和另一台不同。只在已見機台上測試，很容易把機台差異誤認成故障訊號。這個實驗用四台機器訓練，把第五台整台留出，再輪流測完五台。任務是辨識正常與十種故障。

波形 CNN 讀三條壓力訊號，另一支 MLP 讀 63 個人工特徵；融合後做 11 類分類。沒有目標故障標籤時，平均 accuracy 95.9%。如果能取得每類 5 筆目標標籤，accuracy 升到 98.3%，但正常循環的誤報也增加。兩階段警報保留 3.9 次／千筆的低誤報，accuracy 為 97.8%。

## 方法

```mermaid
flowchart LR
    A[三通道壓力循環] --> B[1D CNN]
    C[63 個人工特徵] --> D[MLP]
    B --> E[特徵融合與 11 類分類]
    D --> E
    E --> F[正常或故障警報]
    F -->|判為故障| G[5-shot 模型給故障類別]
    G --> H[若 5-shot 判正常<br/>保留第一階段故障類別]
```

- **跨機台切分：**每次四台來源機器訓練、一台目標機器測試；五台輪流留出，每個設定跑 3 個 seeds。不是把同一機台的循環隨機分到兩側。
- **健康基線：**目標機台 20 筆已知健康參考循環用於波形和特徵中心化；來源訓練資料估計其餘標準化統計。因此「0 個目標標籤」只指 **0 個目標故障標籤**，並非完全看不到目標機台。
- **少量標籤：**5-shot 從目標機台 Adapt split 抽 11 類各 5 筆，共 55 筆，其中 50 筆故障、5 筆正常；Test split 不用於微調。Source-only 模型不讀目標故障標籤。
- **兩階段：**先用 source-only 模型做正常／故障警報。第一階段判故障時，5-shot 模型若也判故障，就用後者的故障類別；若判正常，保留第一階段的故障類別。因此二元警報與第一階段完全相同，多類準確率則可能變動。

健康參考中心化對每台機器分別計算：$x'_m=x_m-\bar x_{m,\mathrm{ref}}$。來源機台的訓練樣本估計後續標準化均值與標準差。融合網路輸出 $z_w=f_{\mathrm{CNN}}(X_{\mathrm{wave}})\in\mathbb R^{128}$ 和 $z_f=f_{\mathrm{MLP}}(X_{\mathrm{feat}})\in\mathbb R^{64}$，串接為 192 維後用 11 類交叉熵訓練。5-shot 從來源模型複製權重，再以目標 Adapt 的 55 筆標籤微調。

令 $s$ 為 source-only 預測、$t$ 為 5-shot 預測，類別 1 表示正常。兩階段輸出為：$\hat y=1$ 若 $s=1$；$\hat y=s$ 若 $s\ne1,t=1$；其餘為 $\hat y=t$。這個備援分支使 $\hat y=1$ 與 $s=1$ 完全等價。

## 資料與成果

[PHM Society 2022 Data Challenge](https://data.phmsociety.org/2022-phm-conference-data-challenge/) 提供鑿岩機壓力感測資料與健康參考；本案只在五台有標籤機器內做 leave-one-machine-out，**不是**官方 blind leaderboard 或 final validation 成績。

| 方法 | 目標微調標籤數 | Accuracy | Macro F1 | 每千筆正常循環誤報 |
|---|---:|---:|---:|---:|
| 舊人工特徵 MLP 參考 | 0 | 89.5% | — | — |
| 波形＋特徵融合 | 0 | **95.9%** | 95.8% | **3.9** |
| 融合後 5-shot 微調 | 55 | **98.3%** | **98.3%** | 10.1 |
| 兩階段警報，5-shot | 55 | 97.8% | 97.8% | **3.9** |

後三列是 5 台 × 3 seeds 的平均。[融合逐機分數](results/fusion/scores.csv)、[兩階段分數](results/two_stage/scores.csv)及兩者的逐筆預測均隨 repo 保留。舊 MLP 的模型與輸入不同，95.9% 對 89.5% 的差距不能全算成某個單獨演算法的貢獻。誤報的分母是正常循環，不是小時。

表格的「0」只表示沒有目標微調標籤；所有設定仍使用 20 筆已知健康參考循環。

![逐機台準確率](docs/img/phm_per_machine_accuracy.png)

Machine 6 是落差最大的一台：source-only 94.6%、5-shot 96.6%、兩階段 96.0%。少量標籤的平均 accuracy 雖高，誤報從 3.9 升到 10.1 次／千筆，部署時不能只挑最高 accuracy 看。

![準確率與誤報取捨](docs/img/phm_alarm_tradeoff.png)

## 重現

從本專案根目錄執行。先依官方資料來源取得 CSV，放在 `data/raw/PHM2022/`。資料準備程式搜尋 `data_`、`ref_` 開頭的 CSV；其輸出是 `data/processed/phm2022_features.csv` 和 `phm2022_cycles.npz`。公開 repo 沒有附原始資料或快取。

```bash
python -m pip install -r requirements.txt
python scripts/prepare_phm2022.py
python scripts/run_waveform_fusion.py --out results/fusion_new
python scripts/run_two_stage_alarm.py --predictions results/fusion_new/predictions.csv --out results/two_stage_new
python -m unittest discover -s tests
```

只重算已公開預測的兩階段表格，可省略前兩步，將 `--predictions` 指向 `results/fusion/predictions.csv`。主程式 `run_waveform_fusion.py` 使用同目錄的 `domain_adaptation.py`、`fewshot_adaptation.py`；`replay_predictions.py` 用保存的權重逐筆 replay，但權重未上傳，需先重訓並加 `--save-models`。保存的本機環境紀錄為 Python 3.12.9、PyTorch 2.11.0+cu128、NumPy 2.5.5、pandas 3.1.1、scikit-learn 1.9.1；`requirements.txt` 是可安裝的版本範圍，並非完整 lockfile。

## 限制

只有五台有標籤機台；五台 × 三 seeds 不能當作十五台獨立設備。公開資料在研究期間已反覆檢視，不是新設備的外部盲測。55 筆目標標籤橫跨 11 類故障，現場可能難收集。少量故障盛行率下的 precision 投影不是產線實測。本案沒有產線部署。

## 相關專案與授權

[Cross-Bearing](https://github.com/Jerry-ws/Cross-Bearing) 測試未見實體軸承；[Cross-Lighting](https://github.com/Jerry-ws/Cross-Lighting) 測試照明改變。原創程式依 [MIT License](LICENSE) 發布；PHM Society 的資料須從原提供者取得，本授權不涵蓋其資料。
