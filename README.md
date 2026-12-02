# PHM2022 — 鑿岩機跨機台故障診斷

[English](README.en.md)

**為什麼要跨機台測試？**早期 Random Forest 對照中，用受測機台自己的有標籤資料訓練，平均準確率為 98.9%；只用其他四台訓練則為 79.2%，健康循環召回率僅 31.8%。兩者用同一批目標 Test 循環評估，但訓練時取得的目標標籤數不同。這個落差說明，只在已見機台上評估不足以驗證跨機台能力。

**不使用目標故障標籤。**本研究以五台 PHM2022 鑿岩機輪流留一台完整機器測試，辨識健康與十種故障。1D CNN 讀取三條壓力波形，MLP 讀取 63 個人工特徵；另以目標機台 20 筆已知健康循環校正兩種輸入。融合模型達到 95.9% 準確率與 99.6% 健康召回率，不使用目標機台故障標籤。

**讓警報更可信。**每類加入 5 筆目標標籤微調後，準確率升至 98.3%，但每千筆健康循環誤報由 3.9 增至 10.1 次。我將「要不要警報」交給原模型，「是哪種故障」交給微調模型；兩階段系統達 97.8% 準確率、99.4% 二元故障召回率，同時維持每千筆健康循環 3.9 次誤報。這些都是離線實驗結果，不是工廠實測效益。

## 跨機台落差從哪裡來

早期只用人工特徵的 Random Forest 對照，在五台機器各自相同的目標 Test 切分上評估。**同機台**設定用目標機台約一半的有標籤循環訓練；**直接跨機台**設定只用其他四台。前者是標籤充足的參考，不能當成零目標標籤方法的公平上限。

| Random Forest 訓練資料 | 平均準確率 | 平均健康召回率 |
|---|---:|---:|
| 目標機台有標籤 Adapt 循環 | 98.9% | 95.7% |
| 其他四台；目標機台不參與訓練 | 79.2% | 31.8% |

這裡是五台機器的平均，沒有神經網路的三個隨機種子。[逐機基準結果](results/transfer_study/step18_baseline.csv)與[重現程式](scripts/run_transfer_baseline.py)已附上。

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

| 方法 | 目標微調標籤數 | 準確率 | Macro F1 | 健康召回率 | 二元故障召回率 | 每千筆健康循環誤報 |
|---|---:|---:|---:|---:|---:|---:|
| 波形＋特徵融合 | 0 | **95.9%** | 95.8% | **99.6%** | 99.4% | **3.9** |
| 融合後 5-shot 微調 | 55 | **98.3%** | **98.3%** | 99.0% | 99.96% | 10.1 |
| 兩階段警報，5-shot | 55 | 97.8% | 97.8% | **99.6%** | 99.4% | **3.9** |

三列皆為 5 台 × 3 seeds 的平均。[融合逐機分數](results/fusion/scores.csv)、[兩階段分數](results/two_stage/scores.csv)及兩者的逐筆預測均隨 repo 保留。誤報的分母是健康循環，不是小時。

表格的「0」只表示沒有目標微調標籤；所有設定仍使用 20 筆已知健康參考循環。

## 無標籤目標適應：有效條件與失效條件

較早的**人工特徵模型**比較了同一 MLP 底座的 MMD 與 DANN；CORAL 使用 Random Forest，並非同架構對照。各方法都先用 20 筆已知健康參考循環做特徵中心化。目標 Adapt 資料在 11 類之間數量平衡，因此約 91% 是故障循環。適應演算法不讀 Adapt 標籤，但這種資料組成比日常運轉樂觀。

| 人工特徵方法；類別平衡的目標 Adapt | 平均準確率 | 平均健康召回率 |
|---|---:|---:|
| MLP，不做適應 | 89.5% | 93.7% |
| MLP + MMD | **96.5%** | 90.2% |
| MLP + DANN | 93.2% | 89.1% |
| Random Forest + CORAL | 87.9% | 69.3% |

當無標籤資料的故障比例降低，MMD 的增益未能維持。以下各列的**目標 Test 切分相同**，只更換目標 Adapt 的資料組成。故障標籤用於建構診斷性資料池，沒有用於無監督方法的訓練。

| 無標籤目標 Adapt 的故障比例 | 特徵 MLP，不做適應 | 特徵 MLP + MMD | MMD 健康召回率 |
|---|---:|---:|---:|
| 0% | 89.5% | 80.6% | 29.3% |
| 1% | 89.5% | 80.8% | 28.6% |
| 5% | 89.5% | 81.6% | 29.2% |
| 20% | 89.5% | 83.6% | 31.6% |
| 類別平衡，約 91% 故障 | 89.5% | **96.5%** | 90.2% |

[平衡資料 UDA 結果](results/transfer_study/step20_uda.csv)、[故障比例敏感度結果](results/transfer_study/step22_realistic_uda.csv)、[UDA 程式](scripts/domain_adaptation.py)與[敏感度程式](scripts/run_realistic_uda.py)提供逐次證據。融合模型的輸入不同，也不使用目標 Adapt 資料；不能把 95.9%／99.6% 寫成與 MMD 96.5%／90.2% 的單一公平勝負。

![逐機台準確率](docs/img/phm_per_machine_accuracy.png)

Machine 6 是落差最大的一台：source-only 94.6%、5-shot 96.6%、兩階段 96.0%。少量標籤的平均 accuracy 雖高，誤報從 3.9 升到 10.1 次／千筆，部署時不能只挑最高 accuracy 看。

![準確率與誤報取捨](docs/img/phm_alarm_tradeoff.png)

## 重現

從本專案根目錄執行。先依官方資料來源取得 CSV，放在 `data/raw/PHM2022/`。資料準備程式搜尋 `data_`、`ref_` 開頭的 CSV；其輸出是 `data/processed/phm2022_features.csv` 和 `phm2022_cycles.npz`。公開 repo 沒有附原始資料或快取。

```bash
python -m pip install -r requirements.txt
python scripts/prepare_phm2022.py
python scripts/run_transfer_baseline.py
python scripts/domain_adaptation.py
python scripts/run_realistic_uda.py
python scripts/run_waveform_fusion.py --out results/fusion_new
python scripts/run_two_stage_alarm.py --predictions results/fusion_new/predictions.csv --out results/two_stage_new
python -m unittest discover -s tests
```

只重算已公開預測的兩階段表格，可省略前兩步，將 `--predictions` 指向 `results/fusion/predictions.csv`。主程式 `run_waveform_fusion.py` 使用同目錄的 `domain_adaptation.py`、`fewshot_adaptation.py`；`replay_predictions.py` 用保存的權重逐筆 replay，但權重未上傳，需先重訓並加 `--save-models`。保存的本機環境紀錄為 Python 3.12.9、PyTorch 2.11.0+cu128、NumPy 2.5.5、pandas 3.1.1、scikit-learn 1.9.1；`requirements.txt` 是可安裝的版本範圍，並非完整 lockfile。

早期程式會在 results 根目錄重新產生 CSV；本次保留的原始結果在[跨機台研究表格](results/transfer_study/)。神經網路適應實驗比逐筆預測測試耗時許多。

## 限制

只有五台有標籤機台；五台 × 三 seeds 不能當作十五台獨立設備。目標 Test 的類別也近乎平衡，與一般工廠故障盛行率不同。公開資料在研究期間已反覆檢視，不是新設備的外部盲測。11 類共 55 筆目標標籤在現場可能難收集。每千筆健康循環誤報是條件比例，不是實測每小時警報數。少量故障盛行率下的 precision 投影不是產線實測。本案沒有產線部署。

## 相關專案與授權

[Cross-Bearing](https://github.com/Jerry-ws/Cross-Bearing) 測試未見實體軸承；[Cross-Lighting](https://github.com/Jerry-ws/Cross-Lighting) 測試照明改變。原創程式依 [MIT License](LICENSE) 發布；PHM Society 的資料須從原提供者取得，本授權不涵蓋其資料。
