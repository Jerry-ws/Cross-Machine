# PHM2022 — 鑿岩機跨機台故障診斷

[English](README.en.md)

故障診斷模型換到一台沒看過的新機台時，準確率常常會明顯下降，最常見的狀況是把正常的循環誤判成故障。我用 PHM 2022 的五台鑿岩機測試：在完全沒有新機台故障標籤的情況下，模型能不能分辨正常狀態和十種故障。

重點：

- 用其他四台機器訓練、拿第五台測試，五台輪流。新機台只提供 20 筆已知正常的循環做校正，不用任何故障標籤，準確率 95.9%，健康召回率 99.6%。
- 每一類再補 5 筆新機台的標籤做微調，準確率升到 98.3%，但每 1,000 筆正常循環的誤報從 3.9 次增加到 10.1 次。
- 改成兩階段：原本的模型決定要不要發警報，微調後的模型決定是哪一種故障。準確率 97.8%，故障召回率 99.4%，誤報維持在 3.9 次。
- 以上都是離線實驗的結果，不是工廠實際上線的效益。

名詞說明：健康召回率是「正常的循環被正確判成正常」的比例；故障召回率是「故障的循環有被判成故障（不論判成哪一種故障）」的比例。

## 為什麼要測跨機台

我先用 Random Forest 做了一個簡單的對照，兩種訓練方式都在同一批目標機台的測試循環上評估：

| Random Forest 的訓練資料 | 平均準確率 | 平均健康召回率 |
|---|---:|---:|
| 目標機台自己有標籤的循環（約一半） | 98.9% | 95.7% |
| 只用其他四台，目標機台不參與訓練 | 79.2% | 31.8% |

用目標機台自己的資料訓練，幾乎都判對；換成只用其他機台訓練，準確率掉到 79.2%，而且正常循環只有 31.8% 被判成正常，大部分都被誤判成故障。

這兩列是五台機器的平均，沒有跑多個隨機種子。[逐機台結果](results/transfer_study/step18_baseline.csv)、[程式](scripts/run_transfer_baseline.py)。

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

- 跨機台切分：每次用四台機器訓練、一台測試，五台輪流，每個設定跑 3 個隨機種子。同一台機器的循環不會同時出現在訓練和測試裡。
- 健康基線校正：每台機器的感測數值水準不太一樣。我用目標機台 20 筆已知正常的循環，算出它的「正常水準」，再把波形和特徵都減掉這個水準。其他標準化用的平均和標準差，則來自訓練用的四台機器。所以「0 個目標標籤」是指沒用任何故障標籤，不是完全沒看過目標機台。
- 模型：1D CNN 讀三條壓力波形，MLP 讀 63 個人工特徵，兩邊的輸出接起來，再判斷是 11 類中的哪一類（正常加 10 種故障）。
- 少量標籤（5-shot）：從目標機台的 Adapt 資料裡，每類抽 5 筆，共 55 筆（50 筆故障、5 筆正常），拿來微調模型。測試用的 Test 資料不參與微調。沒有微調的版本（source-only）完全不看目標機台的故障標籤。
- 兩階段警報：先用沒微調的模型判斷正常還是故障。判成故障時，再用微調後的模型決定是哪一種故障；如果微調模型反而判成正常，就保留第一階段的故障類別。所以要不要發警報，結果和沒微調的模型完全一樣，只有故障類別可能不同。

健康基線校正對每台機器 $`m`$ 分別計算，每個數值減掉該機台正常參考循環的平均：

```math
x'_m = x_m - \bar x_{m,\mathrm{ref}}
```

CNN 輸出 128 維、MLP 輸出 64 維，接成 192 維後用 11 類交叉熵訓練：

```math
z_w = f_{\mathrm{CNN}}(X_{\mathrm{wave}}) \in \mathbb R^{128}, \qquad z_f = f_{\mathrm{MLP}}(X_{\mathrm{feat}}) \in \mathbb R^{64}
```

5-shot 模型先複製訓練好的模型權重，再用目標機台那 55 筆標籤微調。

兩階段的規則：$`s`$ 是沒微調模型的預測，$`t`$ 是微調模型的預測，類別 1 代表正常。

```math
\hat y =
\begin{cases}
1 & \text{if } s = 1 \\
s & \text{if } s \ne 1,\ t = 1 \\
t & \text{otherwise}
\end{cases}
```

也就是說，第一階段判正常，最後就是正常；第一階段判故障，最後就一定是某一種故障（$`\hat y = 1 \iff s = 1`$）。

## 資料與成果

資料來自 [PHM Society 2022 Data Challenge](https://data.phmsociety.org/2022-phm-conference-data-challenge/)，包含鑿岩機的壓力感測資料和每台機器的正常參考循環。我只在五台有標籤的機器之間輪流留一台測試（leave-one-machine-out），所以這些數字不能直接和比賽排行榜上的成績比較。

| 方法 | 目標機台微調標籤數 | 準確率 | Macro F1 | 健康召回率 | 故障召回率 | 每 1,000 筆正常循環的誤報 |
|---|---:|---:|---:|---:|---:|---:|
| 波形＋特徵融合 | 0 | 95.9% | 95.8% | 99.6% | 99.4% | 3.9 |
| 融合後 5-shot 微調 | 55 | 98.3% | 98.3% | 99.0% | 99.96% | 10.1 |
| 兩階段警報，5-shot | 55 | 97.8% | 97.8% | 99.6% | 99.4% | 3.9 |

- 三列都是 5 台機器 × 3 個種子的平均。
- 誤報是用正常循環的筆數當分母，不是每小時幾次。
- 表中的「0」是指沒有用目標機台的標籤微調；所有設定都仍然用了那 20 筆正常參考循環。
- [融合模型逐機分數](results/fusion/scores.csv)、[兩階段分數](results/two_stage/scores.csv)，以及兩者的逐筆預測都放在 repo 裡。

## 不用標籤的領域適應：什麼時候有用、什麼時候失效

不用標籤的領域適應（UDA）是讓模型看目標機台沒有標籤的資料，自己調整成適合新機台。我在較早的人工特徵模型上試了三種方法：

- MMD 和 DANN 用同一個 MLP，可以直接互相比較。
- CORAL 用的是 Random Forest，架構不同，只能當參考。
- 三種方法都先用 20 筆正常參考循環做校正。

| 人工特徵方法（目標 Adapt 資料各類數量相同） | 平均準確率 | 平均健康召回率 |
|---|---:|---:|
| MLP，不做適應 | 89.5% | 93.7% |
| MLP + MMD | 96.5% | 90.2% |
| MLP + DANN | 93.2% | 89.1% |
| Random Forest + CORAL | 87.9% | 69.3% |

MMD 看起來很有效，但有一個前提：拿來做適應的目標 Adapt 資料，11 類的數量一樣多，所以大約 91% 都是故障循環。適應方法本身沒有讀這些標籤，但實際工廠大部分時間都在正常運轉，故障很少，這樣的資料組成不符合實際情況。

所以我把無標籤資料裡的故障比例調低再測一次，測試用的 Test 資料保持不變：

| 無標籤 Adapt 資料的故障比例 | 人工特徵 MLP，不做適應 | 人工特徵 MLP + MMD | MMD 的健康召回率 |
|---|---:|---:|---:|
| 0% | 89.5% | 80.6% | 29.3% |
| 1% | 89.5% | 80.8% | 28.6% |
| 5% | 89.5% | 81.6% | 29.2% |
| 20% | 89.5% | 83.6% | 31.6% |
| 各類數量相同，約 91% 故障 | 89.5% | 96.5% | 90.2% |

故障比例在 20% 以下時，MMD 反而比不做適應更差，健康召回率掉到 30% 左右。我用故障標籤來組出不同故障比例的資料池，但適應方法訓練時看不到這些標籤。

相關檔案：[各類平衡時的 UDA 結果](results/transfer_study/step20_uda.csv)、[故障比例敏感度結果](results/transfer_study/step22_realistic_uda.csv)、[UDA 程式](scripts/domain_adaptation.py)、[敏感度程式](scripts/run_realistic_uda.py)。

融合模型用的輸入不同，也沒有用目標機台的 Adapt 資料，所以不能把它的 95.9%／99.6% 和 MMD 的 96.5%／90.2% 當成公平的直接比較。

![逐機台準確率](docs/img/phm_per_machine_accuracy.png)

最難的是 Machine 6：沒微調 94.6%、5-shot 96.6%、兩階段 96.0%。5-shot 的平均準確率雖然最高，但誤報從每千筆 3.9 次增加到 10.1 次，實際使用時不能只看準確率。所以我採用兩階段的做法：故障類別交給微調模型判斷，要不要發警報仍由沒微調的模型決定，誤報就維持在原本的水準。

![準確率與誤報的取捨](docs/img/phm_alarm_tradeoff.png)

## 重現

從 repo 根目錄執行。先到官方網站下載 CSV，放在 `data/raw/PHM2022/`。`prepare_phm2022.py` 會讀取 `data_` 和 `ref_` 開頭的 CSV，產生 `data/processed/phm2022_features.csv` 和 `phm2022_cycles.npz`。repo 裡沒有附原始資料和快取檔。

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

- 只想用已公開的預測結果重算兩階段的表格：跳過前兩步，把 `--predictions` 指到 `results/fusion/predictions.csv`。
- `run_waveform_fusion.py` 會用到同資料夾的 `domain_adaptation.py` 和 `fewshot_adaptation.py`。
- `replay_predictions.py` 需要訓練好的模型權重，但權重沒有上傳，要先加 `--save-models` 重新訓練。
- 我的執行環境：Python 3.12.9、PyTorch 2.11.0+cu128、NumPy 2.5.5、pandas 3.1.1、scikit-learn 1.9.1。`requirements.txt` 寫的是版本範圍，安裝到的版本可能和我的不完全一樣。
- README 裡引用的早期實驗結果放在 [results/transfer_study](results/transfer_study/)。重新執行那幾支早期程式時，新結果會存在 `results/` 最外層，不會覆蓋原本的檔案。
- 神經網路的領域適應實驗要跑比較久。

## 限制

- 只有五台有標籤的機器。5 台 × 3 個種子不等於 15 台獨立的機器。
- 測試資料裡各類的數量差不多，和工廠裡故障很少見的情況不同。
- 開發過程中一直在看這份公開資料，所以這不是對全新機台的外部盲測。
- 11 類各 5 筆、共 55 筆的目標標籤，在現場可能不容易收集。
- 「每千筆正常循環的誤報」是比例，不是實際每小時會跳幾次警報。
- 依低故障比例推算出來的精確率（precision），不是產線實測的數字。
- 沒有在產線上部署過。

## 相關專案與授權

[Cross-Bearing](https://github.com/Jerry-ws/Cross-Bearing) 測試沒看過的實體軸承，[Cross-Lighting](https://github.com/Jerry-ws/Cross-Lighting) 測試照明條件改變。程式碼採用 [MIT License](LICENSE)；PHM Society 的資料要從原提供者取得，不在這個授權範圍內。
