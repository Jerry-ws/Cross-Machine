# PHM2022 — Cross-Machine Rock-Drill Fault Diagnosis

[繁體中文](README.md)

A fault diagnosis model often loses a lot of accuracy when it moves to a machine it has never seen. The most common problem is that it mistakes normal cycles for faults. I used the PHM 2022 data to test whether a model can tell normal operation from ten fault types on a new machine, without any fault labels from that machine.

The data comes from one rock drill measured in a test cell. The organisers used the test cell's control parameters (pressures, forces and flows) to emulate different rock-drill individuals, and the faults were introduced on purpose. There are five labeled individuals. Below, "machine" means one of these emulated individuals, not a separate physical machine.

Highlights:

- Trained on four machine individuals and tested on the fifth, rotating through all five. The new machine only provides 20 known-healthy cycles for calibration and no fault labels. Accuracy is 95.9% and healthy recall is 99.6%.
- Fine-tuning with 5 labeled cycles per class from the new machine raises accuracy to 98.3%, but false alarms rise from 3.9 to 10.1 per 1,000 healthy cycles.
- A two-stage setup lets the original model decide whether to raise an alarm and the fine-tuned model decide which fault it is. Accuracy is 97.8%, fault recall is 99.4%, and false alarms stay at 3.9.
- All of these are offline results, not measured gains in a real factory.

Terms: healthy recall is the share of healthy cycles correctly called healthy. Fault recall is the share of faulty cycles called a fault of any type.

## Why test across machines

I first ran a simple Random Forest comparison. Both training setups were scored on the same test cycles of each target machine:

| Random Forest training data | Mean accuracy | Mean healthy recall |
|---|---:|---:|
| The target machine's own labeled cycles (about half) | 98.9% | 95.7% |
| Only the other four individuals; target individual not used | 79.2% | 31.8% |

Trained on the target machine's own data, the model gets almost everything right. Trained only on the other machines, accuracy drops to 79.2%, and only 31.8% of healthy cycles are called healthy, so most of them are mistaken for faults.

Both rows are averages over the five individuals, with no repeated random seeds. [Per-machine results](results/transfer_study/step18_baseline.csv), [script](scripts/run_transfer_baseline.py).

## Method

```mermaid
flowchart LR
    A[Three pressure waveforms] --> B[1D CNN]
    C[63 engineered features] --> D[MLP]
    B --> E[Fusion and 11-class prediction]
    D --> E
    E --> F[Healthy or fault alarm]
    F -->|Fault| G[5-shot model names the fault]
    G --> H[If 5-shot says healthy<br/>keep first-stage fault class]
```

- Cross-machine split: each run trains on four individuals and tests on one, rotating through all five, with 3 random seeds per setting. Cycles from the same individual are never split between training and testing.
- Healthy-reference calibration: each individual's sensor values sit at a slightly different level. I use 20 known-healthy cycles from the target machine to find its normal level and subtract it from both the waveforms and the features. The other scaling statistics come from the four training machines. So "zero target labels" means no fault labels, not that the target machine is never seen.
- Model: a 1D CNN reads the three pressure waveforms and an MLP reads 63 engineered features. Their outputs are joined and the model picks one of 11 classes (healthy plus 10 faults).
- Few labels (5-shot): 5 cycles per class are drawn from the target machine's Adapt data, 55 in total (50 faulty, 5 healthy), and used to fine-tune the model. The Test data is never used for fine-tuning. The version without fine-tuning (source-only) never sees any target fault labels.
- Two-stage alarm: the model without fine-tuning first decides healthy or fault. If it says fault, the fine-tuned model decides which fault. If the fine-tuned model says healthy instead, the first-stage fault class is kept. So the alarm decision is exactly the same as the model without fine-tuning; only the fault class can change.

Healthy-reference calibration is done separately for each individual $`m`$, subtracting the mean of that individual's healthy reference cycles:

```math
x'_m = x_m - \bar x_{m,\mathrm{ref}}
```

The CNN outputs 128 numbers and the MLP 64. They are joined into 192 and trained with 11-class cross-entropy:

```math
z_w = f_{\mathrm{CNN}}(X_{\mathrm{wave}}) \in \mathbb R^{128}, \qquad z_f = f_{\mathrm{MLP}}(X_{\mathrm{feat}}) \in \mathbb R^{64}
```

The 5-shot model starts from a copy of the trained model and is fine-tuned on the 55 target labels.

Two-stage rule: $`s`$ is the prediction without fine-tuning, $`t`$ is the fine-tuned prediction, and class 1 means healthy.

```math
\hat y =
\begin{cases}
1 & \text{if } s = 1 \\
s & \text{if } s \ne 1,\ t = 1 \\
t & \text{otherwise}
\end{cases}
```

In other words, if the first stage says healthy, the final answer is healthy; if it says fault, the final answer is always some fault ($`\hat y = 1 \iff s = 1`$).

## Data and results

The data comes from the [PHM Society 2022 Data Challenge](https://data.phmsociety.org/2022-phm-conference-data-challenge/). It has rock-drill pressure measurements and healthy reference cycles for each individual. According to the [official data description](https://data.phmsociety.org/wp-content/uploads/sites/9/2022/06/PHM2022_Data_Challenge_Description.pdf), the data was recorded from one instrumented hydraulic rock drill running in a test cell. Differences between individuals were emulated with the test cell's control parameters instead of physically changing parts or machines, and faults were introduced in a controlled way. I only rotate the test individual among the five labeled ones (leave-one-machine-out), so these numbers cannot be compared directly with the challenge leaderboard.

| Method | Target fine-tuning labels | Accuracy | Macro F1 | Healthy recall | Fault recall | False alarms / 1,000 healthy cycles |
|---|---:|---:|---:|---:|---:|---:|
| Waveform + feature fusion | 0 | 95.9% | 95.8% | 99.6% | 99.4% | 3.9 |
| Fusion, 5-shot fine-tuning | 55 | 98.3% | 98.3% | 99.0% | 99.96% | 10.1 |
| Two-stage alarm, 5-shot | 55 | 97.8% | 97.8% | 99.6% | 99.4% | 3.9 |

- Each row averages 5 individuals × 3 seeds.
- False alarms are counted per healthy cycle, not per hour.
- "0" means no fine-tuning labels from the target machine; every setting still uses the 20 healthy reference cycles.
- [Fusion scores per machine](results/fusion/scores.csv), [two-stage scores](results/two_stage/scores.csv) and the per-cycle predictions of both are in the repo.

## Adapting without labels: when it helps and when it fails

Unsupervised domain adaptation (UDA) lets a model look at unlabeled data from the target machine and adjust itself to it. I tried three methods on an earlier model that uses engineered features only:

- MMD and DANN use the same MLP, so they can be compared directly.
- CORAL uses a Random Forest, a different model, so it is only a reference.
- All three first calibrate with the 20 healthy reference cycles.

| Feature-only method (target Adapt data with equal class counts) | Mean accuracy | Mean healthy recall |
|---|---:|---:|
| MLP, no adaptation | 89.5% | 93.7% |
| MLP + MMD | 96.5% | 90.2% |
| MLP + DANN | 93.2% | 89.1% |
| Random Forest + CORAL | 87.9% | 69.3% |

MMD looks strong, but there is a catch. The target Adapt data used for adaptation has the same number of cycles in each of the 11 classes, so about 91% of it is faulty. The adaptation methods never read these labels, but a real machine runs normally most of the time and faults are rare, so this mix does not match real operation.

So I lowered the share of faults in the unlabeled data and tested again, keeping the Test data the same:

| Fault share in unlabeled Adapt data | Feature MLP, no adaptation | Feature MLP + MMD | MMD healthy recall |
|---|---:|---:|---:|
| 0% | 89.5% | 80.6% | 29.3% |
| 1% | 89.5% | 80.8% | 28.6% |
| 5% | 89.5% | 81.6% | 29.2% |
| 20% | 89.5% | 83.6% | 31.6% |
| Equal class counts, about 91% faults | 89.5% | 96.5% | 90.2% |

With a fault share of 20% or less, MMD is worse than no adaptation at all, and its healthy recall drops to about 30%. I used the fault labels to build pools with different fault shares, but the adaptation methods never see these labels during training.

Files: [UDA results with equal class counts](results/transfer_study/step20_uda.csv), [fault-share sensitivity results](results/transfer_study/step22_realistic_uda.csv), [UDA script](scripts/domain_adaptation.py), [sensitivity script](scripts/run_realistic_uda.py).

The fusion model uses different inputs and no target Adapt data, so its 95.9% / 99.6% and MMD's 96.5% / 90.2% are not a fair head-to-head comparison.

![Accuracy by held-out machine](docs/img/phm_per_machine_accuracy.png)

Machine 6 is the hardest: 94.6% without fine-tuning, 96.6% with 5-shot and 96.0% with two stages. 5-shot has the highest average accuracy, but false alarms go up from 3.9 to 10.1 per 1,000 healthy cycles, so accuracy alone is not enough to choose a model for real use. That is why I use the two-stage setup: the fine-tuned model names the fault, while the model without fine-tuning still decides whether to raise an alarm, so false alarms stay at the original level.

![Accuracy and false-alarm tradeoff](docs/img/phm_alarm_tradeoff.png)

## Reproduce

Run from the repo root. Download the CSV files from the official site and put them in `data/raw/PHM2022/`. `prepare_phm2022.py` reads the CSV files starting with `data_` and `ref_` and writes `data/processed/phm2022_features.csv` and `phm2022_cycles.npz`. The raw data and caches are not included in this repo.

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

- To recompute only the two-stage table from the published predictions, skip the first two steps and point `--predictions` to `results/fusion/predictions.csv`.
- `run_waveform_fusion.py` uses `domain_adaptation.py` and `fewshot_adaptation.py` from the same folder.
- `replay_predictions.py` needs trained model weights. They are not uploaded, so retrain with `--save-models` first.
- My environment: Python 3.12.9, PyTorch 2.11.0+cu128, NumPy 2.5.5, pandas 3.1.1, scikit-learn 1.9.1. `requirements.txt` lists version ranges, so the versions you install may not exactly match mine.
- The early-experiment results cited in this README are in [results/transfer_study](results/transfer_study/). Rerunning those early scripts saves new results at the top of `results/` and does not overwrite the original files.
- The neural-network adaptation runs take a long time.

## Limitations

- All five individuals come from the same rock drill. Their differences were emulated in a test cell with control parameters, and the faults were introduced on purpose. Real machines in the field may differ more, so these results do not directly show performance across physical machines or in a factory.
- Only five labeled individuals. 5 individuals × 3 seeds is not the same as 15 independent individuals.
- The test data has about the same number of cycles in each class, unlike a real factory where faults are rare.
- I looked at this public data throughout the project, so this is not a blind test on a brand-new machine.
- 55 target labels (5 for each of 11 classes) may be hard to collect on site.
- False alarms per 1,000 healthy cycles are a rate, not the number of alarms you would actually see per hour.
- Precision estimated for a low fault share is a projection, not a number measured on a production line.
- The model has not been deployed on a production line.

## Related projects and license

[Cross-Bearing](https://github.com/Jerry-ws/Cross-Bearing) tests unseen physical bearings, and [Cross-Lighting](https://github.com/Jerry-ws/Cross-Lighting) tests changes in lighting. The code is released under the [MIT License](LICENSE). The PHM Society data must be obtained from its provider and is not covered by this license.
