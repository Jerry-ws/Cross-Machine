# PHM2022 — Cross-Machine Rock-Drill Fault Diagnosis

[繁體中文](README.md)

**Why transfer matters.** In an early Random Forest control, mean accuracy was 98.9% when training on labeled cycles from the evaluated machine, but 79.2% when training only on the other four; healthy-cycle recall in the latter setting was 31.8%. The same target Test cycles were used, but the training label budgets differ. The gap shows why evaluating on a genuinely held-out machine matters.

**Diagnosis without target fault labels.** This study rotates a complete held-out machine across five PHM2022 rock drills and classifies healthy operation plus ten fault types. A 1D CNN reads three pressure waveforms, an MLP reads 63 engineered features, and 20 known-healthy target reference cycles center both inputs. The fused model achieves 95.9% accuracy and 99.6% healthy recall without target fault labels.

**An alarm designed around false positives.** Fine-tuning with five labeled target cycles per class raises accuracy to 98.3%, but false alarms rise from 3.9 to 10.1 per 1,000 healthy cycles. A two-stage rule lets the original model decide whether to alarm and the fine-tuned model name the fault. It retains 97.8% accuracy and 99.4% binary fault recall while keeping false alarms at 3.9 per 1,000 healthy cycles. These are offline results, not measured factory outcomes.

## Why cross-machine testing matters

The early feature-only Random Forest control uses the same five held-out target Test splits. Its **in-domain** row trains on roughly half of each target machine's labeled cycles; its **zero-shot** row trains on the other four machines. The in-domain number is a label-rich reference, not a fair zero-label upper bound.

| Training data for Random Forest | Mean accuracy | Mean healthy recall |
|---|---:|---:|
| Target machine's labeled Adapt cycles | 98.9% | 95.7% |
| Four other machines; no target training cycles | 79.2% | 31.8% |

These are five machine means, with no neural-network seed averaging. [Per-machine baseline scores](results/transfer_study/step18_baseline.csv) and the [baseline script](scripts/run_transfer_baseline.py) are included.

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

- **Split:** four source machines for training and one whole target machine for evaluation, rotated across five machines and three seeds.
- **Healthy reference:** 20 known healthy target cycles center the waveform and feature inputs. Other scaling statistics come from source training data. “No target labels” means **no target fault labels**, not no target data.
- **Few-shot:** five labeled cycles for each of 11 classes come from target Adapt: 50 fault cycles and five healthy cycles, 55 labels in total. Target Test stays separate.
- **Two-stage alarm:** the source-only model decides whether to raise an alarm. If it predicts a fault, the 5-shot model supplies the fault class unless it predicts healthy; in that case the first-stage fault class is retained. Binary alarms are therefore identical to the source-only model's alarms.

Healthy-reference centering is computed per machine: $x'_m=x_m-\bar x_{m,\mathrm{ref}}$. Subsequent scaling statistics come from source training cycles. The network produces $z_w=f_{\mathrm{CNN}}(X_{\mathrm{wave}})\in\mathbb R^{128}$ and $z_f=f_{\mathrm{MLP}}(X_{\mathrm{feat}})\in\mathbb R^{64}$, concatenates them into 192 dimensions, and trains the 11-class head with cross-entropy. The 5-shot stage copies the source model and fine-tunes it on the 55 target Adapt labels.

Let $s$ and $t$ be the source-only and 5-shot predictions, with class 1 meaning healthy. The final prediction is $\hat y=1$ if $s=1$; $\hat y=s$ if $s\ne1,t=1$; and $\hat y=t$ otherwise. Thus $\hat y=1$ exactly when $s=1$.

## Data and results

The [PHM Society 2022 Data Challenge](https://data.phmsociety.org/2022-phm-conference-data-challenge/) provides pressure measurements and healthy references. This study uses leave-one-machine-out experiments on the five labeled machines. It does **not** report an official blind leaderboard or final-validation score.

| Method | Target fine-tuning labels | Accuracy | Macro F1 | Healthy recall | Binary fault recall | False alarms / 1,000 healthy cycles |
|---|---:|---:|---:|---:|---:|---:|
| Waveform + feature fusion | 0 | **95.9%** | 95.8% | **99.6%** | 99.4% | **3.9** |
| Fusion, 5-shot fine-tuning | 55 | **98.3%** | **98.3%** | 99.0% | 99.96% | 10.1 |
| Two-stage alarm, 5-shot | 55 | 97.8% | 97.8% | **99.6%** | 99.4% | **3.9** |

These rows average five held-out machines × three seeds. [Fusion run scores](results/fusion/scores.csv), [two-stage scores](results/two_stage/scores.csv), and per-cycle predictions are included. False alarms are counted per healthy cycle, not per hour.

Zero in the table means no target fine-tuning labels; every setting still uses 20 known healthy target reference cycles.

## What unlabeled target adaptation did—and where it failed

An earlier **feature-only** study compared MMD and DANN with the same MLP baseline; CORAL used a Random Forest and is not an architecture-matched comparison. All methods center features using 20 known-healthy references. The target Adapt pool is class-balanced across 11 classes, so about 91% of its cycles are faults. Adapt labels are not read by the algorithms, but this pool composition is optimistic for routine operation.

| Feature-only method, balanced target Adapt pool | Mean accuracy | Mean healthy recall |
|---|---:|---:|
| MLP, no adaptation | 89.5% | 93.7% |
| MLP + MMD | **96.5%** | 90.2% |
| MLP + DANN | 93.2% | 89.1% |
| Random Forest + CORAL | 87.9% | 69.3% |

When the unlabeled pool contains fewer faults, MMD does not retain its gain. The **target Test split stays fixed**; only the target Adapt pool changes. Fault labels are used to construct these diagnostic pools, not to train the unsupervised methods.

| Fault share in unlabeled target Adapt pool | Feature MLP, no adaptation | Feature MLP + MMD | MMD healthy recall |
|---|---:|---:|---:|
| 0% | 89.5% | 80.6% | 29.3% |
| 1% | 89.5% | 80.8% | 28.6% |
| 5% | 89.5% | 81.6% | 29.2% |
| 20% | 89.5% | 83.6% | 31.6% |
| Class-balanced, about 91% faults | 89.5% | **96.5%** | 90.2% |

The [balanced UDA scores](results/transfer_study/step20_uda.csv), [fault-share sensitivity scores](results/transfer_study/step22_realistic_uda.csv), [UDA implementation](scripts/domain_adaptation.py), and [sensitivity implementation](scripts/run_realistic_uda.py) provide the detailed evidence. The 95.9% fusion result uses different inputs and no target Adapt pool; its 99.6% healthy recall should not be described as a controlled win over MMD's 90.2%.

![Accuracy by held-out machine](docs/img/phm_per_machine_accuracy.png)

Machine 6 remains the hardest target: 94.6% source-only, 96.6% 5-shot, and 96.0% two-stage accuracy. The 5-shot gain raises false alarms from 3.9 to 10.1 per 1,000 normal cycles.

![Accuracy and alarm tradeoff](docs/img/phm_alarm_tradeoff.png)

## Reproduce

Run from this repository root. Obtain the CSV files from the dataset provider and place them under `data/raw/PHM2022/`. The preparation script searches for `data_` and `ref_` CSV files and writes `data/processed/phm2022_features.csv` and `phm2022_cycles.npz`. Dataset copies and caches are excluded from this repository.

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

To recompute the two-stage table from published predictions, skip preparation and training and point `--predictions` to `results/fusion/predictions.csv`. The main `run_waveform_fusion.py` script imports the included `domain_adaptation.py` and `fewshot_adaptation.py`. `replay_predictions.py` replays saved weights, which are excluded; retrain with `--save-models` first. Preserved local environment metadata records Python 3.12.9, PyTorch 2.11.0+cu128, NumPy 2.5.5, pandas 3.1.1, and scikit-learn 1.9.1. `requirements.txt` specifies installable ranges, not a complete lockfile.

The early scripts regenerate separate CSVs in the results root; the preserved evidence is in [transfer study results](results/transfer_study/). The early neural adaptation runs are substantially slower than the published-prediction test.

## Limits

Five machines × three seeds are not 15 independent machines. The target Test splits contain a roughly class-balanced mix, unlike typical fault prevalence in a factory. The public data was inspected throughout development, so this is not a fresh external blind test. Collecting 55 labeled target cycles across 11 classes may be costly. False alarms per 1,000 healthy cycles are a conditional rate, not a measured alarm frequency per hour. Projected precision at a low fault prevalence is not a measured production precision. No production deployment was performed.

## Related projects and license

[Cross-Bearing](https://github.com/Jerry-ws/Cross-Bearing) studies held-out physical bearings; [Cross-Lighting](https://github.com/Jerry-ws/Cross-Lighting) studies lighting changes. Original code is released under the [MIT License](LICENSE). PHM Society dataset rights remain with the provider; this license does not cover its data.
