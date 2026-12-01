# PHM2022 — Cross-Machine Fault Diagnosis with Few-Shot Adaptation

[繁體中文](README.md)

Normal pressure traces differ across rock drills. A random cycle split can reward a model for recognizing a familiar machine rather than a fault that transfers to a new one. This study trains on four machines, holds out the fifth in full, and repeats the test for all five. It classifies healthy operation and ten fault types.

A 1D CNN reads three pressure waveforms; an MLP reads 63 engineered features. Their fused representation reaches 95.9% mean accuracy without target fault labels. Five labeled target cycles per class raise accuracy to 98.3%, but also raise false alarms. A two-stage alarm keeps false alarms at 3.9 per 1,000 normal cycles with 97.8% accuracy.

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

| Method | Target fine-tuning labels | Accuracy | Macro F1 | False alarms per 1,000 normal cycles |
|---|---:|---:|---:|---:|
| Earlier feature-only MLP reference | 0 | 89.5% | — | — |
| Waveform + feature fusion | 0 | **95.9%** | 95.8% | **3.9** |
| Fusion, 5-shot fine-tuning | 55 | **98.3%** | **98.3%** | 10.1 |
| Two-stage alarm, 5-shot | 55 | 97.8% | 97.8% | **3.9** |

The last three rows average five held-out machines × three seeds. [Fusion run scores](results/fusion/scores.csv), [two-stage scores](results/two_stage/scores.csv), and per-cycle predictions are included. The earlier feature-only MLP uses a different input and model, so its gap to fusion is not a clean estimate of one algorithmic change. False alarms are counted per normal cycle, not per hour.

Zero in the table means no target fine-tuning labels; every setting still uses 20 known healthy target reference cycles.

![Accuracy by held-out machine](docs/img/phm_per_machine_accuracy.png)

Machine 6 remains the hardest target: 94.6% source-only, 96.6% 5-shot, and 96.0% two-stage accuracy. The 5-shot gain raises false alarms from 3.9 to 10.1 per 1,000 normal cycles.

![Accuracy and alarm tradeoff](docs/img/phm_alarm_tradeoff.png)

## Reproduce

Run from this repository root. Obtain the CSV files from the dataset provider and place them under `data/raw/PHM2022/`. The preparation script searches for `data_` and `ref_` CSV files and writes `data/processed/phm2022_features.csv` and `phm2022_cycles.npz`. Dataset copies and caches are excluded from this repository.

```bash
python -m pip install -r requirements.txt
python scripts/prepare_phm2022.py
python scripts/run_waveform_fusion.py --out results/fusion_new
python scripts/run_two_stage_alarm.py --predictions results/fusion_new/predictions.csv --out results/two_stage_new
python -m unittest discover -s tests
```

To recompute the two-stage table from published predictions, skip preparation and training and point `--predictions` to `results/fusion/predictions.csv`. The main `run_waveform_fusion.py` script imports the included `domain_adaptation.py` and `fewshot_adaptation.py`. `replay_predictions.py` replays saved weights, which are excluded; retrain with `--save-models` first. Preserved local environment metadata records Python 3.12.9, PyTorch 2.11.0+cu128, NumPy 2.5.5, pandas 3.1.1, and scikit-learn 1.9.1. `requirements.txt` specifies installable ranges, not a complete lockfile.

## Limits

Five machines × three seeds are not 15 independent machines. The public data was inspected throughout development, so this is not a fresh external blind test. Collecting 55 labeled target cycles across fault types may be costly. Projected precision at a low fault prevalence is not a measured production precision. No production deployment was performed.

## Related projects and license

[Cross-Bearing](https://github.com/Jerry-ws/Cross-Bearing) studies held-out physical bearings; [Cross-Lighting](https://github.com/Jerry-ws/Cross-Lighting) studies lighting changes. Original code is released under the [MIT License](LICENSE). PHM Society dataset rights remain with the provider; this license does not cover its data.
