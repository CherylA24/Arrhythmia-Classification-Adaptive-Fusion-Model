# PulseWear AI: Arrhythmia Classification from PPG and ECG

Four-class cardiac rhythm classification from 30-second PPG and ECG segments (MIMIC-III-Ext-PPG). This repository contains the **AI classification** part of *PulseWear AI*, a Frontiers of AIoT 2026 final project (Group 2).

| Class | Rhythms included |
|---|---|
| 0 Sinus-Origin | SR, STACH, SBRAD, SARRH |
| 1 AF | atrial fibrillation |
| 2 AFLT | atrial flutter |
| 3 SVTACH | supraventricular tachycardia |

## System context

```
Finger PPG wearable (ESP32-S3)          Phone (Flutter + TensorFlow Lite, all on-device)
MAX30102 → 1-s windows → INT8 encoder → BLE → decoder → PPG-to-ECG generator → classifier → 4 classes
            (52-byte packet per second)                                           (this repo)
```

The edge device, BLE link, PPG autoencoder, ECG generator and Flutter app were built by Istiqomah. The classification models in this repository were built by Cheryl Angelica. They are exported to TensorFlow Lite and run inside the app.

## What is in the notebook

`arrhythmia-classification.ipynb` runs the whole classification pipeline, in order:

1. **Data preparation**: select the four classes from the metadata, make a patient-wise split, download from PhysioNet S3 and check the headers
2. **Dataset building**: build NumPy arrays, apply quality filtering (NaN ≤ 10%, no flat run > 1 s) and check the power spectrum
3. **Experiment setup**: dataset class, 1D-CNN backbone (~921k parameters), metrics, training and evaluation functions
4. **Dataset v1** (no filter): ECG teacher, PPG-only, PPG student with knowledge distillation (KD), 3 seeds, label smoothing
5. **Dataset v2** (band-pass): filter comparison (raw, 0.1–8 Hz, 0.5–8 Hz), augmentation
6. **First TFLite export** (PPG + KD, v0)
7. **Reconstructed ECG**: run the PPG-to-ECG generator offline exactly as the phone does, and test the quality of its output
8. **Fusion**: fixed, feature-gated, SQI-gated and late fusion with real or generated ECG; robustness tests
9. **Final test evaluation**: held-out fold, run once and locked
10. **Deployment model**: export and verify `arrhythmia_late2_fusion.tflite`
11. **Summary**

## Method in brief

- **Split**: patient-wise, using the dataset's `strat_fold` column. Train = folds 0–6 and 8, validation = fold 7, test = fold 9. No patient appears in more than one split.
- **Data**: 92,123 segments from 5,723 patients after quality filtering.
- **Preprocessing**: band-pass PPG 0.5–8 Hz and ECG 0.5–40 Hz (Butterworth order 3, zero-phase); 2,048-sample windows (random crop in training, average of 3 windows at evaluation); z-score per window.
- **Knowledge distillation**: an ECG teacher trains a PPG student with `(1 − α)·CE + α·T²·KL`, where α = 0.5 and T = 3.
- **Late fusion**: `logits = (1 − g)·PPG + g·ECG`, with `g = sigmoid(MLP(SQI))`. The SQI (skewness and log(1 + kurtosis) of each channel) is computed inside the model. During training the inputs are randomly corrupted, so the gate learns to down-weight a bad ECG.
- **Evaluation**: one-vs-rest AUROC; 95% CIs from a patient-level bootstrap; 3 seeds; all choices made on validation; test fold evaluated once.

## Main results (held-out test fold)

| Model | Sinus | AF | AFLT | SVTACH | Mean AUROC | 95% CI |
|---|---|---|---|---|---|---|
| Real ECG (teacher) | 0.935 | 0.823 | 0.833 | 0.547 | 0.784 | [0.738, 0.840] |
| PPG-only | 0.869 | 0.803 | 0.640 | 0.629 | 0.735 | [0.695, 0.781] |
| PPG + KD | 0.871 | 0.802 | 0.628 | 0.636 | 0.734 | [0.694, 0.778] |
| Generated ECG only | 0.861 | 0.804 | 0.620 | 0.594 | 0.720 | [0.673, 0.757] |
| **Late2 fusion (real ECG)** | 0.935 | 0.838 | 0.818 | 0.598 | **0.797** | [0.754, 0.847] |
| Late2 fusion (generated ECG) | 0.869 | 0.807 | 0.632 | 0.609 | 0.729 | [0.686, 0.774] |

Paired differences against PPG + KD (3 seeds):

| Model | Δ AUROC | 95% CI |
|---|---|---|
| Late2 fusion (real ECG) | +0.064 | [+0.032, +0.103] |
| PPG-only | +0.000 | [−0.018, +0.020] |
| Late2 fusion (generated ECG) | −0.005 | [−0.018, +0.006] |
| Generated ECG only | −0.016 | [−0.048, +0.011] |

**Key findings**

- Real ECG adds information, mainly for atrial flutter. PPG-to-ECG generated ECG adds none: the generator follows beat timing but misses beats and does not reproduce flutter waves.
- Knowledge distillation improved PPG on validation in all 3 seeds (+0.01 to +0.03), but the gain did not hold on the test patients.
- With real ECG, the late2 gate lowers the ECG weight from 0.64 to 0.35 when the ECG is noisy, and keeps AUROC at 0.73–0.74 when the ECG is noisy or missing (validation).
- SVTACH is the hardest class for every model.

## Deployed models

| File | Input | Output | Max diff vs PyTorch |
|---|---|---|---|
| `ppg_classifier_v0.tflite` | `[1, 1, 2048]` PPG | 4 class probabilities | 6.3 × 10⁻⁷ |
| `arrhythmia_late2_fusion.tflite` | `[1, 2, 2048]` PPG + generated ECG | 4 class probabilities and g `[1, 1]` | 4.8 × 10⁻⁷ |

Input contract for the fusion model (125 Hz):

- **Channel 0**: PPG, band-pass 0.5–8 Hz, 2,048 samples, z-score per window
- **Channel 1**: generated ECG (generator `21_dual_cross`, window 1,024, hop 125), band-pass 0.5–40 Hz, aligned with channel 0, z-score per window
- **Outputs**: class order is `[Sinus-Origin, AF, AFLT, SVTACH]`. **g** is the weight given to the ECG (0–1); a low g signals an unreliable ECG.

Both models were converted with `litert-torch` (in Google Colab) and checked on real validation segments: 100% identical predictions.

## Setup

Tested on Windows with Python 3.13, Jupyter in Cursor, and an NVIDIA RTX GPU.

```bash
pip install torch numpy pandas scipy matplotlib tqdm wfdb boto3 ai-edge-litert
```

The TFLite conversion cells need `litert-torch-nightly`, which is installed in Google Colab (it does not run on Windows).

## Data access (Data Privacy)

The data come from **MIMIC-III-Ext-PPG** on PhysioNet. This is credentialed data and is **not included** in this repository. 

## Limitations

- Results come from a single test fold; confidence intervals are about ±0.04 wide.
- SVTACH has few patients and is poorly detected by every model.
- The PPG-to-ECG generator was trained with a record-wise split, so it may have seen some of our validation or test patients.
- This is an experimental proof of concept, not a clinical diagnostic device.