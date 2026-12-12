# Lightweight ECG Arrhythmia Classifier for Embedded Devices

A small 1D convolutional neural network that classifies heartbeats from a single ECG lead, built to fit on low-cost microcontrollers. It follows the AAMI EC57 standard, is tested only on patients it never saw during training, and is compressed to 8-bit integers for deployment.

The accompanying paper has been submitted to IEEE CONECCT 2027. Its LaTeX source is in `report/`.

Authors: Nabarun Dey, Jerome Varghese, S. Durgaprasad (Manipal Institute of Technology)

## Why this project

Many ECG classifiers report accuracies above 95%, but most of them mix beats from the same patient in training and testing, and few check whether the model fits on real hardware. This project does both properly:

- **Standard classes and metrics:** beats are grouped into the five AAMI classes (N, SVEB, VEB, F, Q), and results are reported as per-class sensitivity (Se) and positive predictivity (+P), not just accuracy.
- **Inter-patient evaluation:** the model is trained on the DS1 records of the MIT-BIH Arrhythmia Database and tested on the separate DS2 records, so test patients are never seen in training.
- **Embedded budget:** model size, operations per beat and memory are measured against an ESP32-WROOM-32E (520 KB SRAM).

## Results

The final model is an ensemble of three 1D-CNNs (4,974 parameters each), each quantized to INT8. Results on DS2, the inter-patient test set:

| Metric | Value |
| --- | --- |
| Accuracy | 87.30% |
| VEB sensitivity / positive predictivity | 92.89% / 92.71% |
| SVEB sensitivity / positive predictivity | 74.46% / 33.43% |
| F (fusion beat) sensitivity | 0% |

| Embedded cost (whole ensemble) | Value |
| --- | --- |
| INT8 weights | 15.1 KB |
| Model files | 55.9 KB |
| Multiply-accumulates per beat | 0.76 million |
| Estimated peak activation memory | 3.9 KB |
| Accuracy cost of INT8 vs float | 0.1 percentage points |

### Limitations

- The model recognizes no fusion (F) beats, and two in three of its SVEB detections are false alarms. Most of those false alarms come from five test patients with atrial fibrillation or 2:1 AV block.
- Runtime memory is estimated, not yet measured on an ESP32.
- The frozen model was evaluated once on DS2, but DS2 had been used six times during development, so the results are not a strictly untouched test estimate.
- Preprocessing uses a zero-phase filter, which needs future samples; a device would need a causal filter.

## How it works

1. **Preprocessing:** the MLII lead is band-pass filtered (0.5–40 Hz). A 250-sample window is cut around each annotated R-peak and normalized per beat.
2. **Features:** each beat's waveform plus eight RR-interval features (time to the previous and next beat, local and long-term averages, and their ratios), expressed relative to the patient's own rhythm.
3. **Model:** a compact 1D-CNN trained with class weights and data augmentation (amplitude scaling, noise, baseline drift, time shift, heart-rate rescaling). The best epoch is chosen on a five-record patient-wise hold-out from DS1.
4. **Compression:** post-training INT8 quantization calibrated on training data, compared against quantization-aware training.
5. **Ensemble:** three seeds averaged, which removes the large seed-to-seed variation in minority-class results. On a microcontroller the members run one after another in the same memory, so peak RAM stays that of one member.
6. **Freezing:** the chosen ensemble is frozen with a SHA-256 manifest, and the final evaluation script refuses to run twice on the test set.

## Repository layout

```
ecg/        data loading, features, model, augmentation, metrics, TFLite helpers
scripts/    one script per pipeline step (see below)
report/     paper source and figure-generation script
```

## Reproducing the results

Requires Python 3 and the packages in `requirements.txt`.

```bash
pip install -r requirements.txt

# 1. Download MIT-BIH and build the train / validation / test splits
bash scripts/download_mitdb.sh
python scripts/build_dataset.py

# 2. Train (three seeds) and compare runs on validation only
python scripts/train.py --tag w1.0_aug_clip --weight-power 1.0 --augment
python scripts/compare_runs.py

# 3. Build the INT8 ensemble and freeze it
python scripts/ensemble.py --tag w1.0_aug_clip --val-only
python scripts/freeze.py --candidates w1.0_aug_clip

# 4. Final one-time evaluation on DS2
python scripts/final_eval.py
```

Other steps: `evaluate.py` (one run on validation and DS2), `quantize.py` and `qat.py` (post-training and quantization-aware INT8 conversion), `compare_quant.py` (size, operations and memory against the ESP32 budget), and `tune_threshold.py` (SVEB decision threshold on validation).

## Data

[MIT-BIH Arrhythmia Database](https://physionet.org/content/mitdb/1.0.0/) from PhysioNet. Paced records (102, 104, 107, 217) are excluded, as AAMI EC57 recommends. The data is downloaded by the script above and is not stored in this repository.
