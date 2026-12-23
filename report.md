# Sign Language Recognition - Member 2 Model Report

**Report date:** 22 December 2026 (data as of this date; 11 HELLO, 3 each for THANKS, YES, HELP)

## 1. Dataset
- Signs: HELLO, THANKS, YES, HELP
- Samples: HELLO 11, THANKS 3, YES 3, HELP 3 (pipeline check only)
- Recorded by: Member 1 and Member 2 (more people to be added)
- Target: 40 to 60 samples per sign from at least 3 people

## 2. Method
- Input: (30, 258) landmark sequences from MediaPipe Holistic
- Split: 80% train / 20% test, done before augmentation
- Augmentation (training only): mirroring, jitter, scaling, time-warp
- Training: up to 150 epochs with early stopping

## 3. Model comparison (pipeline check)

| Model | Test accuracy | Macro F1 | Latency (ms per window) | Test samples |
|---|---|---|---|---|
| GRU | 0.25 | 0.167 | 67.32 | 4 |
| LSTM | 0.25 | 0.167 | 82.37 | 4 |
| 1D-CNN | 0.50 | 0.167 | 88.79 | 4 |
| Transformer | 0.50 | 0.167 | 97.64 | 4 |

**Interpretation:** This is a pipeline check, not a result. All four models scored a macro F1 of 0.167, and test accuracy ranged from 0.25 to 0.50. Identical macro F1 values indicate the models did not separate the signs at this data size. Latency ranged from 67 to 98 ms per window on CPU, above the real-time budget for 15 to 25 FPS. These numbers validate the pipeline only and are not a basis for choosing a model.

## 4. Limitations
- Only 3 to 11 samples per sign (HELLO 11, others 3); 4 test samples in total.
- The Transformer has no positional encoding.
- Latency measured on a laptop with other programs running.

## 5. Next steps
- Collect 40 to 60 samples per sign from at least 3 people.
- Re-run all four models into new folders and update this table.

## 6. Reproduction commands

Run from the project root (`member1_submission`), with `(.venv)` active.

Set the Python path once per terminal:
```
$env:PYTHONPATH = "src"
```

Check the dataset:
```
python check_data.py
```

Train each model (use `--min-samples 1` only while data is small):
```
python -m sign_language.train_sequence_model --data-dir data/dataset --out-dir models/smoke_test --min-samples 1
python -m sign_language.train_lstm --data-dir data/dataset --out-dir models/lstm --min-samples 1
python -m sign_language.train_cnn1d --data-dir data/dataset --out-dir models/cnn1d --min-samples 1
python -m sign_language.train_transformer --data-dir data/dataset --out-dir models/transformer --min-samples 1
```

Print the accuracy and latency from each model's results:
```
python -c "import json; [print(m, json.load(open(f'models/{m}/metrics.json'))['test_accuracy'], json.load(open(f'models/{m}/metrics.json'))['latency_ms_per_window_cpu']) for m in ['smoke_test','lstm','cnn1d','transformer']]"
```

Print macro F1 and test sample count:
```
python -c "import json; [print(m, round(json.load(open(f'models/{m}/metrics.json'))['macro_f1'],3), json.load(open(f'models/{m}/metrics.json'))['test_samples']) for m in ['smoke_test','lstm','cnn1d','transformer']]"
```

