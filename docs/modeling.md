# Modeling Guide (MLflow)

Baseline modeling, hyperparameter tuning, and MLflow tracking. See the [README](../README.md) for the project overview.

## Struktur repository tujuan

```text
telecom-customer-churn/
├── .env
├── requirements.txt
├── raw_dataset/
├── preprocessing/
│   └── processed/
│       ├── train_processed.csv
│       ├── test_processed.csv
│       └── preprocessing_metadata.json
└── modelling/
    ├── common.py
    ├── modelling.py
    ├── modelling_tuning.py
    ├── artifacts/
    └── reports/
```

## 1. Install

Dari root repository:

```bash
pip install -r requirements.txt
```

## 2. Validasi dataset

```bash
python -c "from modelling.common import load_processed_data; load_processed_data()"
```

Harus lolos validasi target `Churn` 0/1, fitur numerik, kolom train/test identik, tanpa missing values dan tanpa inf/-inf.

## 3. Baseline MLflow

```bash
python modelling/modelling.py
```

Melatih Logistic Regression, Random Forest, dan Gradient Boosting. Sebelum model final di-fit, script menghitung prediksi out-of-fold dengan StratifiedKFold 5-fold pada data training, lalu memilih decision threshold yang memaksimalkan F1. Model yang dicatat MLflow adalah `FixedThresholdClassifier`, sehingga threshold tersebut ikut diterapkan saat serving. MLflow mencatat `decision_threshold`, `cv_f1_score`, metrik holdout (`test_accuracy`, `test_precision`, `test_recall`, `test_f1_score`, `test_roc_auc`), serta model dan artifacts. Pemilihan model otomatis memakai `cv_f1_score`; test set hanya untuk evaluasi akhir.

## 4. Hyperparameter tuning

```bash
python modelling/modelling_tuning.py
```

RandomizedSearchCV memakai Random Forest, StratifiedKFold 5 folds, 15 iterasi, dan scoring F1. Parameter dipilih hanya dari training data. Test set hanya untuk evaluasi akhir. Seluruh pencatatan dilakukan manual (tanpa autolog): parameter terbaik, CV F1, metrik training dan holdout, model beserta signature dan input example (`model/`), `estimator.html`, `metric_info.json`, dan confusion matrix training.

Artifacts tambahan: confusion matrix PNG, classification report JSON, test metrics JSON, CV results CSV, tuning summary JSON, dan feature importance CSV jika model mendukungnya.

## 5. Tracking

Secara default MLflow memakai SQLite lokal pada `./mlflow.db`. Untuk memakai tracking server sendiri, salin `.env.example` menjadi `.env` lalu isi `MLFLOW_TRACKING_URI`. Jangan commit `.env`.

## 6. Jalankan dan verifikasi

```bash
python modelling/modelling.py
python modelling/modelling_tuning.py
```

Jalankan `mlflow ui --backend-store-uri sqlite:///mlflow.db`, lalu buka Experiments. Verifikasi experiment `Telco Customer Churn`, baseline runs, tuning run, parameters, metrics, model, dan artifacts.

## Catatan penting

- `Churn=1` adalah kelas pelanggan churn. Perhatikan recall dan F1, jangan hanya accuracy.
- Jangan memilih model atau threshold berdasarkan test set. Baseline memakai OOF F1 dari training untuk memilih kandidat dan threshold; test set hanya digunakan untuk evaluasi akhir.
- Threshold OOF pada script MLflow dikalibrasi dari fitur processed yang preprocessing-nya telah di-fit pada seluruh training split. Untuk evaluasi cross-validation yang sepenuhnya bebas preprocessing leakage, gunakan Pipeline preprocessing + estimator seperti pada notebook eksperimen manual.
- Dataset processed berisi fitur yang sudah di-encode dan di-scale. Untuk tahap deployment, simpan fitted preprocessing transformer dan gunakan transformer yang sama untuk data mentah baru; jangan fit ulang scaler/encoder saat inference.
