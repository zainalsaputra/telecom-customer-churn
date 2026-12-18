# Modeling Guide (MLflow)

Baseline modeling, hyperparameter tuning, and MLflow/DagsHub tracking. See the [README](../README.md) for the project overview.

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

RandomizedSearchCV memakai Random Forest, StratifiedKFold 5 folds, 15 iterasi, dan scoring F1. Parameter dipilih hanya dari training data. Test set hanya untuk evaluasi akhir. Autolog merekam estimator/search; script melakukan manual logging parameter terbaik, CV F1, dan holdout metrics.

Artifacts tambahan: confusion matrix PNG, classification report JSON, test metrics JSON, CV results CSV, tuning summary JSON, dan feature importance CSV jika model mendukungnya.

## 5. DagsHub

1. Buat repository di https://dagshub.com/.
2. Buat token di https://dagshub.com/user/settings/tokens.
3. Copy `.env.example` menjadi `.env` di root repository.
4. Isi owner dan nama repository DagsHub yang benar. Jangan mengasumsikan username DagsHub sama dengan GitHub.
5. Isi `DAGSHUB_TOKEN` dengan token akses.
6. Jangan commit `.env`.

Contoh `.env`:

```dotenv
DAGSHUB_REPO_OWNER=username_dagshub
DAGSHUB_REPO_NAME=nama_repo_dagshub
DAGSHUB_TOKEN=token_rahasia
MLFLOW_EXPERIMENT_NAME=Telco Customer Churn
RANDOM_STATE=42
```

Jika owner/repo belum dikonfigurasi, kode memakai tracking MLflow lokal berbasis SQLite pada `./mlflow.db`. Jika konfigurasi DagsHub tersedia, `dagshub.init(..., mlflow=True)` mengatur tracking remote dan autentikasi. `MLFLOW_TRACKING_URI` dapat digunakan untuk menentukan tracking URI kustom.

## 6. Jalankan dan verifikasi

```bash
python modelling/modelling.py
python modelling/modelling_tuning.py
```

Buka DagsHub → repository → Experiments. Verifikasi experiment `Telco Customer Churn`, baseline runs, tuning run, parameters, metrics, model, dan artifacts.

## Catatan penting

- `Churn=1` adalah kelas pelanggan churn. Perhatikan recall dan F1, jangan hanya accuracy.
- Jangan memilih model atau threshold berdasarkan test set. Baseline memakai OOF F1 dari training untuk memilih kandidat dan threshold; test set hanya digunakan untuk evaluasi akhir.
- Threshold OOF pada script MLflow dikalibrasi dari fitur processed yang preprocessing-nya telah di-fit pada seluruh training split. Untuk evaluasi cross-validation yang sepenuhnya bebas preprocessing leakage, gunakan Pipeline preprocessing + estimator seperti pada notebook eksperimen manual.
- Dataset processed berisi fitur yang sudah di-encode dan di-scale. Untuk tahap deployment, simpan fitted preprocessing transformer dan gunakan transformer yang sama untuk data mentah baru; jangan fit ulang scaler/encoder saat inference.
