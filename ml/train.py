"""
Skrip Pelatihan & Evaluasi Model Deteksi Lowongan Kerja Palsu (EMSCAD)
======================================================================
Modul ini dijalankan secara mandiri (`python ml/train.py`) untuk:
1. Memuat dan memvalidasi dataset asli `data/fake_job_postings.csv` (EMSCAD).
2. Menangani missing values pada kolom teks (`""`) dan kategorikal (`"Unknown"`),
   menghapus kolom identifier `job_id`, serta menyusun fitur gabungan `combined_text`.
3. Membagi data secara stratified 80:20 (`stratify=y`, `random_state=42`) sebelum
   proses fitting TF-IDF dan OneHotEncoder agar bebas data leakage.
4. Melatih 2 model klasifikasi imbalanced:
   - Model 1 (Utama): LogisticRegression (`class_weight='balanced'`, `C=2.0`)
   - Model 2 (Pembanding): ComplementNB (`alpha=0.5`, varian MultinomialNB untuk teks)
5. Mengevaluasi kedua model pada test set, memilih model dengan F1-Score (Palsu)
   terbaik, menyimpan metrik aktual ke `artifacts/metrics.json`, menyimpan 2 grafik
   resolusi tajam ke `detector/static/detector/`, dan menyimpan bundle model ke
   `artifacts/fake_job_model.pkl`.
"""

from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import matplotlib

# Gunakan backend non-interaktif agar aman dijalankan di terminal/server tanpa GUI.
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import ComplementNB
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

# ==============================================================================
# KONFIGURASI PATH & SKEMA FITUR DATASET EMSCAD
# ==============================================================================
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "data" / "fake_job_postings.csv"
ARTIFACTS_DIR = BASE_DIR / "artifacts"
MODEL_PATH = ARTIFACTS_DIR / "fake_job_model.pkl"
METRICS_PATH = ARTIFACTS_DIR / "metrics.json"
STATIC_DIR = BASE_DIR / "detector" / "static" / "detector"
CONFUSION_MATRIX_PATH = STATIC_DIR / "confusion_matrix.png"
FEATURE_IMPORTANCE_PATH = STATIC_DIR / "feature_importance.png"

# Kolom identifier tidak boleh masuk ke pemodelan agar tidak terjadi overfitting ID.
ID_COLUMN = "job_id"

# Lima kolom teks yang digabung menjadi satu representasi teks lowongan (`combined_text`).
TEXT_SOURCE_COLUMNS = [
    "title",
    "company_profile",
    "description",
    "requirements",
    "benefits",
]

# Lima fitur metadata terstruktur yang ringkas dan praktis diisi di formulir web.
CATEGORICAL_FEATURES = ["employment_type", "required_experience"]
BINARY_FEATURES = ["telecommuting", "has_company_logo", "has_questions"]
METADATA_COLUMNS = CATEGORICAL_FEATURES + BINARY_FEATURES

# Urutan kolom fitur persis yang masuk ke ColumnTransformer dan dipakai ulang saat inferensi.
MODEL_FEATURE_COLUMNS = ["combined_text"] + CATEGORICAL_FEATURES + BINARY_FEATURES
TARGET_COLUMN = "fraudulent"

REQUIRED_RAW_COLUMNS = (
    [ID_COLUMN] + TEXT_SOURCE_COLUMNS + METADATA_COLUMNS + [TARGET_COLUMN]
)

BINARY_LABELS_ID = {
    "telecommuting": "Metadata: Kerja Remote (Telecommuting = 1)",
    "has_company_logo": "Metadata: Memiliki Logo Perusahaan",
    "has_questions": "Metadata: Memiliki Pertanyaan Screening",
}

RANDOM_STATE = 42
TEST_SIZE = 0.20


def format_id_int(value: int) -> str:
    """Memformat bilangan bulat dengan pemisah ribuan titik ala Bahasa Indonesia."""
    return f"{int(value):,}".replace(",", ".")


def normalize_text(raw_text: str) -> str:
    """Mengubah teks menjadi huruf kecil dan merapikan spasi berlebih."""
    cleaned = re.sub(r"\s+", " ", str(raw_text)).strip()
    return cleaned.lower()


def build_combined_text_series(df: pd.DataFrame) -> pd.Series:
    """
    Menggabungkan 5 kolom teks lowongan (`title`, `company_profile`, `description`,
    `requirements`, `benefits`) menjadi satu kolom `combined_text` yang bersih.
    """
    filled_parts = [df[col].fillna("").astype(str) for col in TEXT_SOURCE_COLUMNS]
    joined = filled_parts[0]
    for series_part in filled_parts[1:]:
        joined = joined + " " + series_part
    return joined.map(normalize_text)


def load_and_validate_data(csv_path: Path) -> tuple[pd.DataFrame, dict[str, Any]]:
    """
    Membaca dataset CSV EMSCAD, memvalidasi kolom wajib, mencatat jumlah missing
    values sebelum imputasi, serta menghitung distribusi kelas target.
    """
    if not csv_path.exists():
        raise FileNotFoundError(
            f"Dataset tidak ditemukan di {csv_path}. Pastikan file data/fake_job_postings.csv tersedia."
        )

    # Gunakan encoding utf-8-sig agar BOM (\ufeff) bila ada pada header CSV ikut bersih.
    df = pd.read_csv(csv_path, encoding="utf-8-sig")

    missing_columns = sorted(set(REQUIRED_RAW_COLUMNS) - set(df.columns))
    if missing_columns:
        raise ValueError(
            f"Kolom wajib tidak lengkap pada dataset EMSCAD: {missing_columns}"
        )

    # Catat statistik missing values sebelum pembersihan agar tercatat objektif di laporan.
    missing_selected = {
        col: int(df[col].isna().sum())
        for col in TEXT_SOURCE_COLUMNS + METADATA_COLUMNS + [TARGET_COLUMN]
    }
    total_missing_selected = int(sum(missing_selected.values()))
    total_missing_all_columns = int(df.isna().sum().sum())

    # Pastikan tidak ada baris tanpa nilai target `fraudulent`.
    df = df.dropna(subset=[TARGET_COLUMN]).reset_index(drop=True)

    target_counts = df[TARGET_COLUMN].astype(int).value_counts().to_dict()
    total_rows = int(len(df))
    legit_count = int(target_counts.get(0, 0))
    fraud_count = int(target_counts.get(1, 0))
    fraud_rate_pct = round((fraud_count / total_rows) * 100.0, 2) if total_rows else 0.0

    dataset_summary = {
        "source_name": "Employment Scam Aegean Dataset (EMSCAD)",
        "license": "CC0: Public Domain",
        "total_rows": total_rows,
        "total_rows_fmt": format_id_int(total_rows),
        "total_columns_raw": int(df.shape[1]),
        "legit_count": legit_count,
        "legit_count_fmt": format_id_int(legit_count),
        "fraud_count": fraud_count,
        "fraud_count_fmt": format_id_int(fraud_count),
        "fraud_rate_pct": fraud_rate_pct,
        "missing_values_selected_total": total_missing_selected,
        "missing_values_all_columns_total": total_missing_all_columns,
        "missing_values_by_column": missing_selected,
    }
    return df, dataset_summary


def prepare_features_and_target(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """
    Menghapus `job_id`, menangani missing values teks (`""`) dan kategorikal
    (`"Unknown"`), lalu menyusun matriks fitur X dan target biner y.
    """
    df_work = df.drop(columns=[ID_COLUMN]).copy()

    # Susun teks gabungan bersih dan isi nilai kosong teks dengan "".
    features = pd.DataFrame(index=df_work.index)
    features["combined_text"] = build_combined_text_series(df_work)

    # Tangani nilai kosong / whitespace pada fitur kategorikal menjadi "Unknown".
    for col in CATEGORICAL_FEATURES:
        cleaned_cat = (
            df_work[col]
            .fillna("Unknown")
            .astype(str)
            .str.strip()
            .replace({"": "Unknown", "nan": "Unknown", "None": "Unknown"})
        )
        features[col] = cleaned_cat

    # Pastikan ke-3 fitur biner bernilai integer 0 atau 1.
    for col in BINARY_FEATURES:
        features[col] = (
            pd.to_numeric(df_work[col], errors="coerce").fillna(0).astype(int)
        )

    X = features[MODEL_FEATURE_COLUMNS].copy()
    y = pd.to_numeric(df_work[TARGET_COLUMN], errors="raise").astype(int).copy()
    return X, y


def build_preprocessor() -> ColumnTransformer:
    """
    Membangun instance ColumnTransformer baru untuk menggabungkan fitur NLP TF-IDF
    dari `combined_text`, OneHotEncoder untuk metadata kategorikal, dan passthrough biner.
    """
    tfidf_vectorizer = TfidfVectorizer(
        max_features=5000,
        ngram_range=(1, 2),
        stop_words="english",
        sublinear_tf=True,
    )
    categorical_encoder = OneHotEncoder(handle_unknown="ignore")

    return ColumnTransformer(
        transformers=[
            ("tfidf", tfidf_vectorizer, "combined_text"),
            ("cat", categorical_encoder, CATEGORICAL_FEATURES),
            ("bin", "passthrough", BINARY_FEATURES),
        ],
        remainder="drop",
    )


def train_models(X_train: pd.DataFrame, y_train: pd.Series) -> dict[str, Pipeline]:
    """
    Melatih dua model klasifikasi secara terpisah pada data latih:
    1. LogisticRegression (`class_weight='balanced'`, `C=2.0`, `max_iter=1000`).
    2. ComplementNB (`alpha=0.5`) — varian Naive Bayes multinomial yang dirancang
       khusus untuk klasifikasi teks dengan ketimpangan kelas tinggi.
    """
    lr_pipeline = Pipeline(
        steps=[
            ("preprocessor", build_preprocessor()),
            (
                "classifier",
                LogisticRegression(
                    class_weight="balanced",
                    max_iter=1000,
                    C=2.0,
                    random_state=RANDOM_STATE,
                ),
            ),
        ]
    )
    lr_pipeline.fit(X_train, y_train)

    nb_pipeline = Pipeline(
        steps=[
            ("preprocessor", build_preprocessor()),
            ("classifier", ComplementNB(alpha=0.5)),
        ]
    )
    nb_pipeline.fit(X_train, y_train)

    return {
        "logistic_regression": lr_pipeline,
        "complement_nb": nb_pipeline,
    }


def evaluate_model(
    pipeline: Pipeline,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    model_key: str,
    display_name: str,
) -> dict[str, Any]:
    """Menghitung metrik evaluasi lengkap dan Confusion Matrix pada test set."""
    y_pred = pipeline.predict(X_test)
    y_prob = pipeline.predict_proba(X_test)[:, 1]

    cm = confusion_matrix(y_test, y_pred, labels=[0, 1])
    tn, fp, fn, tp = (int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1]))

    acc = float(accuracy_score(y_test, y_pred))
    prec = float(precision_score(y_test, y_pred, pos_label=1, zero_division=0))
    rec = float(recall_score(y_test, y_pred, pos_label=1, zero_division=0))
    f1 = float(f1_score(y_test, y_pred, pos_label=1, zero_division=0))
    auc = float(roc_auc_score(y_test, y_prob))

    return {
        "model_key": model_key,
        "model_name": display_name,
        "accuracy": round(acc, 4),
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1_score": round(f1, 4),
        "roc_auc": round(auc, 4),
        "accuracy_pct": round(acc * 100.0, 2),
        "precision_pct": round(prec * 100.0, 2),
        "recall_pct": round(rec * 100.0, 2),
        "f1_score_pct": round(f1 * 100.0, 2),
        "roc_auc_pct": round(auc * 100.0, 2),
        "confusion_matrix": {
            "matrix": [[tn, fp], [fn, tp]],
            "tn": tn,
            "fp": fp,
            "fn": fn,
            "tp": tp,
        },
    }


def _format_feature_label(raw_feature_name: str) -> tuple[str, str]:
    """Mengubah nama fitur internal ColumnTransformer menjadi label yang mudah dibaca."""
    if raw_feature_name.startswith("tfidf__"):
        token = raw_feature_name.replace("tfidf__", "", 1)
        return "Teks (TF-IDF)", f'"{token}"'
    if raw_feature_name.startswith("cat__employment_type_"):
        val = raw_feature_name.replace("cat__employment_type_", "", 1)
        return "Tipe Kerja", f"Tipe: {val}"
    if raw_feature_name.startswith("cat__required_experience_"):
        val = raw_feature_name.replace("cat__required_experience_", "", 1)
        return "Pengalaman", f"Pengalaman: {val}"
    if raw_feature_name.startswith("bin__"):
        col = raw_feature_name.replace("bin__", "", 1)
        return "Metadata", BINARY_LABELS_ID.get(col, col)
    return "Fitur", raw_feature_name


def extract_top_fraud_features(
    pipeline: Pipeline,
    top_n: int = 15,
) -> list[dict[str, Any]]:
    """
    Mengekstrak 15 kata atau fitur metadata dengan bobot positif terbesar
    yang mendorong prediksi kelas Palsu (`fraudulent = 1`).
    """
    preprocessor: ColumnTransformer = pipeline.named_steps["preprocessor"]
    classifier = pipeline.named_steps["classifier"]
    feature_names = preprocessor.get_feature_names_out()

    if hasattr(classifier, "coef_"):
        scores = np.asarray(classifier.coef_[0], dtype=float)
    elif hasattr(classifier, "feature_log_prob_"):
        scores = np.asarray(
            classifier.feature_log_prob_[1] - classifier.feature_log_prob_[0],
            dtype=float,
        )
    else:
        raise TypeError("Classifier tidak mendukung ekstraksi bobot fitur.")

    # Urutkan dari skor positif tertinggi menuju indikasi lowongan palsu.
    top_indices = np.argsort(scores)[::-1][:top_n]
    results: list[dict[str, Any]] = []
    for rank, idx in enumerate(top_indices, start=1):
        raw_name = str(feature_names[idx])
        category, label_id = _format_feature_label(raw_name)
        weight_val = float(scores[idx])
        results.append(
            {
                "rank": rank,
                "raw_feature": raw_name,
                "category": category,
                "label_id": label_id,
                "weight": round(weight_val, 4),
            }
        )
    return results


def save_confusion_matrix_plot(
    cm_matrix: list[list[int]],
    model_name: str,
    output_path: Path,
) -> None:
    """Membuat dan menyimpan visualisasi heatmap Confusion Matrix ke berkas PNG."""
    cm_array = np.array(cm_matrix)
    cell_tags = [["TN", "FP"], ["FN", "TP"]]

    fig, ax = plt.subplots(figsize=(6.4, 5.2))
    im = ax.imshow(cm_array, interpolation="nearest", cmap="Blues")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    classes = ["Lowongan Asli (0)", "Terindikasi Palsu (1)"]
    ax.set(
        xticks=np.arange(len(classes)),
        yticks=np.arange(len(classes)),
        xticklabels=classes,
        yticklabels=classes,
        xlabel="Prediksi Model",
        ylabel="Kondisi Aktual",
        title=f"Confusion Matrix — {model_name}\n(Data Uji 20%, n = {format_id_int(int(cm_array.sum()))})",
    )
    plt.setp(ax.get_xticklabels(), fontsize=10)
    plt.setp(ax.get_yticklabels(), fontsize=10)

    threshold = cm_array.max() / 2.0
    for i in range(cm_array.shape[0]):
        for j in range(cm_array.shape[1]):
            value = int(cm_array[i, j])
            color = "white" if value > threshold else "#0f172a"
            ax.text(
                j,
                i,
                f"{cell_tags[i][j]}\n{format_id_int(value)}",
                ha="center",
                va="center",
                color=color,
                fontsize=12,
                fontweight="bold",
            )

    fig.tight_layout()
    fig.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def save_feature_importance_plot(
    top_features: list[dict[str, Any]],
    model_name: str,
    output_path: Path,
) -> None:
    """Membuat grafik batang horizontal Top 15 fitur indikasi lowongan palsu."""
    ordered = list(reversed(top_features))
    labels = [item["label_id"] for item in ordered]
    weights = [item["weight"] for item in ordered]

    fig, ax = plt.subplots(figsize=(8.2, 5.8))
    # Beri warna lebih pekat untuk 5 fitur paling dominan.
    colors = [
        "#0d9488" if idx < len(ordered) - 5 else "#4f46e5"
        for idx in range(len(ordered))
    ]
    if colors:
        colors[-1] = "#3730a3"

    bars = ax.barh(labels, weights, color=colors, height=0.62)
    ax.set_xlabel("Bobot Koefisien Positif ke Kelas Palsu (Log-Odds)", fontsize=10)
    ax.set_title(
        f"Top 15 Kata & Fitur Indikator Lowongan Palsu — {model_name}",
        fontsize=12,
        fontweight="bold",
        pad=12,
    )
    max_w = max(weights) if weights else 1.0
    ax.set_xlim(0, max_w * 1.2)
    ax.grid(axis="x", linestyle="--", alpha=0.4)
    ax.set_axisbelow(True)

    for bar, val in zip(bars, weights):
        ax.text(
            bar.get_width() + (max_w * 0.018),
            bar.get_y() + bar.get_height() / 2.0,
            f"+{val:.2f}",
            va="center",
            ha="left",
            fontsize=9.5,
            fontweight="bold",
            color="#0f172a",
        )

    fig.tight_layout()
    fig.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    """Alur lengkap pelatihan NLP/ML, evaluasi objektif, visualisasi, dan serialisasi."""
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    STATIC_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 74)
    print("PELATIHAN & EVALUASI MODEL DETEKSI LOWONGAN KERJA PALSU (EMSCAD)")
    print("=" * 74)

    # 1. Muat & validasi dataset asli EMSCAD
    df, dataset_summary = load_and_validate_data(DATA_PATH)
    print(
        f"[1/6] Dataset termuat: {dataset_summary['total_rows_fmt']} baris, "
        f"{dataset_summary['total_columns_raw']} kolom | "
        f"Asli: {dataset_summary['legit_count_fmt']} | "
        f"Palsu: {dataset_summary['fraud_count_fmt']} ({dataset_summary['fraud_rate_pct']}%)"
    )

    # 2. Preprocessing fitur teks & metadata (drop job_id)
    X, y = prepare_features_and_target(df)
    print(f"[2/6] Fitur bersih siap latih: {MODEL_FEATURE_COLUMNS}")

    # 3. Stratified Train/Test Split 80:20 sebelum fitting TF-IDF & OneHotEncoder
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        stratify=y,
        random_state=RANDOM_STATE,
    )
    print(
        f"[3/6] Split 80:20 stratified selesai -> "
        f"Train: {format_id_int(len(X_train))} (palsu={int(y_train.sum())}), "
        f"Test: {format_id_int(len(X_test))} (palsu={int(y_test.sum())})"
    )

    # 4. Latih model utama & model pembanding
    models = train_models(X_train, y_train)
    print("[4/6] Pelatihan LogisticRegression (balanced) & ComplementNB selesai.")

    # 5. Evaluasi objektif pada test set dan pilih model dengan F1-Score (Palsu) terbaik
    lr_metrics = evaluate_model(
        models["logistic_regression"],
        X_test,
        y_test,
        model_key="logistic_regression",
        display_name="Logistic Regression (Balanced)",
    )
    nb_metrics = evaluate_model(
        models["complement_nb"],
        X_test,
        y_test,
        model_key="complement_nb",
        display_name="Complement Naive Bayes",
    )

    best_key = (
        "logistic_regression"
        if lr_metrics["f1_score"] >= nb_metrics["f1_score"]
        else "complement_nb"
    )
    best_pipeline = models[best_key]
    best_metrics = lr_metrics if best_key == "logistic_regression" else nb_metrics

    top_features = extract_top_fraud_features(best_pipeline, top_n=15)

    print(f"[5/6] Hasil Evaluasi Test Set ({format_id_int(len(X_test))} data):")
    for m in (lr_metrics, nb_metrics):
        cm = m["confusion_matrix"]
        print(
            f"  - {m['model_name']}: "
            f"Acc={m['accuracy_pct']}% | Prec={m['precision_pct']}% | "
            f"Rec={m['recall_pct']}% | F1={m['f1_score_pct']}% | "
            f"ROC-AUC={m['roc_auc_pct']}% | "
            f"CM(TN={cm['tn']}, FP={cm['fp']}, FN={cm['fn']}, TP={cm['tp']})"
        )
    print(f"      Model terbaik terpilih (F1-Score tertinggi): {best_metrics['model_name']}")

    # Simpan kedua grafik PNG ke folder static Django
    save_confusion_matrix_plot(
        best_metrics["confusion_matrix"]["matrix"],
        best_metrics["model_name"],
        CONFUSION_MATRIX_PATH,
    )
    save_feature_importance_plot(
        top_features,
        best_metrics["model_name"],
        FEATURE_IMPORTANCE_PATH,
    )

    # 6. Simpan metrik aktual ke JSON dan pipeline model terbaik ke PKL
    metrics_payload = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "dataset": {
            **dataset_summary,
            "train_rows": int(len(X_train)),
            "train_rows_fmt": format_id_int(len(X_train)),
            "test_rows": int(len(X_test)),
            "test_rows_fmt": format_id_int(len(X_test)),
            "train_frauds": int(y_train.sum()),
            "test_frauds": int(y_test.sum()),
            "test_legits": int((y_test == 0).sum()),
            "text_columns_combined": TEXT_SOURCE_COLUMNS,
            "categorical_features": CATEGORICAL_FEATURES,
            "binary_features": BINARY_FEATURES,
            "features_used": MODEL_FEATURE_COLUMNS,
            "dropped_id_columns": [ID_COLUMN],
        },
        "best_model_key": best_key,
        "best_model_name": best_metrics["model_name"],
        "models": {
            "logistic_regression": lr_metrics,
            "complement_nb": nb_metrics,
        },
        "top_features": top_features,
    }
    METRICS_PATH.write_text(
        json.dumps(metrics_payload, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    model_bundle = {
        "pipeline": best_pipeline,
        "model_key": best_key,
        "model_name": best_metrics["model_name"],
        "feature_columns": MODEL_FEATURE_COLUMNS,
        "text_columns": TEXT_SOURCE_COLUMNS,
        "categorical_features": CATEGORICAL_FEATURES,
        "binary_features": BINARY_FEATURES,
        "target_column": TARGET_COLUMN,
        "metrics": best_metrics,
    }
    joblib.dump(model_bundle, MODEL_PATH)

    print(f"[6/6] Artefak tersimpan: {MODEL_PATH}, {METRICS_PATH}")
    print(f"      Grafik tersimpan: {CONFUSION_MATRIX_PATH}, {FEATURE_IMPORTANCE_PATH}")
    print("=" * 74)


if __name__ == "__main__":
    main()
