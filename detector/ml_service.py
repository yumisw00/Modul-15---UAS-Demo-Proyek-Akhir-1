"""
Layanan Inferensi & Pembacaan Metrik Deteksi Lowongan Kerja Palsu
=================================================================
Modul ini menghubungkan aplikasi Django (`JobGuard`) dengan artefak model
NLP/ML yang tersimpan di `artifacts/fake_job_model.pkl` dan hasil evaluasi
objektif di `artifacts/metrics.json`.

Fitur utama:
1. Lazy-loading + caching bundle model sekali di memori (`@lru_cache`).
2. Penyusunan `combined_text` (5 kolom teks) + 5 metadata menjadi `DataFrame`
   dengan urutan kolom persis sama seperti saat pelatihan.
3. Penentuan status (`LOWONGAN ASLI` / `TERINDIKASI PALSU`), probabilitas
   penipuan (%), kategori risiko (`Rendah` < 35%, `Sedang` 35%-69%, `Tinggi` >= 70%),
   dan rekomendasi tindakan keamanan praktis bagi pencari kerja.
"""

from __future__ import annotations

import json
import re
from functools import lru_cache
from pathlib import Path
from typing import Any

import joblib
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = BASE_DIR / "artifacts" / "fake_job_model.pkl"
METRICS_PATH = BASE_DIR / "artifacts" / "metrics.json"

TEXT_FIELDS = ("title", "company_profile", "description", "requirements", "benefits")


@lru_cache(maxsize=1)
def get_model_bundle() -> dict[str, Any]:
    """
    Memuat bundle model terbaik dari `artifacts/fake_job_model.pkl` sekali saja.
    Jika berkas belum tersedia, instruksikan pengguna menjalankan `python ml/train.py`.
    """
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Artefak model belum ditemukan di {MODEL_PATH}. "
            "Jalankan `python ml/train.py` terlebih dahulu."
        )
    return joblib.load(MODEL_PATH)


def get_evaluation_metrics() -> dict[str, Any]:
    """Membaca hasil evaluasi aktual kedua model dari `artifacts/metrics.json`."""
    if not METRICS_PATH.exists():
        raise FileNotFoundError(
            f"Berkas metrik belum ditemukan di {METRICS_PATH}. "
            "Jalankan `python ml/train.py` terlebih dahulu."
        )
    return json.loads(METRICS_PATH.read_text(encoding="utf-8"))


def normalize_text(raw_text: str) -> str:
    """Mengubah teks ke huruf kecil dan merapikan spasi berlebih."""
    cleaned = re.sub(r"\s+", " ", str(raw_text or "")).strip()
    return cleaned.lower()


def compose_combined_text(cleaned_data: dict[str, Any]) -> str:
    """
    Menggabungkan `title`, `company_profile`, `description`, `requirements`, dan
    `benefits` dengan alur normalisasi yang identik dengan `ml/train.py`.
    """
    parts = [str(cleaned_data.get(field) or "").strip() for field in TEXT_FIELDS]
    joined = " ".join(part for part in parts if part)
    return normalize_text(joined)


def classify_risk_level(fraud_prob_pct: float) -> str:
    """
    Mengelompokkan probabilitas penipuan ke kategori risiko:
    - Rendah : < 35%
    - Sedang : 35% - 69,99%
    - Tinggi : >= 70%
    """
    if fraud_prob_pct >= 70.0:
        return "Tinggi"
    if fraud_prob_pct >= 35.0:
        return "Sedang"
    return "Rendah"


def _build_security_recommendation(
    prediction: int,
    risk_level: str,
    cleaned_data: dict[str, Any],
) -> str:
    """
    Menyusun rekomendasi langkah verifikasi keamanan bagi pencari kerja
    berdasarkan tingkat risiko prediksi serta sinyal kelengkapan metadata lowongan.
    """
    has_logo = bool(cleaned_data.get("has_company_logo"))
    has_questions = bool(cleaned_data.get("has_questions"))
    telecommuting = bool(cleaned_data.get("telecommuting"))
    company_profile = str(cleaned_data.get("company_profile") or "").strip()

    red_flags: list[str] = []
    if not has_logo:
        red_flags.append("tidak mencantumkan logo resmi perusahaan")
    if not company_profile:
        red_flags.append("profil perusahaan kosong atau tidak dijelaskan")
    if not has_questions:
        red_flags.append("tidak menyertakan pertanyaan screening pelamar")
    if telecommuting:
        red_flags.append("menawarkan kerja jarak jauh (remote) — pastikan proses rekrutmen resmi")

    if risk_level == "Tinggi" or prediction == 1:
        base_msg = (
            "Waspada tinggi terhadap indikasi penipuan rekrutmen. Jangan pernah mentransfer uang, "
            "membeli perlengkapan kerja di muka, atau mengirim foto KTP/rekening pribadi."
        )
        if red_flags:
            return (
                f"{base_msg} Catatan sinyal: {', '.join(red_flags)}. "
                "Verifikasi ulang melalui situs karier resmi dan domain email korporat perusahaan."
            )
        return (
            f"{base_msg} Verifikasi identitas perekrut melalui situs resmi perusahaan atau LinkedIn "
            "sebelum melanjutkan komunikasi."
        )

    if risk_level == "Sedang":
        base_msg = (
            "Lowongan menunjukkan beberapa pola yang perlu diwaspadai. Lakukan pengecekan silang "
            "legalitas perusahaan, domain email perekrut, dan ulasan pelamar lain."
        )
        if red_flags:
            return f"{base_msg} Hal yang perlu dikonfirmasi: {', '.join(red_flags)}."
        return base_msg

    return (
        "Pola teks dan metadata lowongan konsisten dengan rekrutmen resmi. Tetap terapkan "
        "kehati-hatian standar dengan menggunakan jalur lamaran resmi perusahaan dan menghindari "
        "permintaan biaya dalam bentuk apa pun."
    )


def _truncate_summary(text: str, limit: int = 180) -> str:
    """Membuat ringkasan singkat teks deskripsi untuk arsip database."""
    compact = re.sub(r"\s+", " ", (text or "").strip())
    if len(compact) <= limit:
        return compact
    return compact[: limit - 3].rstrip() + "..."


def predict_job_posting(cleaned_data: dict[str, Any]) -> dict[str, Any]:
    """
    Menjalankan inferensi machine learning pada satu data lowongan kerja.

    `cleaned_data` berasal dari `JobPostingForm.cleaned_data` atau dictionary
    dengan kunci fitur teks dan metadata sesuai spesifikasi EMSCAD.
    """
    bundle = get_model_bundle()
    pipeline = bundle["pipeline"]
    feature_columns: list[str] = bundle["feature_columns"]

    combined_text = compose_combined_text(cleaned_data)
    employment_type = str(cleaned_data.get("employment_type") or "Unknown").strip() or "Unknown"
    required_experience = (
        str(cleaned_data.get("required_experience") or "Unknown").strip() or "Unknown"
    )
    telecommuting = int(bool(cleaned_data.get("telecommuting", False)))
    has_company_logo = int(bool(cleaned_data.get("has_company_logo", False)))
    has_questions = int(bool(cleaned_data.get("has_questions", False)))

    row_dict = {
        "combined_text": combined_text,
        "employment_type": employment_type,
        "required_experience": required_experience,
        "telecommuting": telecommuting,
        "has_company_logo": has_company_logo,
        "has_questions": has_questions,
    }

    # Susun DataFrame 1 baris sesuai urutan kolom saat training agar bebas mismatch.
    input_df = pd.DataFrame([row_dict], columns=feature_columns)

    predicted_class = int(pipeline.predict(input_df)[0])
    probabilities = pipeline.predict_proba(input_df)[0]

    # Jaga agar nilai probabilitas selalu berada di rentang 0.0 - 100.0%.
    fraud_prob_pct = round(min(max(float(probabilities[1]) * 100.0, 0.0), 100.0), 2)
    legit_prob_pct = round(100.0 - fraud_prob_pct, 2)

    is_fraud = predicted_class == 1
    status_label = "TERINDIKASI PALSU" if is_fraud else "LOWONGAN ASLI"
    risk_level = classify_risk_level(fraud_prob_pct)
    recommendation = _build_security_recommendation(
        predicted_class, risk_level, cleaned_data
    )

    description_text = str(cleaned_data.get("description") or "")
    text_summary = _truncate_summary(description_text)

    input_summary = [
        {"label": "Tipe Kerja", "value": employment_type},
        {"label": "Pengalaman", "value": required_experience},
        {"label": "Logo Perusahaan", "value": "Ada" if has_company_logo else "Tidak Ada"},
        {"label": "Pertanyaan Screening", "value": "Ada" if has_questions else "Tidak Ada"},
        {"label": "Kerja Remote", "value": "Ya" if telecommuting else "Tidak"},
        {
            "label": "Panjang Teks Gabungan",
            "value": f"{len(combined_text.split())} kata",
        },
    ]

    return {
        "prediction": predicted_class,
        "status_label": status_label,
        "is_fraud": is_fraud,
        "fraud_probability_pct": fraud_prob_pct,
        "legit_probability_pct": legit_prob_pct,
        "risk_level": risk_level,
        "recommendation": recommendation,
        "text_summary": text_summary,
        "input_summary": input_summary,
        "model_name": bundle.get("model_name", "Logistic Regression (Balanced)"),
    }
