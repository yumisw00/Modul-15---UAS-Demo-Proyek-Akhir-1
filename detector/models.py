"""
Model Database Aplikasi Deteksi Lowongan Kerja Palsu (JobGuard)
================================================================
Menyimpan setiap riwayat pemeriksaan lowongan (`JobCheckHistory`) ke SQLite
agar pengguna dapat memantau arsip deteksi, mencari berdasarkan judul
lowongan, dan menghapus entri tertentu melalui halaman utama.
"""

from __future__ import annotations

from django.db import models


class JobCheckHistory(models.Model):
    """Menyimpan input metadata, ringkasan teks, serta hasil deteksi lowongan."""

    title = models.CharField("Judul Lowongan", max_length=200)
    employment_type = models.CharField("Tipe Pekerjaan", max_length=50)
    required_experience = models.CharField("Pengalaman Kerja", max_length=50)
    has_company_logo = models.BooleanField("Memiliki Logo Perusahaan", default=False)
    has_questions = models.BooleanField("Memiliki Pertanyaan Screening", default=False)
    telecommuting = models.BooleanField("Kerja Remote / Telecommuting", default=False)
    text_summary = models.TextField("Ringkasan Teks Lowongan", blank=True, default="")

    prediction = models.IntegerField("Kelas Prediksi")
    status_label = models.CharField("Status Prediksi", max_length=32)
    fraud_probability_pct = models.FloatField("Probabilitas Penipuan (%)")
    risk_level = models.CharField("Tingkat Risiko", max_length=16)
    recommendation = models.TextField("Rekomendasi Keamanan", blank=True, default="")
    created_at = models.DateTimeField("Waktu Analisis", auto_now_add=True)

    class Meta:
        ordering = ["-created_at", "-id"]
        verbose_name = "Riwayat Deteksi Lowongan"
        verbose_name_plural = "Riwayat Deteksi Lowongan"

    def __str__(self) -> str:
        return f"{self.title} ({self.short_status} - {self.fraud_probability_pct:.2f}%)"

    @property
    def avatar_initial(self) -> str:
        """Mengambil huruf/angka pertama judul lowongan untuk ikon avatar tabel."""
        for char in self.title.strip():
            if char.isalnum():
                return char.upper()
        return "J"

    @property
    def short_status(self) -> str:
        """Mengembalikan label status singkat untuk badge kolom STATUS di tabel."""
        return "PALSU" if self.prediction == 1 else "ASLI"
