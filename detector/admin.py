"""Konfigurasi panel admin Django untuk model JobCheckHistory."""

from django.contrib import admin

from .models import JobCheckHistory


@admin.register(JobCheckHistory)
class JobCheckHistoryAdmin(admin.ModelAdmin):
    """Menampilkan daftar riwayat deteksi lowongan pada antarmuka admin."""

    list_display = (
        "title",
        "employment_type",
        "required_experience",
        "status_label",
        "fraud_probability_pct",
        "risk_level",
        "created_at",
    )
    list_filter = ("prediction", "risk_level", "employment_type", "has_company_logo")
    search_fields = ("title", "text_summary")
