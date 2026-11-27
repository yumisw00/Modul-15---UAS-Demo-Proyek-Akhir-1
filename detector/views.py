"""
Views Aplikasi Web Deteksi Lowongan Kerja Palsu (JobGuard)
==========================================================
Menangani halaman utama single-page (`/`), penyimpanan & penghapusan riwayat
pemeriksaan (`JobCheckHistory`), serta halaman evaluasi model (`/evaluasi/`).
"""

from __future__ import annotations

from django.http import HttpRequest, HttpResponse
from django.shortcuts import get_object_or_404, redirect, render
from django.views.decorators.http import require_POST

from .forms import JobPostingForm
from .ml_service import get_evaluation_metrics, predict_job_posting
from .models import JobCheckHistory


def index_view(request: HttpRequest) -> HttpResponse:
    """
    Halaman utama single-page (`/`):
    1. Hero JobGuard & 3 kartu statistik ringkas.
    2. Seksi 01/03: Form analisis lowongan + 2 tombol preset + panel hasil instan.
    3. Seksi 02/03: Perbandingan model aktual + grafik evaluasi interaktif.
    4. Seksi 03/03: Tabel riwayat deteksi dengan live search & tombol hapus ber-CSRF.
    """
    prediction_result = None

    if request.method == "POST":
        form = JobPostingForm(request.POST)
        if form.is_valid():
            cleaned = form.cleaned_data
            prediction_result = predict_job_posting(cleaned)
            prediction_result["title"] = cleaned["title"]

            # Simpan hasil deteksi valid ke database riwayat.
            saved_entry = JobCheckHistory.objects.create(
                title=cleaned["title"],
                employment_type=cleaned["employment_type"],
                required_experience=cleaned["required_experience"],
                has_company_logo=bool(cleaned["has_company_logo"]),
                has_questions=bool(cleaned["has_questions"]),
                telecommuting=bool(cleaned["telecommuting"]),
                text_summary=prediction_result["text_summary"],
                prediction=prediction_result["prediction"],
                status_label=prediction_result["status_label"],
                fraud_probability_pct=prediction_result["fraud_probability_pct"],
                risk_level=prediction_result["risk_level"],
                recommendation=prediction_result["recommendation"],
            )
            prediction_result["created_at"] = saved_entry.created_at
    else:
        form = JobPostingForm()

    search_query = request.GET.get("q", "").strip()
    total_history_count = JobCheckHistory.objects.count()
    history_qs = JobCheckHistory.objects.all()
    if search_query:
        history_qs = history_qs.filter(title__icontains=search_query)

    metrics_data = get_evaluation_metrics()
    best_key = metrics_data["best_model_key"]

    context = {
        "active_page": "index",
        "form": form,
        "result": prediction_result,
        "metrics_data": metrics_data,
        "best_model_metrics": metrics_data["models"][best_key],
        "lr_metrics": metrics_data["models"]["logistic_regression"],
        "nb_metrics": metrics_data["models"]["complement_nb"],
        "top_features": metrics_data["top_features"],
        "dataset_info": metrics_data["dataset"],
        "history_list": list(history_qs),
        "total_history_count": total_history_count,
        "search_query": search_query,
    }
    return render(request, "detector/index.html", context)


@require_POST
def delete_history_view(request: HttpRequest, pk: int) -> HttpResponse:
    """Menghapus satu entri riwayat deteksi lowongan melalui permintaan POST ber-CSRF."""
    entry = get_object_or_404(JobCheckHistory, pk=pk)
    entry.delete()
    return redirect("detector:index")


def evaluation_view(request: HttpRequest) -> HttpResponse:
    """
    Halaman evaluasi (`/evaluasi/`): mempertahankan rute terpisah dengan gaya
    visual JobGuard untuk menampilkan metrik aktual, Top 15 indikator kata/fitur,
    serta visualisasi evaluasi model.
    """
    metrics_data = get_evaluation_metrics()
    best_key = metrics_data["best_model_key"]

    context = {
        "active_page": "evaluation",
        "metrics_data": metrics_data,
        "dataset_info": metrics_data["dataset"],
        "best_model_metrics": metrics_data["models"][best_key],
        "lr_metrics": metrics_data["models"]["logistic_regression"],
        "nb_metrics": metrics_data["models"]["complement_nb"],
        "top_features": metrics_data["top_features"],
        "total_history_count": JobCheckHistory.objects.count(),
    }
    return render(request, "detector/evaluation.html", context)
