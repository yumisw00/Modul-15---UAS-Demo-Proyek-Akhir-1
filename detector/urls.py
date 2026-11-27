"""Konfigurasi routing URL untuk aplikasi detector."""

from django.urls import path

from . import views

app_name = "detector"

urlpatterns = [
    path("", views.index_view, name="index"),
    path("evaluasi/", views.evaluation_view, name="evaluation"),
    path("riwayat/<int:pk>/hapus/", views.delete_history_view, name="delete_history"),
]
