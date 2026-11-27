"""
Pengujian Otomatis Aplikasi Deteksi Lowongan Kerja Palsu (JobGuard)
====================================================================
Mencakup:
1. Pengujian render halaman single-page GET `/` dan `/evaluasi/` (offline-safe & bebas FAB).
2. Pengujian POST `/` untuk kasus lowongan asli & terindikasi palsu + simpan ke `JobCheckHistory`.
3. Pengujian validasi POST `/` untuk input tidak valid agar ditolak tanpa disimpan ke DB.
4. Pengujian pencarian riwayat (`?q=...`) dan penghapusan via POST `/riwayat/<id>/hapus/` (tolak GET).
5. Unit test `detector/ml_service.py` (rentang probabilitas, kategori risiko, dan kelengkapan output).
"""

from __future__ import annotations

from django.test import Client, TestCase
from django.urls import reverse
from django.utils.formats import localize

from detector.ml_service import (
    classify_risk_level,
    get_evaluation_metrics,
    predict_job_posting,
)
from detector.models import JobCheckHistory


class DetectorViewTests(TestCase):
    """Menguji alur HTTP GET, POST deteksi lowongan, dan manajemen riwayat."""

    def setUp(self) -> None:
        self.client = Client()
        self.index_url = reverse("detector:index")
        self.evaluation_url = reverse("detector:evaluation")

        self.valid_real_payload = {
            "title": "Senior Python Software Engineer",
            "employment_type": "Full-time",
            "required_experience": "Mid-Senior level",
            "has_company_logo": "on",
            "has_questions": "on",
            "company_profile": (
                "We are a fast-growing cloud technology company helping enterprise "
                "engineering teams automate software delivery and observability."
            ),
            "description": (
                "Our platform team is seeking an experienced Python developer to design "
                "scalable backend REST APIs, collaborate with product managers, review pull "
                "requests, and maintain automated test suites in Django and PostgreSQL."
            ),
            "requirements": (
                "Bachelor degree in Computer Science or equivalent practical experience. "
                "At least 3 years working with Python, Django, SQL databases, and Linux."
            ),
            "benefits": (
                "Competitive base salary, medical coverage, paid annual leave, "
                "and flexible hybrid working schedule."
            ),
        }

        self.valid_fake_payload = {
            "title": "Work From Home Data Entry Clerk - Earn $3000 Weekly",
            "employment_type": "Full-time",
            "required_experience": "Entry level",
            "telecommuting": "on",
            "company_profile": "",
            "description": (
                "Earn money fast working from home as an online data entry typist! "
                "Immediate start available with zero prior experience needed. Earn up to $28 "
                "per hour or $3,000 per week. High school diploma only. Click the link below "
                "to register and submit your personal information to claim your signing bonus."
            ),
            "requirements": (
                "High school graduate, basic computer and internet access, ability to follow "
                "link instructions and pass quick aptitude check."
            ),
            "benefits": "Signing bonus, fast weekly cash payout, flexible hours.",
        }

    def test_index_get_renders_single_page_design_and_offline_safe(self) -> None:
        """Halaman `/` merender hero JobGuard, 3 seksi bernomor, tanpa CDN atau FAB."""
        response = self.client.get(self.index_url)
        html = response.content.decode("utf-8")

        self.assertEqual(response.status_code, 200)
        self.assertIn("Job<span class=\"brand-accent\">Guard</span>", html)
        self.assertIn("RECRUITMENT FRAUD INTELLIGENCE", html)
        self.assertIn("FRAUD INSIGHT", html)
        self.assertIn("Isi Contoh Lowongan Asli", html)
        self.assertIn("Isi Contoh Lowongan Palsu", html)
        self.assertIn("Analisis lowongan", html)
        self.assertIn("Confusion Matrix", html)
        self.assertIn("Indikator Kata &amp; Fitur Kunci", html)
        self.assertIn("Riwayat deteksi lowongan", html)
        self.assertIn("style.css", html)
        self.assertIn("app.js", html)

        # Pastikan 100% offline-safe (tanpa CDN) dan tanpa tombol chat mengambang (FAB)
        self.assertNotIn("cdn.jsdelivr.net", html)
        self.assertNotIn("fonts.googleapis.com", html)
        self.assertNotIn("cdnjs.cloudflare.com", html)
        self.assertNotIn("chatbot", html.lower())

    def test_evaluation_get_returns_200_and_actual_metrics(self) -> None:
        """Halaman `/evaluasi/` menampilkan metrik aktual dari metrics.json dan 2 grafik."""
        metrics = get_evaluation_metrics()
        lr = metrics["models"]["logistic_regression"]
        nb = metrics["models"]["complement_nb"]

        response = self.client.get(self.evaluation_url)
        self.assertEqual(response.status_code, 200)
        self.assertContains(response, lr["model_name"])
        self.assertContains(response, nb["model_name"])
        self.assertContains(response, f"{localize(lr['roc_auc_pct'])}%")
        self.assertContains(response, f"{localize(lr['f1_score_pct'])}%")
        self.assertContains(response, "confusion_matrix.png")
        self.assertContains(response, "feature_importance.png")

    def test_index_post_valid_real_job_saves_history(self) -> None:
        """Input valid lowongan asli menghasilkan LOWONGAN ASLI dan masuk DB."""
        self.assertEqual(JobCheckHistory.objects.count(), 0)

        response = self.client.post(self.index_url, data=self.valid_real_payload)
        self.assertEqual(response.status_code, 200)

        result = response.context["result"]
        self.assertIsNotNone(result)
        self.assertEqual(result["prediction"], 0)
        self.assertEqual(result["status_label"], "LOWONGAN ASLI")
        self.assertEqual(result["risk_level"], "Rendah")
        self.assertContains(response, "Saran Verifikasi Keamanan Pelamar")

        self.assertEqual(JobCheckHistory.objects.count(), 1)
        entry = JobCheckHistory.objects.first()
        self.assertIsNotNone(entry)
        self.assertEqual(entry.title, "Senior Python Software Engineer")
        self.assertEqual(entry.prediction, 0)
        self.assertTrue(entry.has_company_logo)
        self.assertFalse(entry.telecommuting)

    def test_index_post_valid_fake_job_saves_history_and_css_width(self) -> None:
        """Input valid lowongan palsu menghasilkan TERINDIKASI PALSU dan width unlocalized."""
        response = self.client.post(self.index_url, data=self.valid_fake_payload)
        self.assertEqual(response.status_code, 200)

        result = response.context["result"]
        self.assertIsNotNone(result)
        self.assertEqual(result["prediction"], 1)
        self.assertEqual(result["status_label"], "TERINDIKASI PALSU")
        self.assertEqual(result["risk_level"], "Tinggi")
        self.assertContains(response, "TERINDIKASI PALSU")
        self.assertContains(response, "Risiko Tinggi")
        self.assertContains(
            response, f'style="width: {result["fraud_probability_pct"]}%;"'
        )

        self.assertEqual(JobCheckHistory.objects.count(), 1)
        entry = JobCheckHistory.objects.first()
        self.assertIsNotNone(entry)
        self.assertEqual(entry.prediction, 1)
        self.assertEqual(entry.short_status, "PALSU")

    def test_index_post_invalid_input_rejected_without_saving_history(self) -> None:
        """Input tidak valid wajib ditolak form dan tidak disimpan ke database."""
        invalid_payload = {
            "title": "A",  # terlalu pendek (< 3 karakter)
            "employment_type": "InvalidType",
            "required_experience": "InvalidExp",
            "description": "Terlalu singkat",  # < 20 karakter
        }
        response = self.client.post(self.index_url, data=invalid_payload)
        self.assertEqual(response.status_code, 200)

        form = response.context["form"]
        self.assertFalse(form.is_valid())
        self.assertIsNone(response.context["result"])
        self.assertEqual(JobCheckHistory.objects.count(), 0)
        self.assertIn("title", form.errors)
        self.assertIn("employment_type", form.errors)
        self.assertIn("required_experience", form.errors)
        self.assertIn("description", form.errors)

    def test_delete_history_via_post_and_reject_get(self) -> None:
        """Endpoint `/riwayat/<id>/hapus/` menghapus via POST dan menolak GET (405)."""
        entry = JobCheckHistory.objects.create(
            title="Backend Engineer QA Test",
            employment_type="Full-time",
            required_experience="Associate",
            has_company_logo=True,
            has_questions=True,
            telecommuting=False,
            text_summary="Summary lowongan valid untuk uji hapus.",
            prediction=0,
            status_label="LOWONGAN ASLI",
            fraud_probability_pct=2.5,
            risk_level="Rendah",
            recommendation="Aman.",
        )
        delete_url = reverse("detector:delete_history", kwargs={"pk": entry.pk})

        get_resp = self.client.get(delete_url)
        self.assertEqual(get_resp.status_code, 405)
        self.assertEqual(JobCheckHistory.objects.count(), 1)

        post_resp = self.client.post(delete_url)
        self.assertRedirects(post_resp, self.index_url)
        self.assertEqual(JobCheckHistory.objects.count(), 0)

    def test_history_search_query_filters_records(self) -> None:
        """Parameter GET `?q=...` menyaring riwayat berdasarkan judul lowongan."""
        JobCheckHistory.objects.create(
            title="Cloud DevOps Specialist",
            employment_type="Full-time",
            required_experience="Mid-Senior level",
            has_company_logo=True,
            has_questions=True,
            telecommuting=False,
            prediction=0,
            status_label="LOWONGAN ASLI",
            fraud_probability_pct=1.8,
            risk_level="Rendah",
        )
        JobCheckHistory.objects.create(
            title="Instant Cash Data Typist",
            employment_type="Full-time",
            required_experience="Entry level",
            has_company_logo=False,
            has_questions=False,
            telecommuting=True,
            prediction=1,
            status_label="TERINDIKASI PALSU",
            fraud_probability_pct=96.4,
            risk_level="Tinggi",
        )

        resp = self.client.get(self.index_url, {"q": "DevOps"})
        self.assertEqual(resp.status_code, 200)
        self.assertContains(resp, "Cloud DevOps Specialist")
        self.assertNotContains(resp, "Instant Cash Data Typist")


class MLServiceUnitTests(TestCase):
    """Menguji kontrak fungsi inferensi dan kategori risiko di `detector/ml_service.py`."""

    def test_risk_level_thresholds(self) -> None:
        """Verifikasi batas ambang kategori risiko: Rendah (<35%), Sedang (35-69%), Tinggi (>=70%)."""
        self.assertEqual(classify_risk_level(0.0), "Rendah")
        self.assertEqual(classify_risk_level(34.99), "Rendah")
        self.assertEqual(classify_risk_level(35.0), "Sedang")
        self.assertEqual(classify_risk_level(69.99), "Sedang")
        self.assertEqual(classify_risk_level(70.0), "Tinggi")
        self.assertEqual(classify_risk_level(100.0), "Tinggi")

    def test_prediction_probability_range_and_contract(self) -> None:
        """Probabilitas wajib bertipe float 0-100% dan jumlah kedua kelas tepat 100%."""
        samples = [
            {
                "title": "Software Quality Assurance Engineer",
                "employment_type": "Full-time",
                "required_experience": "Mid-Senior level",
                "has_company_logo": True,
                "has_questions": True,
                "telecommuting": False,
                "company_profile": "Established software engineering firm in enterprise SaaS.",
                "description": "Write automated integration tests and collaborate with product engineering.",
                "requirements": "Experience with pytest, Selenium, and CI/CD pipelines.",
                "benefits": "Medical insurance and annual bonus.",
            },
            {
                "title": "Work From Home Earn $500 Daily Typist",
                "employment_type": "Part-time",
                "required_experience": "Entry level",
                "has_company_logo": False,
                "has_questions": False,
                "telecommuting": True,
                "company_profile": "",
                "description": "Make fast money online from home. Click link to apply now, no experience needed.",
                "requirements": "High school diploma and computer.",
                "benefits": "Signing bonus and cash payout.",
            },
        ]

        for sample in samples:
            output = predict_job_posting(sample)
            self.assertIn(output["prediction"], (0, 1))
            self.assertIn(output["status_label"], ("LOWONGAN ASLI", "TERINDIKASI PALSU"))
            self.assertIsInstance(output["fraud_probability_pct"], float)
            self.assertGreaterEqual(output["fraud_probability_pct"], 0.0)
            self.assertLessEqual(output["fraud_probability_pct"], 100.0)
            self.assertAlmostEqual(
                output["fraud_probability_pct"] + output["legit_probability_pct"],
                100.0,
                places=2,
            )
            self.assertIn(output["risk_level"], ("Rendah", "Sedang", "Tinggi"))
            self.assertTrue(len(output["recommendation"]) > 15)
            self.assertEqual(len(output["input_summary"]), 6)
