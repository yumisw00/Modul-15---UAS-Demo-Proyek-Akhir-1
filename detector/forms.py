"""
Formulir Pemeriksaan Lowongan Kerja (JobPostingForm)
===================================================
Menangani input teks lowongan kerja dan 5 metadata terstruktur sesuai skema
dataset EMSCAD lengkap dengan label, teks bantuan, dan validasi Bahasa Indonesia.
"""

from __future__ import annotations

from django import forms


class JobPostingForm(forms.Form):
    """Form validasi judul, metadata, dan teks lengkap lowongan kerja."""

    EMPLOYMENT_TYPE_CHOICES = [
        ("Full-time", "Full-time (Penuh Waktu)"),
        ("Part-time", "Part-time (Paruh Waktu)"),
        ("Contract", "Contract (Kontrak)"),
        ("Temporary", "Temporary (Sementara)"),
        ("Other", "Other (Lainnya)"),
        ("Unknown", "Unknown (Tidak Dicantumkan)"),
    ]

    EXPERIENCE_CHOICES = [
        ("Entry level", "Entry level (Pemula)"),
        ("Associate", "Associate (Menengah Awal)"),
        ("Mid-Senior level", "Mid-Senior level (Menengah–Senior)"),
        ("Director", "Director (Direktur)"),
        ("Executive", "Executive (Eksekutif)"),
        ("Internship", "Internship (Magang)"),
        ("Not Applicable", "Not Applicable (Tidak Berlaku)"),
        ("Unknown", "Unknown (Tidak Dicantumkan)"),
    ]

    title = forms.CharField(
        label="Judul Lowongan (Job Title)",
        min_length=3,
        max_length=200,
        required=True,
        help_text="Masukkan judul posisi pekerjaan seperti tertera pada iklan lowongan.",
        error_messages={
            "required": "Judul lowongan wajib diisi.",
            "min_length": "Judul lowongan minimal terdiri dari 3 karakter.",
            "max_length": "Judul lowongan maksimal 200 karakter.",
        },
        widget=forms.TextInput(
            attrs={
                "class": "form-control",
                "id": "id_title",
                "placeholder": "Contoh: Junior Python Backend Developer",
                "autocomplete": "off",
            }
        ),
    )

    employment_type = forms.ChoiceField(
        label="Tipe Pekerjaan (Employment Type)",
        choices=EMPLOYMENT_TYPE_CHOICES,
        initial="Full-time",
        help_text="Jenis ikatan kerja yang ditawarkan pada lowongan.",
        error_messages={
            "required": "Pilih tipe pekerjaan terlebih dahulu.",
            "invalid_choice": "Pilihan tipe pekerjaan tidak valid.",
        },
        widget=forms.Select(
            attrs={"class": "form-control", "id": "id_employment_type"}
        ),
    )

    required_experience = forms.ChoiceField(
        label="Tingkat Pengalaman (Required Experience)",
        choices=EXPERIENCE_CHOICES,
        initial="Mid-Senior level",
        help_text="Level pengalaman kerja yang diminta oleh perekrut.",
        error_messages={
            "required": "Pilih tingkat pengalaman terlebih dahulu.",
            "invalid_choice": "Pilihan tingkat pengalaman tidak valid.",
        },
        widget=forms.Select(
            attrs={"class": "form-control", "id": "id_required_experience"}
        ),
    )

    has_company_logo = forms.BooleanField(
        label="Memiliki Logo Perusahaan",
        required=False,
        initial=True,
        help_text="Iklan lowongan mencantumkan logo resmi perusahaan.",
        widget=forms.CheckboxInput(
            attrs={"class": "meta-checkbox-input", "id": "id_has_company_logo"}
        ),
    )

    has_questions = forms.BooleanField(
        label="Ada Pertanyaan Screening",
        required=False,
        initial=True,
        help_text="Terdapat kuesioner atau pertanyaan penyaringan pelamar.",
        widget=forms.CheckboxInput(
            attrs={"class": "meta-checkbox-input", "id": "id_has_questions"}
        ),
    )

    telecommuting = forms.BooleanField(
        label="Kerja Remote (Telecommuting)",
        required=False,
        initial=False,
        help_text="Lowongan mengiklankan pekerjaan jarak jauh / dari rumah.",
        widget=forms.CheckboxInput(
            attrs={"class": "meta-checkbox-input", "id": "id_telecommuting"}
        ),
    )

    company_profile = forms.CharField(
        label="Profil Perusahaan (Company Profile)",
        required=False,
        max_length=6000,
        help_text="Opsional — deskripsi singkat tentang perusahaan perekrut (dalam Bahasa Inggris untuk akurasi terbaik sesuai dataset EMSCAD).",
        error_messages={
            "max_length": "Profil perusahaan maksimal 6.000 karakter.",
        },
        widget=forms.Textarea(
            attrs={
                "class": "form-control form-textarea",
                "id": "id_company_profile",
                "rows": 3,
                "placeholder": "Contoh: Established SaaS technology company building enterprise analytics platforms...",
            }
        ),
    )

    description = forms.CharField(
        label="Deskripsi Pekerjaan (Job Description)",
        required=True,
        min_length=20,
        max_length=12000,
        help_text="Wajib diisi (minimal 20 karakter) — salin uraian tugas, tanggung jawab, dan informasi pekerjaan.",
        error_messages={
            "required": "Deskripsi pekerjaan wajib diisi agar model NLP dapat menganalisis teks lowongan.",
            "min_length": "Deskripsi pekerjaan terlalu singkat (minimal 20 karakter).",
            "max_length": "Deskripsi pekerjaan maksimal 12.000 karakter.",
        },
        widget=forms.Textarea(
            attrs={
                "class": "form-control form-textarea",
                "id": "id_description",
                "rows": 4,
                "placeholder": "Contoh: We are looking for an experienced engineer to design REST APIs, maintain database schemas, and collaborate with product teams...",
            }
        ),
    )

    requirements = forms.CharField(
        label="Persyaratan Pelamar (Requirements)",
        required=False,
        max_length=8000,
        help_text="Opsional — kualifikasi pendidikan, keterampilan teknis, atau pengalaman yang dibutuhkan.",
        error_messages={
            "max_length": "Persyaratan pelamar maksimal 8.000 karakter.",
        },
        widget=forms.Textarea(
            attrs={
                "class": "form-control form-textarea",
                "id": "id_requirements",
                "rows": 3,
                "placeholder": "Contoh: Bachelor degree in Computer Science, 3+ years of Python/Django experience...",
            }
        ),
    )

    benefits = forms.CharField(
        label="Benefit & Kompensasi (Benefits)",
        required=False,
        max_length=6000,
        help_text="Opsional — fasilitas kerja, asuransi kesehatan, cuti, atau skema bonus yang ditawarkan.",
        error_messages={
            "max_length": "Bagian benefit maksimal 6.000 karakter.",
        },
        widget=forms.Textarea(
            attrs={
                "class": "form-control form-textarea",
                "id": "id_benefits",
                "rows": 3,
                "placeholder": "Contoh: Health insurance, annual performance bonus, flexible working hours...",
            }
        ),
    )

    def clean_title(self) -> str:
        """Memastikan judul lowongan tidak hanya berisi spasi dan memenuhi panjang minimal."""
        title = (self.cleaned_data.get("title") or "").strip()
        if len(title) < 3:
            raise forms.ValidationError("Judul lowongan minimal terdiri dari 3 karakter.")
        return title

    def clean_description(self) -> str:
        """Memastikan deskripsi pekerjaan berisi teks bermakna minimal 20 karakter."""
        description = (self.cleaned_data.get("description") or "").strip()
        if len(description) < 20:
            raise forms.ValidationError(
                "Deskripsi pekerjaan terlalu singkat (minimal 20 karakter non-spasi)."
            )
        return description
