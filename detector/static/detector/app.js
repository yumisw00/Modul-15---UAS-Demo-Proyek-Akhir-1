/**
 * Interaksi UI Lokal JobGuard (100% Vanilla JS, Tanpa CDN)
 * ==========================================================
 * Menangani:
 * 1. Tombol preset demo cepat (Contoh Lowongan Asli & Contoh Lowongan Palsu).
 * 2. Pembaruan badge status input ("Menunggu isi" -> "Terisi") & kartu metadata.
 * 3. Modal lightbox pembesaran grafik (klik kartu grafik / Esc / backdrop).
 * 4. Pencarian langsung (live filter) pada tabel riwayat deteksi lowongan.
 * 5. Scroll halus ke panel hasil prediksi atau banner validasi setelah submit POST.
 */

(function () {
  "use strict";

  /**
   * Memperbarui badge status pada field teks, textarea, atau select.
   */
  function updateFieldIndicator(inputEl) {
    if (!inputEl) {
      return;
    }

    var fieldName = inputEl.name;
    var badge = document.querySelector('[data-field-badge="' + fieldName + '"]');
    if (!badge) {
      return;
    }

    var rawVal = (inputEl.value || "").trim();
    if (!rawVal) {
      badge.textContent = "Menunggu isi";
      badge.className = "live-badge";
      return;
    }

    if (inputEl.tagName === "TEXTAREA") {
      var wordCount = rawVal.split(/\s+/).filter(Boolean).length;
      if (fieldName === "description" && rawVal.length < 20) {
        badge.textContent = "Terlalu pendek";
        badge.className = "live-badge is-warn";
      } else {
        badge.textContent = "Terisi (" + wordCount + " kata)";
        badge.className = "live-badge is-filled";
      }
      return;
    }

    badge.textContent = "Terisi";
    badge.className = "live-badge is-filled";
  }

  /**
   * Memperbarui status visual kartu checkbox metadata (logo, screening, remote).
   */
  function updateMetaCheckbox(checkboxEl) {
    if (!checkboxEl) {
      return;
    }
    var card = checkboxEl.closest("[data-meta-card]");
    var badge = document.querySelector('[data-field-badge="' + checkboxEl.name + '"]');
    var checked = Boolean(checkboxEl.checked);

    if (card) {
      card.classList.toggle("is-checked", checked);
    }
    if (badge) {
      badge.textContent = checked ? "Aktif" : "Tidak aktif";
      badge.className = checked ? "live-badge is-filled" : "live-badge";
    }
  }

  /**
   * Mendaftarkan listener input & menginisialisasi seluruh badge status saat halaman dimuat.
   */
  function initFormIndicators() {
    var form = document.getElementById("job-analysis-form");
    if (!form) {
      return;
    }

    var controls = form.querySelectorAll(".form-control");
    controls.forEach(function (el) {
      updateFieldIndicator(el);
      el.addEventListener("input", function () {
        updateFieldIndicator(el);
      });
      el.addEventListener("change", function () {
        updateFieldIndicator(el);
      });
    });

    var checkboxes = form.querySelectorAll(".meta-checkbox-input");
    checkboxes.forEach(function (cb) {
      updateMetaCheckbox(cb);
      cb.addEventListener("change", function () {
        updateMetaCheckbox(cb);
      });
    });
  }

  /**
   * Menghubungkan 2 tombol preset cepat untuk demo presentasi & pengujian UI.
   */
  function initPresetButtons() {
    var presets = {
      real: {
        id_title: "Senior Python Software Engineer",
        id_employment_type: "Full-time",
        id_required_experience: "Mid-Senior level",
        id_has_company_logo: true,
        id_has_questions: true,
        id_telecommuting: false,
        id_company_profile:
          "We are a fast-growing cloud technology company helping enterprise engineering teams automate software delivery and observability across distributed microservices.",
        id_description:
          "Our platform team is seeking an experienced Python developer to design scalable backend REST APIs, collaborate with product managers, review pull requests, and maintain automated test suites in Django and PostgreSQL.",
        id_requirements:
          "Bachelor degree in Computer Science or equivalent practical experience. At least 3 years working with Python, Django, SQL databases, and Linux environments. Strong communication and teamwork skills.",
        id_benefits:
          "Competitive base salary, comprehensive medical and dental coverage, paid annual leave, professional learning budget, and flexible hybrid working schedule."
      },
      fake: {
        id_title: "Work From Home Data Entry Clerk - Earn $3000 Weekly",
        id_employment_type: "Full-time",
        id_required_experience: "Entry level",
        id_has_company_logo: false,
        id_has_questions: false,
        id_telecommuting: true,
        id_company_profile: "",
        id_description:
          "Earn money fast working from home as an online data entry typist! Immediate start available with zero prior experience needed. Earn up to $28 per hour or $3,000 per week. High school diploma only. Click the link below to register and submit your personal information to claim your signing bonus and compensation package immediately.",
        id_requirements:
          "High school graduate, basic computer and internet access, ability to follow link instructions and pass quick aptitude check.",
        id_benefits:
          "Signing bonus, fast weekly cash payout, flexible hours, work from home anywhere."
      }
    };

    function applyPreset(values) {
      Object.keys(values).forEach(function (id) {
        var el = document.getElementById(id);
        if (!el) {
          return;
        }
        if (el.type === "checkbox") {
          el.checked = Boolean(values[id]);
          updateMetaCheckbox(el);
        } else {
          el.value = values[id];
          updateFieldIndicator(el);
        }
      });
    }

    var btnReal = document.getElementById("btn-preset-real");
    var btnFake = document.getElementById("btn-preset-fake");

    if (btnReal) {
      btnReal.addEventListener("click", function () {
        applyPreset(presets.real);
      });
    }

    if (btnFake) {
      btnFake.addEventListener("click", function () {
        applyPreset(presets.fake);
      });
    }
  }

  /**
   * Mengelola modal lightbox saat kartu grafik di Seksi 02/03 atau /evaluasi/ diklik.
   */
  function initChartLightbox() {
    var modal = document.getElementById("chart-lightbox");
    var modalImg = document.getElementById("lightbox-img");
    var modalTitle = document.getElementById("lightbox-title");
    var closeBtn = document.getElementById("lightbox-close");
    var triggers = document.querySelectorAll(".chart-zoom-trigger");

    if (!modal || !modalImg || !modalTitle || !triggers.length) {
      return;
    }

    function openModal(src, alt, caption) {
      modalImg.src = src;
      modalImg.alt = alt || caption;
      modalTitle.textContent = caption || "Detail Visualisasi Model";
      modal.hidden = false;
      document.body.style.overflow = "hidden";
    }

    function closeModal() {
      modal.hidden = true;
      modalImg.src = "";
      document.body.style.overflow = "";
    }

    triggers.forEach(function (btn) {
      btn.addEventListener("click", function () {
        var img = btn.querySelector("img");
        if (img) {
          openModal(
            img.getAttribute("src"),
            img.getAttribute("alt"),
            btn.getAttribute("data-lightbox-caption")
          );
        }
      });
    });

    if (closeBtn) {
      closeBtn.addEventListener("click", closeModal);
    }

    modal.addEventListener("click", function (event) {
      if (event.target === modal) {
        closeModal();
      }
    });

    document.addEventListener("keydown", function (event) {
      if (event.key === "Escape" && !modal.hidden) {
        closeModal();
      }
    });
  }

  /**
   * Menyaring baris tabel riwayat secara langsung saat pengguna mengetik di kotak cari.
   */
  function initHistorySearch() {
    var searchInput = document.getElementById("history-search");
    var rows = document.querySelectorAll("[data-history-row]");
    var countEl = document.getElementById("history-count");
    var emptyFilteredEl = document.getElementById("history-empty-filtered");

    if (!searchInput || !rows.length) {
      return;
    }

    searchInput.addEventListener("input", function () {
      var keyword = (searchInput.value || "").trim().toLowerCase();
      var visibleCount = 0;

      rows.forEach(function (row) {
        var text = (row.getAttribute("data-search-text") || row.textContent || "").toLowerCase();
        var match = !keyword || text.indexOf(keyword) !== -1;
        row.hidden = !match;
        if (match) {
          visibleCount += 1;
        }
      });

      if (countEl) {
        countEl.textContent = visibleCount + " analisis";
      }
      if (emptyFilteredEl) {
        emptyFilteredEl.hidden = visibleCount > 0;
      }
    });
  }

  /**
   * Menggulir halus ke hasil prediksi atau banner error setelah halaman dimuat ulang pasca-POST.
   */
  function scrollAfterPost() {
    var resultEl = document.getElementById("hasil-prediksi");
    var errorEl = document.getElementById("form-error-banner");
    var target = resultEl || errorEl;

    if (target) {
      target.scrollIntoView({ behavior: "smooth", block: "nearest" });
    }
  }

  document.addEventListener("DOMContentLoaded", function () {
    initFormIndicators();
    initPresetButtons();
    initChartLightbox();
    initHistorySearch();
    scrollAfterPost();
  });
})();
