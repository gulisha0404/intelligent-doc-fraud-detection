(() => {
  const htmlEl = document.documentElement;
  const themeToggle = document.getElementById("themeToggle");
  const themeIcon = document.getElementById("themeIcon");
  const themeLabel = document.getElementById("themeLabel");

  // --- Theme Persistence ---
  function applyTheme(theme) {
    htmlEl.setAttribute("data-theme", theme);
    localStorage.setItem("df_theme", theme);
    if (theme === "dark") {
      themeIcon.innerHTML = "&#9788;";
      themeLabel.textContent = "Light";
    } else {
      themeIcon.innerHTML = "&#9790;";
      themeLabel.textContent = "Dark";
    }
  }
  applyTheme(localStorage.getItem("df_theme") || "dark");
  themeToggle.addEventListener("click", () => {
    const next = htmlEl.getAttribute("data-theme") === "dark" ? "light" : "dark";
    applyTheme(next);
  });

  // --- Navigation Tabs ---
  const navTabs = document.querySelectorAll(".nav-tab");
  const tabPanels = {
    analyze: document.getElementById("tab-analyze"),
    history: document.getElementById("tab-history"),
  };

  function switchTab(name) {
    navTabs.forEach((btn) => btn.classList.toggle("active", btn.dataset.tab === name));
    Object.entries(tabPanels).forEach(([k, el]) => {
      el.classList.toggle("hidden", k !== name);
    });
    if (name === "history") loadHistory();
  }

  navTabs.forEach((btn) => {
    btn.addEventListener("click", () => switchTab(btn.dataset.tab));
  });

  // --- Drag & Drop + File Selection ---
  const dropZone = document.getElementById("dropZone");
  const fileInput = document.getElementById("fileInput");
  const fileNameDisplay = document.getElementById("fileNameDisplay");
  const analyzeBtn = document.getElementById("analyzeBtn");
  const analyzeForm = document.getElementById("analyzeForm");
  const docTypeSelect = document.getElementById("docTypeSelect");
  const loadingBanner = document.getElementById("loadingBanner");
  const errorBanner = document.getElementById("errorBanner");

  let selectedFile = null;

  function setSelectedFile(file) {
    selectedFile = file;
    if (file) {
      const sizeKb = (file.size / 1024).toFixed(1);
      fileNameDisplay.textContent = `Selected: ${file.name} (${sizeKb} KB)`;
      analyzeBtn.disabled = false;
    } else {
      fileNameDisplay.textContent = "Supports JPG, PNG, PDF (max 20 MB)";
      analyzeBtn.disabled = true;
    }
  }

  dropZone.addEventListener("click", () => fileInput.click());
  dropZone.addEventListener("keydown", (e) => {
    if (e.key === "Enter" || e.key === " ") {
      e.preventDefault();
      fileInput.click();
    }
  });
  fileInput.addEventListener("change", () => {
    if (fileInput.files.length > 0) setSelectedFile(fileInput.files[0]);
  });

  ["dragenter", "dragover"].forEach((evt) => {
    dropZone.addEventListener(evt, (e) => {
      e.preventDefault();
      dropZone.classList.add("dragover");
    });
  });
  ["dragleave", "drop"].forEach((evt) => {
    dropZone.addEventListener(evt, (e) => {
      e.preventDefault();
      dropZone.classList.remove("dragover");
    });
  });
  dropZone.addEventListener("drop", (e) => {
    if (e.dataTransfer.files.length > 0) {
      setSelectedFile(e.dataTransfer.files[0]);
    }
  });

  // --- Demo Sample Menu ---
  const demoBtn = document.getElementById("demoBtn");
  const demoMenu = document.getElementById("demoMenu");

  demoBtn.addEventListener("click", (e) => {
    e.stopPropagation();
    demoMenu.classList.toggle("hidden");
  });
  document.addEventListener("click", () => demoMenu.classList.add("hidden"));

  document.querySelectorAll(".demo-option").forEach((opt) => {
    opt.addEventListener("click", async () => {
      demoMenu.classList.add("hidden");
      await runAnalysisRequest(`/api/demo/${opt.dataset.sample}`, { method: "POST" });
    });
  });

  // --- Form Submit ---
  analyzeForm.addEventListener("submit", async (e) => {
    e.preventDefault();
    if (!selectedFile) return;
    const formData = new FormData();
    formData.append("file", selectedFile);
    formData.append("doc_type", docTypeSelect.value);
    await runAnalysisRequest("/api/analyze", { method: "POST", body: formData });
  });

  async function runAnalysisRequest(url, options) {
    errorBanner.classList.add("hidden");
    loadingBanner.classList.remove("hidden");
    analyzeBtn.disabled = true;

    try {
      const res = await fetch(url, options);
      const data = await res.json();
      if (!res.ok) {
        throw new Error(data.error || "Analysis failed.");
      }
      renderReport(data);
    } catch (err) {
      errorBanner.textContent = err.message;
      errorBanner.classList.remove("hidden");
    } finally {
      loadingBanner.classList.add("hidden");
      analyzeBtn.disabled = !selectedFile;
    }
  }

  // --- Chart.js Risk Gauge ---
  let gaugeChart = null;

  function renderGauge(score) {
    const ctx = document.getElementById("riskGaugeChart").getContext("2d");
    const color =
      score >= 65 ? "#ef4444" : score >= 35 ? "#f59e0b" : "#10b981";
    const remainder = Math.max(0, 100 - score);

    if (gaugeChart) gaugeChart.destroy();
    gaugeChart = new Chart(ctx, {
      type: "doughnut",
      data: {
        labels: ["Risk", "Safe Margin"],
        datasets: [
          {
            data: [score, remainder],
            backgroundColor: [color, "rgba(148, 163, 184, 0.18)"],
            borderWidth: 0,
          },
        ],
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        rotation: -90,
        circumference: 180,
        cutout: "74%",
        plugins: {
          legend: { display: false },
          tooltip: { enabled: false },
        },
      },
    });
  }

  // --- Render Forensic Report ---
  function renderReport(data) {
    const dash = document.getElementById("resultsDashboard");
    dash.classList.remove("hidden");

    const score = Number(data.risk_score || 0);
    document.getElementById("riskScoreValue").textContent = score.toFixed(1);
    renderGauge(score);

    const badge = document.getElementById("verdictBadge");
    badge.textContent = data.verdict;
    badge.className = "verdict-badge";
    if (data.verdict === "Authentic") badge.classList.add("verdict-authentic");
    else if (data.verdict === "Suspicious") badge.classList.add("verdict-suspicious");
    else badge.classList.add("verdict-high");

    document.getElementById("docMetaSummary").textContent =
      `${data.filename} • Type: ${(data.detected_doc_type || "unknown").toUpperCase()}`;

    const reportBtn = document.getElementById("downloadReportBtn");
    reportBtn.href = `/api/report/${data.scan_id}`;

    // Telemetry KPIs
    const imgF = data.image_forensics || {};
    document.getElementById("kpiEla").textContent = `${imgF.ela_mean ?? "--"} / ${imgF.ela_std ?? "--"}`;
    document.getElementById("kpiPatch").textContent =
      `${imgF.high_error_patch_score ?? 0} (${imgF.suspect_block_count ?? 0} blocks)`;
    document.getElementById("kpiNoise").textContent = `${imgF.noise_anomaly_score ?? 0}`;
    document.getElementById("kpiMl").textContent = `${data.ml_anomaly_score ?? 0} / 100`;

    // OCR Fallback Notice
    const ocrNotice = document.getElementById("ocrNoticeBanner");
    if (data.ocr && !data.ocr.ocr_available && data.ocr.ocr_notice) {
      ocrNotice.textContent = data.ocr.ocr_notice;
      ocrNotice.classList.remove("hidden");
    } else {
      ocrNotice.classList.add("hidden");
    }

    // Images (cache-busted)
    const bust = `?t=${Date.now()}`;
    document.getElementById("annotatedImg").src = `${data.images.annotated}${bust}`;
    document.getElementById("elaImg").src = `${data.images.ela}${bust}`;

    // Explainable Findings grouped by category
    const findingsContainer = document.getElementById("findingsContainer");
    findingsContainer.innerHTML = "";
    const categories = ["Image Forensics", "Metadata", "Cross-Field Logic", "ML Anomaly Score"];
    const findings = data.findings || [];

    categories.forEach((cat) => {
      const group = findings.filter((f) => f.category === cat);
      if (group.length === 0) return;
      const heading = document.createElement("div");
      heading.className = "finding-group-title";
      heading.textContent = cat;
      findingsContainer.appendChild(heading);

      group.forEach((f) => {
        const item = document.createElement("div");
        item.className = `finding-item ${f.severity}`;
        item.innerHTML = `
          <div class="finding-head">
            <strong>${escapeHtml(f.title)}</strong>
            <span class="severity-pill severity-${escapeHtml(f.severity)}">${escapeHtml(f.severity)}</span>
          </div>
          <p class="finding-desc">${escapeHtml(f.description)}</p>
        `;
        findingsContainer.appendChild(item);
      });
    });

    // Extracted OCR Fields
    const fieldsGrid = document.getElementById("extractedFieldsGrid");
    fieldsGrid.innerHTML = "";
    const fields = (data.ocr && data.ocr.extracted_fields) || {};
    const fieldEntries = Object.entries(fields);
    if (fieldEntries.length === 0) {
      fieldsGrid.innerHTML = `<p class="muted">No structured OCR fields extracted.</p>`;
    } else {
      fieldEntries.forEach(([k, v]) => {
        const chip = document.createElement("div");
        chip.className = "field-chip";
        chip.innerHTML = `<span>${escapeHtml(k)}</span><strong>${escapeHtml(String(v))}</strong>`;
        fieldsGrid.appendChild(chip);
      });
    }

    // Verification Checks Table
    const tbody = document.getElementById("checksTableBody");
    tbody.innerHTML = "";
    const checks = (data.ocr && data.ocr.checks) || [];
    if (checks.length === 0) {
      tbody.innerHTML = `<tr><td colspan="4" class="muted center-cell">No verification checks executed.</td></tr>`;
    } else {
      checks.forEach((c) => {
        const tr = document.createElement("tr");
        tr.title = c.detail || "";
        tr.innerHTML = `
          <td><strong>${escapeHtml(c.name)}</strong><br><span class="muted">${escapeHtml(c.detail || "")}</span></td>
          <td>${escapeHtml(c.expected)}</td>
          <td>${escapeHtml(c.actual)}</td>
          <td><span class="status-pill status-${escapeHtml(c.status)}">${escapeHtml(c.status)}</span></td>
        `;
        tbody.appendChild(tr);
      });
    }

    // Raw Metadata & OCR Text
    document.getElementById("rawMetadataPre").textContent = JSON.stringify(
      (data.metadata && data.metadata.metadata_fields) || {},
      null,
      2
    );
    document.getElementById("rawOcrPre").textContent =
      (data.ocr && data.ocr.raw_text) || "(No OCR text extracted)";

    dash.scrollIntoView({ behavior: "smooth", block: "start" });
  }

  // --- Scan History ---
  document.getElementById("refreshHistoryBtn").addEventListener("click", loadHistory);

  async function loadHistory() {
    const tbody = document.getElementById("historyTableBody");
    try {
      const res = await fetch("/api/history");
      const data = await res.json();
      const rows = data.history || [];
      if (rows.length === 0) {
        tbody.innerHTML = `<tr><td colspan="7" class="muted center-cell">No scans recorded yet.</td></tr>`;
        return;
      }
      tbody.innerHTML = "";
      rows.forEach((r) => {
        const badgeCls =
          r.verdict === "Authentic"
            ? "verdict-authentic"
            : r.verdict === "Suspicious"
            ? "verdict-suspicious"
            : "verdict-high";
        const tr = document.createElement("tr");
        tr.innerHTML = `
          <td>#${r.id}</td>
          <td>${escapeHtml(r.created_at)}</td>
          <td>${escapeHtml(r.filename)}</td>
          <td>${escapeHtml((r.detected_doc_type || "").toUpperCase())}</td>
          <td><strong>${Number(r.risk_score).toFixed(1)}</strong> / 100</td>
          <td><span class="verdict-badge ${badgeCls}">${escapeHtml(r.verdict)}</span></td>
          <td>
            <button class="btn btn-secondary view-scan-btn" data-id="${r.id}" type="button">View</button>
            <a class="btn btn-ghost" href="/api/report/${r.id}" target="_blank" rel="noopener">Report</a>
          </td>
        `;
        tbody.appendChild(tr);
      });

      document.querySelectorAll(".view-scan-btn").forEach((btn) => {
        btn.addEventListener("click", async () => {
          const res = await fetch(`/api/report/${btn.dataset.id}?format=json`);
          const report = await res.json();
          switchTab("analyze");
          renderReport(report);
        });
      });
    } catch (err) {
      tbody.innerHTML = `<tr><td colspan="7" class="muted center-cell">Failed to load history.</td></tr>`;
    }
  }

  // --- Image Zoom Modal ---
  const imgModal = document.getElementById("imgModal");
  const modalImg = document.getElementById("modalImg");
  const closeModalBtn = document.getElementById("closeModalBtn");

  document.querySelectorAll(".forensic-img").forEach((img) => {
    img.addEventListener("click", () => {
      if (!img.src) return;
      modalImg.src = img.src;
      imgModal.classList.remove("hidden");
    });
  });

  closeModalBtn.addEventListener("click", () => imgModal.classList.add("hidden"));
  imgModal.querySelector(".modal-backdrop").addEventListener("click", () => {
    imgModal.classList.add("hidden");
  });

  function escapeHtml(str) {
    return String(str)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }
})();
