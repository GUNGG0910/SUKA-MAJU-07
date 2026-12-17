(function () {
  const D = window.PHKM_DATA;
  if (!D) {
    alert("Data tidak ditemukan. Pastikan file data.js berada satu folder dengan index.html.");
    return;
  }

  const fmtNum = (n) => new Intl.NumberFormat("id-ID").format(Math.round(n));
  const fmtRp = (n) => "Rp " + fmtNum(n);
  const fmtDecId = (n, digits) => Number(n).toFixed(digits).replace(".", ",");
  const charts = {};

  const NAVY = "#0B1F3A";
  const SLATE_BLUE = "#1E3A5F";
  const DIGITAL_BLUE = "#0056B3";
  const TEAL = "#0D9488";
  const CRIMSON = "#DC2626";
  const AMBER = "#D97706";

  // ---- TAB NAVIGATION ----
  function switchTab(tabId) {
    document.querySelectorAll(".tab-btn").forEach((b) => b.classList.toggle("active", b.dataset.tab === tabId));
    document.querySelectorAll(".tab-panel").forEach((p) => p.classList.toggle("active", p.id === "tab-" + tabId));
  }
  document.querySelectorAll(".tab-btn").forEach((b) => b.addEventListener("click", () => switchTab(b.dataset.tab)));
  document.querySelectorAll(".module-card").forEach((c) => c.addEventListener("click", () => switchTab(c.dataset.jump)));

  // ---- DEMO MODAL ----
  const modal = document.getElementById("demoModal");
  document.getElementById("btnDemoModal").addEventListener("click", () => modal.classList.remove("hidden"));
  document.getElementById("btnCloseModal").addEventListener("click", () => modal.classList.add("hidden"));
  modal.addEventListener("click", (e) => { if (e.target === modal) modal.classList.add("hidden"); });

  // =======================================================================
  // TAB 1: RINGKASAN EKSEKUTIF
  // =======================================================================
  const ov = D.overview;
  const rf = D.rf;
  const km = D.kmeans;
  const fc = D.forecast;

  document.getElementById("kpiRawItems").textContent = fmtNum(ov.total_raw_items);
  document.getElementById("kpiOrdersMeta").textContent = `${fmtNum(ov.total_orders)} pesanan unik (24 bulan)`;
  document.getElementById("kpiUnits").textContent = fmtNum(ov.total_units_sold);
  document.getElementById("kpiActiveMeta").textContent = `${fmtNum(ov.active_items)} item aktif • ${ov.total_categories} kategori`;
  document.getElementById("kpiCancelRate").textContent = `${ov.cancel_rate_pct}%`;
  document.getElementById("kpiCancelMeta").textContent = `${fmtNum(ov.cancelled_orders)} batal vs ${fmtNum(ov.completed_orders)} selesai`;
  document.getElementById("kpiPromoMult").textContent = `${ov.promo.multiplier}×`;
  document.getElementById("kpiPromoMeta").textContent = `${ov.promo.double_orders} vs ${ov.promo.regular_orders} pesanan/hari`;

  // Dynamic module summary metrics (no hardcoded stale numbers)
  document.getElementById("modRfMetric").textContent = `ROC-AUC ${fmtDecId(rf.metrics_benchmark.roc_auc, 3)}`;
  document.getElementById("modKmMetric").textContent = `Silhouette ${fmtDecId(km.silhouette_k3, 4)}`;
  document.getElementById("modFcMetric").textContent = `R² ${fmtDecId(fc.metrics.r2, 4)}`;

  document.getElementById("collabAcademicText").textContent =
    `Audit anti-data leakage, pemulihan ${fmtNum(ov.recovered_dates)} tanggal hilang, sanitasi 32 kolom PII, serta evaluasi kuantitatif Random Forest (AUC ${fmtDecId(rf.metrics_benchmark.roc_auc, 3)}), K-Means (Silhouette ${fmtDecId(km.silhouette_k3, 4)}), dan XGBoost (R² ${fmtDecId(fc.metrics.r2, 4)}).`;
  document.getElementById("collabIndustryText").textContent =
    `Membantu operasional ritel digital & UMKM menekan pembatalan pra-kirim, menyusun promo bundling sesuai segmen keranjang, dan mengotomasi jadwal restok (total transaksi selesai ${fmtRp(ov.total_revenue_completed_idr)}).`;

  function renderMonthly(mode) {
    const ctx = document.getElementById("chartMonthly");
    if (charts.monthly) charts.monthly.destroy();
    const m = ov.monthly;
    if (mode === "qty") {
      charts.monthly = new Chart(ctx, {
        data: {
          labels: m.months,
          datasets: [
            { type: "bar", label: "Unit Terjual (Qty)", data: m.qty, backgroundColor: "rgba(30,58,95,0.88)", yAxisID: "y" },
            { type: "line", label: "Jumlah Pesanan", data: m.orders, borderColor: CRIMSON, backgroundColor: CRIMSON, tension: 0.25, borderWidth: 2.5, yAxisID: "y1" }
          ]
        },
        options: {
          responsive: true, maintainAspectRatio: false,
          scales: {
            y: { position: "left", title: { display: true, text: "Unit Terjual" } },
            y1: { position: "right", grid: { drawOnChartArea: false }, title: { display: true, text: "Jumlah Pesanan" } }
          }
        }
      });
    } else {
      charts.monthly = new Chart(ctx, {
        type: "bar",
        data: {
          labels: m.months,
          datasets: [{ label: "Nilai Transaksi Selesai (Rp Juta)", data: m.rev_jt, backgroundColor: TEAL }]
        },
        options: {
          responsive: true, maintainAspectRatio: false,
          scales: { y: { title: { display: true, text: "Rp Juta" } } }
        }
      });
    }
  }
  renderMonthly("qty");
  document.getElementById("btnMetricQty").addEventListener("click", (e) => {
    e.target.classList.add("active");
    document.getElementById("btnMetricRev").classList.remove("active");
    renderMonthly("qty");
  });
  document.getElementById("btnMetricRev").addEventListener("click", (e) => {
    e.target.classList.add("active");
    document.getElementById("btnMetricQty").classList.remove("active");
    renderMonthly("rev");
  });

  charts.top8 = new Chart(document.getElementById("chartTop8"), {
    type: "bar",
    data: {
      labels: ov.top8.labels,
      datasets: [{ label: "Total Unit Terjual", data: ov.top8.values, backgroundColor: [DIGITAL_BLUE, DIGITAL_BLUE, DIGITAL_BLUE, "#94A3B8", "#94A3B8", "#94A3B8", "#94A3B8", "#94A3B8"] }]
    },
    options: { indexAxis: "y", responsive: true, maintainAspectRatio: false, plugins: { legend: { display: false } } }
  });

  charts.promo = new Chart(document.getElementById("chartPromo"), {
    type: "bar",
    data: {
      labels: ["Pesanan / Hari", "Unit / Hari"],
      datasets: [
        { label: "Hari Biasa", data: [ov.promo.regular_orders, ov.promo.regular_qty], backgroundColor: "#94A3B8" },
        { label: "Tanggal Kembar (1.1–12.12)", data: [ov.promo.double_orders, ov.promo.double_qty], backgroundColor: CRIMSON }
      ]
    },
    options: { responsive: true, maintainAspectRatio: false }
  });

  // =======================================================================
  // TAB 2: MODUL 1 — RANDOM FOREST
  // =======================================================================
  const bm = rf.metrics_benchmark;
  document.getElementById("rfBenchMetrics").innerHTML = `
    <div class="mini-pill">Akurasi: <strong>${bm.accuracy}%</strong></div>
    <div class="mini-pill">Recall Batal: <strong>${bm.recall}%</strong></div>
    <div class="mini-pill">ROC-AUC: <strong>${bm.roc_auc}</strong></div>
  `;

  function fillSelect(id, list, defVal) {
    const el = document.getElementById(id);
    el.innerHTML = list.map((v) => `<option value="${v}">${v}</option>`).join("");
    el.value = defVal;
  }
  fillSelect("rfPay", rf.feature_schema.pay, "COD");
  fillSelect("rfShip", rf.feature_schema.ship, "Hemat");
  fillSelect("rfReg", rf.feature_schema.reg, "Jabodetabek & Jabar");

  function runRfSimulator() {
    const qty = Number(document.getElementById("rfQty").value) || 1;
    const wt = Number(document.getElementById("rfWeight").value) || 500;
    const cats = Number(document.getElementById("rfCats").value) || 1;
    const disc = Number(document.getElementById("rfDisc").value) || 0;
    const ongkir = Number(document.getElementById("rfOngkir").value) || 10000;
    const pay = document.getElementById("rfPay").value;
    const ship = document.getElementById("rfShip").value;
    const reg = document.getElementById("rfReg").value;

    document.getElementById("rfOngkirVal").textContent = fmtRp(ongkir);

    const xVec = [
      qty, wt, cats, disc, ongkir,
      ...rf.feature_schema.pay.map((c) => (c === pay ? 1 : 0)),
      ...rf.feature_schema.ship.map((c) => (c === ship ? 1 : 0)),
      ...rf.feature_schema.reg.map((c) => (c === reg ? 1 : 0)),
    ];

    const votes = rf.trees.map((t) => {
      let node = 0;
      while (t.l[node] !== -1) {
        node = xVec[t.f[node]] <= t.t[node] ? t.l[node] : t.r[node];
      }
      return t.p[node];
    });
    const prob = votes.reduce((a, b) => a + b, 0) / votes.length;
    const pct = (prob * 100).toFixed(1);

    document.getElementById("rfProbDisplay").textContent = pct + "%";
    const fill = document.getElementById("rfGaugeFill");
    fill.style.width = Math.min(100, prob * 100) + "%";

    const badge = document.getElementById("rfRiskBadge");
    const rec = document.getElementById("rfRecText");
    if (prob >= 0.55) {
      fill.style.background = CRIMSON;
      badge.className = "risk-pill risk-high";
      badge.textContent = "RISIKO TINGGI — PERLU KONFIRMASI";
      rec.innerHTML = "<strong>Aksi Admin:</strong> Konfirmasi kesesuaian ongkir &amp; alamat ke pembeli lewat chat sebelum cetak resi, atau tawarkan opsi pengiriman lebih ekonomis.";
    } else if (prob >= 0.42) {
      fill.style.background = AMBER;
      badge.className = "risk-pill risk-med";
      badge.textContent = "RISIKO SEDANG — PANTAU PESANAN";
      rec.innerHTML = "<strong>Aksi Admin:</strong> Pantau tenggat verifikasi pembayaran atau kesiapan penerima COD sebelum penjemputan kurir.";
    } else {
      fill.style.background = TEAL;
      badge.className = "risk-pill risk-low";
      badge.textContent = "RISIKO RENDAH — AMAN DIPROSES";
      rec.innerHTML = "<strong>Aksi Admin:</strong> Pesanan berprofil stabil dan dapat langsung diteruskan ke antrean pengemasan otomatis.";
    }

    document.getElementById("rfTreeDots").innerHTML = votes
      .map((v, i) => `<span class="tree-dot ${v >= 0.5 ? "batal" : "aman"}">Pohon ${i + 1}: ${(v * 100).toFixed(0)}%</span>`)
      .join("");
  }

  ["rfQty", "rfWeight", "rfCats", "rfDisc", "rfOngkir", "rfPay", "rfShip", "rfReg"].forEach((id) => {
    document.getElementById(id).addEventListener("input", runRfSimulator);
    document.getElementById(id).addEventListener("change", runRfSimulator);
  });

  document.querySelectorAll("[data-rf-preset]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const p = btn.dataset.rfPreset;
      const presets = {
        safe: { rfQty: 1, rfWeight: 500, rfCats: 1, rfDisc: 0, rfOngkir: 10000, rfPay: "ShopeePay", rfShip: "Reguler", rfReg: "Jabodetabek & Jabar" },
        mid: { rfQty: 3, rfWeight: 2400, rfCats: 2, rfDisc: 0, rfOngkir: 24000, rfPay: "COD", rfShip: "Hemat", rfReg: "Sumatera" },
        high: { rfQty: 1, rfWeight: 1000, rfCats: 1, rfDisc: 0, rfOngkir: 35000, rfPay: "Gerai Retail", rfShip: "Hemat", rfReg: "Sumatera" }
      }[p];
      Object.entries(presets).forEach(([k, v]) => { document.getElementById(k).value = v; });
      runRfSimulator();
    });
  });
  runRfSimulator();

  charts.rfImp = new Chart(document.getElementById("chartRfImp"), {
    type: "bar",
    data: {
      labels: rf.feature_importance.map((i) => i.name),
      datasets: [{ label: "Importance (%)", data: rf.feature_importance.map((i) => i.val), backgroundColor: SLATE_BLUE }]
    },
    options: { indexAxis: "y", responsive: true, maintainAspectRatio: false, plugins: { legend: { display: false } } }
  });

  charts.payRate = new Chart(document.getElementById("chartPayRate"), {
    type: "bar",
    data: {
      labels: rf.pay_rates.map((i) => i.pay_group),
      datasets: [{ label: "Batal (%)", data: rf.pay_rates.map((i) => i.rate), backgroundColor: rf.pay_rates.map((i) => (i.rate > 18 ? CRIMSON : TEAL)) }]
    },
    options: { responsive: true, maintainAspectRatio: false, plugins: { legend: { display: false } } }
  });

  // =======================================================================
  // TAB 3: MODUL 2 — K-MEANS CLUSTERING
  // =======================================================================
  document.getElementById("kmBenchMetrics").innerHTML = `
    <div class="mini-pill">Sampel Selesai: <strong>${fmtNum(km.n_samples)}</strong></div>
    <div class="mini-pill">K Optimal: <strong>${km.k_optimal}</strong></div>
    <div class="mini-pill">Silhouette: <strong>${km.silhouette_k3}</strong></div>
  `;

  const kmColors = [TEAL, AMBER, NAVY];
  const scatterDatasets = km.profiles.map((p, cid) => ({
    label: `C${cid}: ${p.name}`,
    data: km.scatter.filter((pt) => pt.cluster === cid).map((pt) => ({ x: pt.pay_k, y: pt.wt_kg })),
    backgroundColor: kmColors[cid],
    pointRadius: 5
  }));
  scatterDatasets.push({
    label: "Pesanan Uji Anda",
    data: [{ x: 45, y: 1.2 }],
    backgroundColor: CRIMSON,
    borderColor: "#0F172A",
    borderWidth: 2,
    pointRadius: 11,
    pointStyle: "star"
  });

  charts.kmScatter = new Chart(document.getElementById("chartKmScatter"), {
    type: "scatter",
    data: { datasets: scatterDatasets },
    options: {
      responsive: true, maintainAspectRatio: false,
      scales: {
        x: { title: { display: true, text: "Total Pembayaran (Rp Ribu)" } },
        y: { title: { display: true, text: "Berat Paket (kg)" } }
      }
    }
  });

  function runKmSimulator() {
    const vals = [
      Number(document.getElementById("kmQty").value) || 1,
      Number(document.getElementById("kmPay").value) || 20000,
      Number(document.getElementById("kmWeight").value) || 500,
      Number(document.getElementById("kmCats").value) || 1,
      Number(document.getElementById("kmOngkir").value) || 10000,
    ];
    const scaled = vals.map((v, i) => (Math.log1p(Math.max(0, v)) - km.scaler_mean[i]) / km.scaler_std[i]);
    let bestC = 0, bestD = Infinity;
    km.centroids.forEach((cen, idx) => {
      const dist = Math.sqrt(cen.reduce((acc, cv, i) => acc + (scaled[i] - cv) ** 2, 0));
      if (dist < bestD) { bestD = dist; bestC = idx; }
    });
    const prof = km.profiles[bestC];
    document.getElementById("kmResultBox").innerHTML = `
      <div class="kpi-label">HASIL SEGMENTASI K-MEANS</div>
      <div style="font-size:1.2rem;font-weight:800;margin:4px 0;">Cluster ${bestC}: ${prof.name} (${prof.pct}%)</div>
      <div><strong>Profil Historis:</strong> Rata-rata ${prof.mean_qty} unit • ${fmtRp(prof.mean_pay)} • ${prof.mean_cats} kategori</div>
      <div style="margin-top:8px;"><strong>Strategi Bisnis:</strong> ${prof.strategy}</div>
    `;
    charts.kmScatter.data.datasets[3].data = [{ x: vals[1] / 1000, y: vals[2] / 1000 }];
    charts.kmScatter.update();
  }

  ["kmQty", "kmPay", "kmWeight", "kmCats", "kmOngkir"].forEach((id) => {
    document.getElementById(id).addEventListener("input", runKmSimulator);
  });
  document.querySelectorAll("[data-km-preset]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const p = btn.dataset.kmPreset;
      const presets = {
        eceran: { kmQty: 1, kmPay: 22000, kmWeight: 500, kmCats: 1, kmOngkir: 10000 },
        campuran: { kmQty: 5, kmPay: 70000, kmWeight: 6800, kmCats: 3, kmOngkir: 21000 },
        grosir: { kmQty: 12, kmPay: 185000, kmWeight: 5500, kmCats: 1, kmOngkir: 38000 }
      }[p];
      Object.entries(presets).forEach(([k, v]) => { document.getElementById(k).value = v; });
      runKmSimulator();
    });
  });
  runKmSimulator();

  charts.elbow = new Chart(document.getElementById("chartElbow"), {
    type: "line",
    data: {
      labels: km.elbow_k.map((k) => "K=" + k),
      datasets: [{
        label: "Inertia (WCSS)",
        data: km.elbow_inertia,
        borderColor: DIGITAL_BLUE,
        backgroundColor: DIGITAL_BLUE,
        pointRadius: km.elbow_k.map((k) => (k === 3 ? 8 : 4)),
        pointBackgroundColor: km.elbow_k.map((k) => (k === 3 ? CRIMSON : DIGITAL_BLUE))
      }]
    },
    options: { responsive: true, maintainAspectRatio: false }
  });

  charts.donut = new Chart(document.getElementById("chartKmDonut"), {
    type: "doughnut",
    data: {
      labels: km.profiles.map((p) => `${p.name} (${p.pct}%)`),
      datasets: [{ data: km.profiles.map((p) => p.count), backgroundColor: kmColors }]
    },
    options: { responsive: true, maintainAspectRatio: false, cutout: "55%" }
  });

  // =======================================================================
  // TAB 4: MODUL 3 — FORECASTING (XGBOOST)
  // =======================================================================
  document.getElementById("fcModelNote").textContent = fc.model_note;
  document.getElementById("fcBenchMetrics").innerHTML = `
    <div class="mini-pill">R²: <strong>${fc.metrics.r2}</strong></div>
    <div class="mini-pill">MAE: <strong>${fc.metrics.mae} unit</strong></div>
    <div class="mini-pill">RMSE: <strong>${fc.metrics.rmse} unit</strong></div>
  `;

  const catKeys = Object.keys(fc.categories);
  const selCat = document.getElementById("fcCategory");
  selCat.innerHTML = [`<option value="__ALL__">Semua Top-10 Kategori (Agregat)</option>`, ...catKeys.map((c) => `<option value="${c}">${c}</option>`)].join("");

  function renderForecast() {
    const key = selCat.value;
    const safety = Number(document.getElementById("fcSafety").value);
    const promo = document.getElementById("fcPromoToggle").checked;
    document.getElementById("fcSafetyVal").textContent = safety + "%";

    let act, prd, fut;
    if (key === "__ALL__") {
      act = fc.test_dates.map((_, i) => catKeys.reduce((s, k) => s + fc.categories[k].actual[i], 0));
      prd = fc.test_dates.map((_, i) => Number(catKeys.reduce((s, k) => s + fc.categories[k].pred[i], 0).toFixed(1)));
      fut = fc.future_dates.map((_, i) => Number(catKeys.reduce((s, k) => s + fc.categories[k].future_4w[i], 0).toFixed(1)));
    } else {
      act = fc.categories[key].actual;
      prd = fc.categories[key].pred;
      fut = fc.categories[key].future_4w;
    }

    const mult = promo ? 1.13 : 1.0;
    const futAdj = fut.map((v) => Number((v * mult).toFixed(1)));
    const totFut = futAdj.reduce((a, b) => a + b, 0);
    const recRestock = Math.ceil(totFut * (1 + safety / 100));

    document.getElementById("fcRestockTotal").textContent = fmtNum(recRestock) + " unit";
    document.getElementById("fcRestockDetail").innerHTML = `Prediksi dasar 4 minggu: <strong>${totFut.toFixed(1)} unit</strong><br>Buffer Safety Stock (+${safety}%): <strong>+${Math.ceil(totFut * (safety / 100))} unit</strong>`;

    const allLabels = [...fc.test_dates, ...fc.future_dates];
    const padNullTest = fc.test_dates.map(() => null);
    const futLine = [...padNullTest.slice(0, -1), prd[prd.length - 1], ...futAdj];

    if (charts.fc) charts.fc.destroy();
    charts.fc = new Chart(document.getElementById("chartForecast"), {
      type: "line",
      data: {
        labels: allLabels,
        datasets: [
          { label: "Aktual (Data Uji)", data: [...act, null, null, null, null], borderColor: NAVY, backgroundColor: NAVY, borderWidth: 2.5, tension: 0.2 },
          { label: "Prediksi (Data Uji)", data: [...prd, null, null, null, null], borderColor: TEAL, borderDash: [6, 4], borderWidth: 2.2, tension: 0.2 },
          { label: "Proyeksi 4 Minggu (Des 2025)", data: futLine, borderColor: CRIMSON, backgroundColor: CRIMSON, borderWidth: 2.8, pointRadius: 5, tension: 0.2 }
        ]
      },
      options: { responsive: true, maintainAspectRatio: false, scales: { y: { title: { display: true, text: "Unit Terjual / Minggu" } } } }
    });

    const tbody = document.querySelector("#tblForecast tbody");
    tbody.innerHTML = fc.future_dates.map((dt, i) => `
      <tr>
        <td>${dt}</td>
        <td>${fut[i]} unit</td>
        <td>${futAdj[i]} unit</td>
        <td><strong>${Math.ceil(futAdj[i] * (1 + safety / 100))} unit</strong></td>
      </tr>
    `).join("");
  }

  selCat.addEventListener("change", renderForecast);
  document.getElementById("fcSafety").addEventListener("input", renderForecast);
  document.getElementById("fcPromoToggle").addEventListener("change", renderForecast);
  renderForecast();

  charts.fcImp = new Chart(document.getElementById("chartFcImp"), {
    type: "bar",
    data: {
      labels: fc.feature_importance.map((i) => i.name),
      datasets: [{ label: "Importance (%)", data: fc.feature_importance.map((i) => i.val), backgroundColor: DIGITAL_BLUE }]
    },
    options: { indexAxis: "y", responsive: true, maintainAspectRatio: false, plugins: { legend: { display: false } } }
  });

  // =======================================================================
  // TAB 5: SPESIFIKASI MODUL & DAMPAK INDUSTRI
  // =======================================================================
  const moduleSpecs = [
    {
      name: "Modul 1 — Klasifikasi Risiko Pembatalan",
      algo: "Random Forest (Balanced, Anti-Leakage)",
      metric: `ROC-AUC ${rf.metrics_benchmark.roc_auc} • Recall ${rf.metrics_benchmark.recall}% • Acc ${rf.metrics_benchmark.accuracy}%`,
      impact: "Peringatan dini pra-kemas & prioritas konfirmasi pesanan berisiko batal",
    },
    {
      name: "Modul 2 — Segmentasi Profil Transaksi",
      algo: "K-Means Clustering (K=3, log1p + StandardScaler)",
      metric: `Silhouette ${km.silhouette_k3} (${fmtNum(km.n_samples)} pesanan selesai)`,
      impact: "Personalisasi voucher upselling, bundling lintas kategori, & skema grosir",
    },
    {
      name: "Modul 3 — Peramalan Penjualan Mingguan",
      algo: fc.model_note.replace("Model Aktif: ", ""),
      metric: `R² ${fc.metrics.r2} • MAE ${fc.metrics.mae} unit • RMSE ${fc.metrics.rmse} unit`,
      impact: "Perencanaan restok 4 minggu + safety stock & antisipasi promo tanggal kembar",
    },
  ];

  document.querySelector("#tblModules tbody").innerHTML = moduleSpecs
    .map((m) => `<tr><td><strong>${m.name}</strong></td><td>${m.algo}</td><td>${m.metric}</td><td>${m.impact}</td></tr>`)
    .join("");
})();
