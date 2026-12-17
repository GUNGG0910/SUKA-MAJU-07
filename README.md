# E-Com Analytics PHKM 2027 — Proyek Web Lokal (VS Code)

Aplikasi web interaktif untuk **Capstone Project & Pameran PHKM 2027** Program Studi Teknik Informatika, Fakultas Ilmu Komputer, Universitas Mercu Buana.

**Tim Pengembang:**
1. **Agung Ramadany (`41523010197`)** — Klasifikasi Risiko Pembatalan (*Random Forest*)
2. **Hisyam Abdullah (`41523010201`)** — Segmentasi Profil Transaksi (*K-Means Clustering*)
3. **Abyan Daffi Apriansyah (`41523010196`)** — Prediksi Penjualan Mingguan (*XGBoost / Gradient Boosting*)

**Dosen Pengampu:** Sabar Rudiarto, M.Kom.

---

## Struktur Folder Proyek

```text
phkm-ecommerce-analytics/
├── app.py                   # Aplikasi Web Interaktif Python (Streamlit + Plotly)
├── requirements.txt         # Daftar pustaka Python (termasuk XGBoost & Streamlit)
├── src/
│   └── train_models.py      # Skrip pelatihan ulang 3 model dari archive.zip
├── data/
│   ├── dashboard_data.json  # Data audit riil 24 bulan + artefak model portabel
│   └── README_DATA.txt      # Panduan menaruh archive.zip untuk re-training
├── models/                  # Output file .joblib setelah menjalankan train_models.py
├── web_static/              # Versi HTML/CSS/JS murni (langsung jalan via Live Server)
│   ├── index.html
│   ├── style.css
│   ├── script.js
│   └── data.js
└── .vscode/                 # Pengaturan workspace & rekomendasi ekstensi VS Code
```

---

## Cara Membuka & Menjalankan di VS Code

1. **Ekstrak** file `phkm-ecommerce-analytics-vscode.zip`.
2. Buka **Visual Studio Code** → klik **File → Open Folder...** → pilih folder `phkm-ecommerce-analytics`.

Kamu punya **dua cara** menjalankan website ini di lokal:

### Opsi A — Versi Python + Streamlit (Direkomendasikan untuk Pameran PHKM)
Buka terminal di VS Code (`Ctrl + `` ` ``) lalu jalankan:

```bash
# 1. Buat virtual environment (opsional, disarankan)
python -m venv .venv

# 2. Aktifkan virtual environment
# Windows (PowerShell):
.venv\Scripts\Activate.ps1
# Mac / Linux:
source .venv/bin/activate

# 3. Install pustaka Python
pip install -r requirements.txt

# 4. Jalankan aplikasi web interaktif
streamlit run app.py
```

Browser akan otomatis terbuka di `http://localhost:8501`.

### Opsi B — Melatih Ulang Model Asli (XGBoost + 200 Pohon Random Forest) di Lokal
Secara default `app.py` sudah langsung bisa jalan memakai artefak data riil di `data/dashboard_data.json`. Jika ingin melatih ulang model `.joblib` penuh memakai pustaka **XGBoost** lokal:
1. Salin file `archive.zip` (dataset Kaggle *Indonesia E-Commerce Sales & Shipping 2023–2025*) ke dalam folder `data/`.
2. Jalankan di terminal VS Code:
   ```bash
   python src/train_models.py
   ```
3. Jalankan ulang `streamlit run app.py`. Sidebar akan otomatis berubah menjadi `Local .joblib (200 Trees)` dan memakai hasil prediksi **XGBoost** penuh.

### Opsi C — Versi Web Statis (HTML/CSS/JS via VS Code Live Server — Tanpa Install Python)
1. Pasang ekstensi **Live Server** (`ritwickdey.LiveServer`) di VS Code.
2. Buka file `web_static/index.html`, klik kanan → pilih **Open with Live Server** (atau klik tombol **Go Live** di kanan bawah VS Code).
3. Kamu bisa langsung mengubah tampilan di `style.css`, teks di `index.html`, atau logika di `script.js`.
