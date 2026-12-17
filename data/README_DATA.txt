Skrip pelatihan ulang lokal:

    .venv/bin/python src/train_models.py

Urutan pencarian dataset otomatis:
1. Argumen CLI `--dataset-dir <path>` atau variabel lingkungan `PHKM_DATASET_DIR`
2. Folder `data/` ini (atau ekstrak otomatis dari `data/archive.zip`)
3. Folder saudara `../Dataset_PHKM` (`all_months_clean.csv` dan file `*_public.xlsx`)

Catatan: Jika dataset belum tersedia, aplikasi `app.py` maupun `web_static/index.html`
tetap dapat langsung dijalankan menggunakan artefak di `data/dashboard_data.json`
dan `web_static/data.js`.
