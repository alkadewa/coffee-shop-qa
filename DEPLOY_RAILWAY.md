# Deploy Online ke Railway (bukan localhost)

Panduan ini membuat aplikasi Streamlit Anda mendapat URL publik seperti:

```
https://<nama-project>-production-xxxx.up.railway.app/
```

Artinya aplikasi berjalan di server Railway 24 jam, bisa dibuka dari HP/laptop siapa pun
tanpa menjalankan terminal di laptop Anda.

---

## Prasyarat

1. Akun **GitHub** (untuk menyimpan kode).
2. Akun **Railway** — daftar pakai GitHub di <https://railway.com>.
3. **API key Kenari** (dibuat di <https://kenari.id>).
4. Folder project ini sudah berisi:
   `streamlit_app.py`, `requirements.txt`, `data/coffee_shop_menu.csv`,
   `Procfile`, `railway.toml`, `.streamlit/config.toml`.

> ⚠️ **Jangan upload** folder `.venv`, file `.env`, dan jangan pernah menulis API key di kode.
> `.gitignore` yang sudah ada akan mengecualikannya dari GitHub.

---

## Langkah 1 — Upload project ke GitHub

Pilih SALAH SATU cara:

### Cara A — Lewat website GitHub (paling mudah, tanpa install apa pun)

1. Buka <https://github.com> → login → klik **+** (New repository).
2. Repository name: `coffee-shop-qa` → Public → **Create repository**.
3. Di halaman repo, klik **uploading an existing file**.
4. Drag & drop **isi** folder `Project_GenAI` (bukan folder `.venv`):
   `streamlit_app.py`, `requirements.txt`, `Procfile`, `railway.toml`,
   `.python-version`, folder `data/`, folder `.streamlit/`, `README.md`, dll.
5. Klik **Commit changes**.

> Catatan: upload folder `.streamlit` — di Windows folder ini tersembunyi, pastikan ikut ter-upload.

### Cara B — Lewat Git di terminal (sekali saja)

```powershell
cd "C:\Users\acer\OneDrive\Documents\SEMESTER 3 MODUL GenAI\PROJECT GenAI\Project_GenAI"
git init
git add .
git commit -m "Ruang Seduh Assistant - Streamlit + LangChain"
git branch -M main
git remote add origin https://github.com/USERNAME/coffee-shop-qa.git
git push -u origin main
```

Ganti `USERNAME` dengan username GitHub Anda. Jika diminta login, ikuti instruksi GitHub
(biasanya login lewat browser).

---

## Langkah 2 — Buat project di Railway

1. Buka <https://railway.com> → **Login with GitHub**.
2. Klik **New Project** → **Deploy from GitHub repo**.
3. Pilih repository `coffee-shop-qa` → Railway langsung build otomatis.
4. Tunggu build selesai (cek tab **Deployments** → klik deployment terbaru).

Railway membaca `railway.toml` + `Procfile`, jadi **tidak perlu** mengetik perintah apa pun.

---

## Langkah 3 — Isi API key (Variables)

1. Di project Railway Anda, buka tab **Variables**.
2. Klik **New Variable**, tambahkan:

| Key | Value |
|---|---|
| `KENARI_API_KEY` | `sk-...` (API key Kenari Anda) |
| `KENARI_MODEL` | `deepseek-v4-1-flash` |
| `KENARI_BASE_URL` | `https://kenari.id/v1` |

3. Simpan. Railway akan **redeploy otomatis** setelah variabel diubah.

> Di hosting, retriever memakai TF-IDF ringan secara default (cepat & hemat RAM).
> Vector store MiniLM tetap Anda demokan di notebook Colab.

---

## Langkah 4 — Generate URL publik

1. Di project Railway, buka tab **Settings** → bagian **Networking**.
2. Klik **Generate Domain**.
3. Anda mendapat URL seperti:

```
https://coffee-shop-qa-production-ab12.up.railway.app
```

4. Buka URL itu — **bukan** `localhost:8501` lagi. Inilah yang dipakai untuk presentasi/demo.

---

## Langkah 5 — Update kode di kemudian hari

Setiap Anda push perubahan ke GitHub (`main`), Railway **auto-deploy** versi terbaru:

- Cara A: upload ulang file yang diubah di GitHub → *Commit changes*.
- Cara B: `git add .` → `git commit` → `git push`.

---

## Troubleshooting — kenapa link bisa 502?

URL Railway yang error `502 Bad Gateway` artinya server di belakangnya tidak merespons.
Penyebab tersering pada Streamlit + Railway:

| Penyebab | Perbaikan (sudah disiapkan di project ini) |
|---|---|
| Aplikasi jalan di port 8501, Railway menunggu di `$PORT` | `Procfile` + `railway.toml` memakai `--server.port $PORT --server.address 0.0.0.0` |
| Build gagal / library terlalu berat (PyTorch) sampai timeout/OOM | `requirements.txt` versi ringan (tanpa sentence-transformers); retriever default TF-IDF |
| Healthcheck kena ke `/` padahal Streamlit butuh path khusus | `healthcheckPath = "/_stcore/health"` di `railway.toml` |
| API key belum di-set | Tab **Variables** → `KENARI_API_KEY` (aplikasi tetap tampil, chat menonaktifkan diri dengan info) |
| Deployment crash terus | Tab **Deployments** → klik deployment → **View Logs** untuk melihat error Python-nya |

Di dashboard Railway: **Deployments → deployment aktif → View Logs** adalah tempat pertama
untuk membaca error yang sebenarnya.

---

## Alternatif gratis lain (jika tidak mau pakai Railway)

- **Streamlit Community Cloud** — <https://share.streamlit.io>: hubungkan repo GitHub,
  pilih `streamlit_app.py`, isi *secrets* `KENARI_API_KEY` di Advanced settings.
  Hasilnya URL `*.streamlit.app`. Gratis, tetapi aplikasi *sleep* saat tidak dipakai.

Railway lebih stabil untuk demo karena tidak sleep, tetapi ada kuota berbayar setelah
kredit awal habis.
