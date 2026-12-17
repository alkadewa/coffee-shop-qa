@echo off
title Ruang Seduh Assistant - Streamlit
cd /d "%~dp0"

echo ============================================================
echo   Ruang Seduh Assistant - Virtual Barista
echo ============================================================
echo.

if not exist ".venv\Scripts\python.exe" (
    echo [1/3] Membuat virtual environment .venv ...
    python -m venv .venv
    if errorlevel 1 (
        echo.
        echo ERROR: Python tidak ditemukan. Install Python 3.11/3.12 dulu dari python.org
        echo        lalu centang "Add python.exe to PATH" saat instalasi.
        pause
        exit /b 1
    )
)

echo [2/3] Memasang / memeriksa library dari requirements.txt ...
call ".venv\Scripts\activate.bat"
python -m pip install -r requirements.txt
if errorlevel 1 (
    echo.
    echo ERROR saat pip install. Lihat pesan di atas.
    pause
    exit /b 1
)

echo.
echo [3/3] Menjalankan Streamlit ...
echo       Buka browser: http://localhost:8501
echo       Masukkan KENARI_API_KEY di sidebar aplikasi.
echo       Tekan Ctrl+C di jendela ini untuk berhenti.
echo.

python -m streamlit run streamlit_app.py

pause
