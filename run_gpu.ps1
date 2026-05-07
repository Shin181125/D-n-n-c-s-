# ─── GPU Training Script ─────────────────────────────────
# Tự động set CUDA PATH và chạy training với GPU

$env:PATH = "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v11.2\bin;" +
            "d:\pneumonia_detection\cuda_dlls;" +
            $env:PATH

$env:TF_CPP_MIN_LOG_LEVEL = "2"  # Ẩn bớt warning log

Write-Host "=== Kiem tra GPU ===" -ForegroundColor Cyan
.\venv_gpu39\Scripts\python.exe -c "import tensorflow as tf; gpus = tf.config.list_physical_devices('GPU'); print('GPU:', gpus)"

Write-Host ""
Write-Host "=== Bat dau Training (GPU) ===" -ForegroundColor Green
.\venv_gpu39\Scripts\python.exe -X utf8 main.py --all
