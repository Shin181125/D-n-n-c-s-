"""
╔══════════════════════════════════════════════════════════╗
║  CONFIG — Cấu hình tập trung cho toàn bộ Pipeline        ║
║  Tất cả hyperparameters, paths, và hằng số định nghĩa    ║
║  tại đây để tránh trùng lặp giữa các layer.              ║
╚══════════════════════════════════════════════════════════╝
"""

# ─── PATHS ───────────────────────────────────────────────
TRAIN_DIR    = "data/train"
TEST_DIR     = "data/test"
OUTPUTS_ROOT = "outputs"

# ─── DATA ────────────────────────────────────────────────
import os

IMAGE_SIZE  = (224, 224)
BATCH_SIZE  = 32

if os.path.exists(TRAIN_DIR):
    CLASS_NAMES = sorted([d for d in os.listdir(TRAIN_DIR) if os.path.isdir(os.path.join(TRAIN_DIR, d))])
else:
    CLASS_NAMES = ["Normal", "Pneumonia"]  # Fallback
NUM_CLASSES = len(CLASS_NAMES)
VAL_SPLIT   = 0.15
SEED        = 42

# ─── TRAINING ────────────────────────────────────────────
EPOCHS        = 50
LEARNING_RATE = 1e-3

# ─── FINE-TUNING ─────────────────────────────────────────
FINETUNE_LR              = 1e-5    # Learning rate rất nhỏ cho fine-tune
FINETUNE_LAYERS_PERCENT  = 0.20    # Mở khoá 20% layers cuối backbone

# ─── CALLBACKS ───────────────────────────────────────────
CB_MONITOR         = "val_loss"    # Monitor val_loss (ổn định hơn val_accuracy)
CB_MONITOR_MODE    = "min"         # val_loss → mode min
CB_PATIENCE_EARLY  = 10            # EarlyStopping patience
CB_PATIENCE_LR     = 5             # ReduceLROnPlateau patience
CB_LR_FACTOR       = 0.5           # Hệ số giảm learning rate
CB_LR_MIN          = 1e-6          # Learning rate tối thiểu

# ─── MODEL HEAD ──────────────────────────────────────────
HEAD_UNITS = {
    "mobilenetv2": 300,   # Paper dùng Dense(300) cho MobileNetV2
    "densenet121": 256,   # Dense(256) cho DenseNet121
    "inceptionv3": 256,   # Dense(256) cho InceptionV3
}

HEAD_DROPOUT = 0.3  # Dropout rate cho classification head

MODEL_DISPLAY_NAMES = {
    "mobilenetv2": "MobileNetV2",
    "densenet121": "DenseNet121",
    "inceptionv3": "InceptionV3",
}

SUPPORTED_MODELS = list(HEAD_UNITS.keys())

# ─── PAPER REFERENCE ────────────────────────────────────
PAPER_RESULTS = {
    "mobilenetv2": {"accuracy": 0.9848, "params": 2_643_187, "time_s": 37},
    "densenet121": {"accuracy": 0.9091, "params": 7_169_091, "time_s": 404},
    "inceptionv3": {"accuracy": 0.0, "params": 0, "time_s": 0}, # Không có trong paper gốc
}
