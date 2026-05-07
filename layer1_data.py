"""
╔══════════════════════════════════════════════════════════╗
║  LAYER 1 — DATA LAYER                                    ║
║  Xử lý dữ liệu: Load, Augment, Prepare Dataset           ║
╠══════════════════════════════════════════════════════════╣
║  Thay đổi so với phiên bản gốc:                          ║
║  [FIX 1] os.makedirs("outputs") guard trong visualize    ║
║  [FIX 2] Assertion kiểm tra thứ tự class                 ║
║  [NEW 3] Thêm val_ds (validation_split=0.15)             ║
║  [NEW 4] API load_datasets() trả về 4 giá trị            ║
║  [OPT 5] _compute_class_weights() dùng os.listdir        ║
║  [NEW 6] print_dataset_stats() để debug                  ║
║  [CFG 7] BATCH_SIZE = 32 (đúng theo paper)               ║
╚══════════════════════════════════════════════════════════╝

Dataset structure expected:
    data/
    ├── train/
    │   ├── Covid/
    │   ├── Normal/
    │   └── Viral Pneumonia/
    └── test/
        ├── Covid/
        ├── Normal/
        └── Viral Pneumonia/
"""

import os
import numpy as np
import matplotlib.pyplot as plt
from sklearn.utils.class_weight import compute_class_weight
import tensorflow as tf
from tensorflow.keras import layers


# ─── CONFIG (import từ config.py) ────────────────────────
from config import (
    IMAGE_SIZE, BATCH_SIZE, NUM_CLASSES, CLASS_NAMES,
    TRAIN_DIR, TEST_DIR, VAL_SPLIT, SEED,
)


# ─── AUGMENTATION LAYER (theo paper) ─────────────────────
def build_augmentation_layer():
    """
    Lớp tăng cường dữ liệu gồm 4 chiến lược theo paper:
      1. RandomFlip        — Lật ngang ngẫu nhiên
      2. RandomRotation    — Xoay ngẫu nhiên ±10%
      3. RandomZoom        — Thu phóng ngẫu nhiên ±10%
      4. RandomTranslation — Dịch chuyển height/width ngẫu nhiên ±10%

    Lớp này chạy trên GPU (khác ImageDataGenerator chạy trên CPU).
    Chỉ áp dụng trong quá trình training, tự động tắt lúc inference.

    Returns:
        tf.keras.Sequential: augmentation layer sẵn sàng nhúng vào model
    """
    augmentation = tf.keras.Sequential([
        layers.RandomFlip("horizontal"),        # 1. Lật ngang
        layers.RandomRotation(0.1),             # 2. Xoay ±10%
        layers.RandomZoom(0.1),                 # 3. Zoom ±10%
        layers.RandomTranslation(0.1, 0.1),     # 4. Dịch height & width
    ], name="augmentation_layer")
    return augmentation


# ─── PRIVATE HELPERS ──────────────────────────────────────
def _compute_class_weights(train_dir: str, class_names: list) -> dict:
    """
    [OPT 5] Tính class weights từ filesystem (nhanh hơn unbatch ~10x).

    Thay vì duyệt toàn bộ tf.data.Dataset, đọc trực tiếp số file
    trong từng thư mục lớp → không tốn I/O pipeline.

    Args:
        train_dir  : Đường dẫn thư mục training
        class_names: Danh sách tên lớp (theo đúng thứ tự index)

    Returns:
        dict: {class_index: weight} ví dụ {0: 1.2, 1: 0.9, 2: 1.1}
    """
    IMG_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tiff"}
    labels = []

    for idx, cls in enumerate(class_names):
        cls_path = os.path.join(train_dir, cls)
        if not os.path.exists(cls_path):
            raise FileNotFoundError(
                f"Không tìm thấy thư mục lớp: '{cls_path}'"
            )
        n_files = sum(
            1 for f in os.listdir(cls_path)
            if os.path.splitext(f)[1].lower() in IMG_EXTS
        )
        labels.extend([idx] * n_files)

    weights = compute_class_weight(
        "balanced",
        classes=np.arange(len(class_names)),
        y=np.array(labels)
    )
    return dict(enumerate(weights))


def _count_class_images(directory: str, class_names: list) -> dict:
    """Đếm số ảnh trong từng lớp của một thư mục split."""
    IMG_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tiff"}
    counts = {}
    for cls in class_names:
        cls_path = os.path.join(directory, cls)
        if os.path.exists(cls_path):
            counts[cls] = sum(
                1 for f in os.listdir(cls_path)
                if os.path.splitext(f)[1].lower() in IMG_EXTS
            )
        else:
            counts[cls] = 0
    return counts


# ─── DATASET STATISTICS ───────────────────────────────────
def print_dataset_stats(
    train_dir: str = TRAIN_DIR,
    test_dir: str  = TEST_DIR,
    class_names: list = CLASS_NAMES
):
    """
    [NEW 6] In thống kê số lượng ảnh mỗi class trong train/ và test/.
    Hữu ích để kiểm tra mất cân bằng dữ liệu trước khi train.

    Args:
        train_dir  : Đường dẫn thư mục train
        test_dir   : Đường dẫn thư mục test
        class_names: Danh sách tên lớp
    """
    print("\n" + "─" * 45)
    print(f"  THỐNG KÊ DATASET")
    print("─" * 45)

    for split_dir, split_name in [(train_dir, "TRAIN"), (test_dir, "TEST")]:
        counts = _count_class_images(split_dir, class_names)
        total  = sum(counts.values())
        print(f"\n  [{split_name}]  (total: {total} ảnh)")
        for cls, n in counts.items():
            bar = "█" * (n // 50)  # mini bar chart
            print(f"    {cls:<20} {n:>5} ảnh  {bar}")

    print("─" * 45)


# ─── LOAD DATASET ─────────────────────────────────────────
def load_datasets(
    train_dir: str   = TRAIN_DIR,
    test_dir: str    = TEST_DIR,
    image_size: tuple = IMAGE_SIZE,
    batch_size: int  = BATCH_SIZE,
    val_split: float = VAL_SPLIT,
    seed: int        = SEED,
) -> tuple:
    """
    [NEW 3, 4] Load train / val / test dataset từ thư mục.

    - train_ds : 85% dữ liệu từ data/train/ (có augmentation áp dụng ngoài)
    - val_ds   : 15% dữ liệu từ data/train/ (không augment, không shuffle)
    - test_ds  : toàn bộ data/test/          (không augment, không shuffle)

    Validation Split:
        validation_split=0.15 dùng chung seed → TF đảm bảo
        train_ds và val_ds KHÔNG overlap nhau.

    Args:
        train_dir  : Đường dẫn thư mục train
        test_dir   : Đường dẫn thư mục test
        image_size : Kích thước ảnh (h, w)
        batch_size : Batch size
        val_split  : Tỉ lệ validation (mặc định 0.15)
        seed       : Random seed để tái hiện kết quả

    Returns:
        tuple: (train_ds, val_ds, test_ds, class_weights)
            - train_ds     : tf.data.Dataset (prefetched)
            - val_ds       : tf.data.Dataset (prefetched)
            - test_ds      : tf.data.Dataset (prefetched)
            - class_weights: dict {0: w0, 1: w1, 2: w2}
    """
    # Kiểm tra thư mục đầu vào
    for d in [train_dir, test_dir]:
        if not os.path.exists(d):
            raise FileNotFoundError(
                f"Không tìm thấy thư mục: '{d}'\n"
                f"Hãy tạo cấu trúc:\n"
                f"  data/train/Covid/\n"
                f"  data/train/Normal/\n"
                f"  data/train/Viral Pneumonia/\n"
                f"  data/test/  (tương tự)"
            )

    _load_kwargs = dict(
        image_size  = image_size,
        batch_size  = batch_size,
        label_mode  = "categorical",
        class_names = CLASS_NAMES,
        seed        = seed,
    )

    # ── Train set: 85% của data/train/ ────────────────────
    train_ds = tf.keras.utils.image_dataset_from_directory(
        train_dir,
        validation_split = val_split,
        subset           = "training",
        shuffle          = True,
        **_load_kwargs
    )

    # ── Validation set: 15% của data/train/ ───────────────
    val_ds = tf.keras.utils.image_dataset_from_directory(
        train_dir,
        validation_split = val_split,
        subset           = "validation",
        shuffle          = False,   # [FIX] val không shuffle
        **_load_kwargs
    )

    # ── Test set: toàn bộ data/test/ ──────────────────────
    test_ds = tf.keras.utils.image_dataset_from_directory(
        test_dir,
        shuffle = False,            # [FIX] test không shuffle
        **_load_kwargs
    )

    # [FIX 2] Kiểm tra thứ tự class khớp CLASS_NAMES
    detected_classes = train_ds.class_names
    assert detected_classes == CLASS_NAMES, (
        f"\n❌ Class order mismatch!\n"
        f"   Detected : {detected_classes}\n"
        f"   Expected : {CLASS_NAMES}\n"
        f"   → Hãy sửa CLASS_NAMES trong config để khớp với thứ tự thư mục."
    )

    # [OPT 5] Tính class weights từ filesystem (không unbatch dataset)
    class_weights = _compute_class_weights(train_dir, CLASS_NAMES)

    # Tính số samples cụ thể để in thống kê
    train_counts = _count_class_images(train_dir, CLASS_NAMES)
    total_train  = sum(train_counts.values())
    n_train      = int(total_train * (1 - val_split))
    n_val        = total_train - n_train
    test_counts  = _count_class_images(test_dir, CLASS_NAMES)
    n_test       = sum(test_counts.values())

    # Optimize pipeline với prefetch
    AUTOTUNE = tf.data.AUTOTUNE
    train_ds = train_ds.prefetch(buffer_size=AUTOTUNE)
    val_ds   = val_ds.prefetch(buffer_size=AUTOTUNE)
    test_ds  = test_ds.prefetch(buffer_size=AUTOTUNE)

    print(f"\n✅ Dataset loaded!")
    print(f"   Class names        : {CLASS_NAMES}")
    print(f"   Training samples   : ~{n_train}  "
          f"({int((1-val_split)*100)}% of {total_train})")
    print(f"   Validation samples : ~{n_val}   "
          f"({int(val_split*100)}% of {total_train})")
    print(f"   Test samples       : {n_test}")
    print(f"   Class weights      : { {k: round(v,4) for k,v in class_weights.items()} }")

    return train_ds, val_ds, test_ds, class_weights


# ─── VISUALIZE SAMPLES ────────────────────────────────────
def visualize_samples(train_ds: tf.data.Dataset, num_images: int = 6):
    """
    Hiển thị một số ảnh mẫu từ training dataset.

    [FIX 1] Tạo thư mục outputs/ tự động nếu chưa tồn tại.

    Args:
        train_ds  : Training dataset
        num_images: Số ảnh hiển thị (mặc định 6)
    """
    os.makedirs("outputs", exist_ok=True)   # [FIX 1]

    plt.figure(figsize=(14, 5))
    plt.suptitle("Mẫu ảnh X-ray từ Training Dataset",
                 fontsize=14, fontweight="bold", y=1.02)

    for images, labels in train_ds.take(1):
        n = min(num_images, len(images))
        for i in range(n):
            ax = plt.subplot(1, n, i + 1)
            img = images[i].numpy().astype("uint8")
            # Hiển thị grayscale nếu ảnh 1 kênh
            if img.shape[-1] == 1:
                plt.imshow(img[:, :, 0], cmap="gray")
            else:
                plt.imshow(img)
            class_idx = np.argmax(labels[i].numpy())
            plt.title(CLASS_NAMES[class_idx], fontsize=9, pad=4)
            plt.axis("off")

    plt.tight_layout()
    save_path = os.path.join("outputs", "sample_images.png")
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.show()
    print(f"✅ Đã lưu ảnh mẫu → {save_path}")


# ─── QUICK TEST ───────────────────────────────────────────
if __name__ == "__main__":
    print("=" * 55)
    print("  LAYER 1: DATA LAYER — Kiểm tra dữ liệu")
    print("=" * 55)

    # In thống kê dataset trước khi load
    print_dataset_stats()

    # Load datasets
    train_ds, val_ds, test_ds, class_weights = load_datasets()

    # Kiểm tra shape batch đầu tiên
    print("\n── Kiểm tra batch shape ─────────────────────────")
    for img_batch, lbl_batch in train_ds.take(1):
        print(f"   Image batch shape : {img_batch.shape}")
        print(f"   Label batch shape : {lbl_batch.shape}")

    # Kiểm tra augmentation layer
    aug = build_augmentation_layer()
    print(f"\n✅ Augmentation layer  : '{aug.name}'")
    print(f"   Số layers trong aug : {len(aug.layers)}")
    for l in aug.layers:
        print(f"     • {l.name}")

    # Visualize mẫu
    visualize_samples(train_ds, num_images=6)

    print("\n✅ LAYER 1 kiểm tra xong — Sẵn sàng cho LAYER 2!")
