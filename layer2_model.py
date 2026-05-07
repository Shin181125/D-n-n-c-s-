"""
╔══════════════════════════════════════════════════════════╗
║  LAYER 2 — MODEL LAYER                                   ║
║  Kiến trúc: MobileNetV2, DenseNet121, InceptionV3               ║
╠══════════════════════════════════════════════════════════╣
║  GIẢI THÍCH CHỨC NĂNG THUẬT TOÁN ĐƯỢC SỬ DỤNG:            ║
║                                                          ║
║  1. Transfer Learning (Học chuyển giao):                 ║
║     Sử dụng lại trọng số (weights) đã được huấn luyện    ║
║     trên tập dữ liệu khổng lồ (ImageNet). Giúp mô hình   ║
║     hội tụ nhanh, cần ít dữ liệu hơn, tăng độ chính xác. ║
║                                                          ║
║  2. Global Average Pooling (Trích xuất đặc trưng toàn cục)║
║     Chuyển đổi các ma trận đặc trưng (feature maps) cuối ║
║     cùng thành một vector 1D bằng cách tính trung bình   ║
║     từng kênh (channel). Giúp giảm thiểu số lượng tham   ║
║     số khổng lồ so với Flatten, chống overfitting (quá   ║
║     khớp) rất hiệu quả.                                  ║
║                                                          ║
║  3. Dense (Fully Connected Layer):                       ║
║     Lớp nơ-ron kết nối đầy đủ. Tầng này học cách tổng    ║
║     hợp các đặc trưng trích xuất từ phần xương sống      ║
║     (backbone) để ra quyết định phân loại.               ║
║                                                          ║
║  4. Dropout (Loại bỏ ngẫu nhiên):                        ║
║     Trong quá trình huấn luyện, ngẫu nhiên ngắt (zero-out)║
║     một tỷ lệ phần trăm (vd 30%) các kết nối. Bắt buộc   ║
║     mạng lưới không được phụ thuộc vào 1 nơ-ron duy nhất,║
║     giúp mô hình khái quát hóa tốt hơn trên dữ liệu mới. ║
║                                                          ║
║  5. Softmax (Hàm kích hoạt đầu ra):                      ║
║     Chuyển đổi điểm số (logits) của lớp cuối cùng thành  ║
║     xác suất (tổng bằng 1). Lớp có xác suất cao nhất sẽ  ║
║     là dự đoán cuối cùng.                                ║
║                                                          ║
║  6. Adam Optimizer & Categorical Crossentropy (Layer 3): ║
║     - Adam: Thuật toán tối ưu hóa tự động điều chỉnh tốc ║
║       độ học (learning rate) cho từng tham số dựa trên   ║
║       động lượng (momentum) và bình phương gradient.     ║
║     - Categorical Crossentropy: Hàm mất mát (loss) tính  ║
║       toán độ sai lệch giữa phân bố xác suất dự đoán và  ║
║       nhãn thật (one-hot encoded).                       ║
╚══════════════════════════════════════════════════════════╝
"""

import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.applications import MobileNetV2, DenseNet121, InceptionV3
from tensorflow.keras.applications import mobilenet_v2, densenet, inception_v3


# ─── CONFIG (import từ config.py) ────────────────────────
from config import (
    IMAGE_SIZE, NUM_CLASSES,
    HEAD_UNITS, HEAD_DROPOUT, MODEL_DISPLAY_NAMES, SUPPORTED_MODELS,
)


# ─── PRIVATE: BUILD CLASSIFICATION HEAD ──────────────────
def _build_head(base_model: tf.keras.Model,
                dense_units: int,
                model_name: str,
                preprocess_fn=None) -> tf.keras.Model:
    """
    Thêm classification head vào base model.

    Kiến trúc head (theo paper):
        [Augmentation]           ← chỉ active khi training=True
        [Preprocess]             ← chuẩn hoá pixel cho từng backbone
        base_model (frozen)
            → GlobalAveragePooling2D
            → Dense(dense_units, activation="relu")
            → Dense(NUM_CLASSES, activation="softmax")

    Mỗi backbone yêu cầu preprocess_input khác nhau:
      • MobileNetV2 : pixels [0,255] → [-1, 1]
      • DenseNet121 : pixels [0,255] → [0,1] + ImageNet mean/std

    Args:
        base_model    : Pretrained base (frozen weights)
        dense_units   : Số units của Dense layer trung gian
        model_name    : Tên model để đặt tên Sequential
        preprocess_fn : Hàm preprocess_input tương ứng với backbone

    Returns:
        tf.keras.Model: Model hoàn chỉnh, sẵn sàng compile
    """
    # Import augmentation builder từ layer1
    from layer1_data import build_augmentation_layer
    aug = build_augmentation_layer()

    model_layers = [
        aug,                                          # Augmentation (chỉ khi training)
    ]

    # [CRITICAL FIX] Thêm preprocess_input để chuẩn hoá pixel
    # cho đúng range mà backbone kỳ vọng (ImageNet pretrained weights)
    if preprocess_fn is not None:
        model_layers.append(
            layers.Lambda(preprocess_fn, name="preprocess_input")
        )

    model_layers.extend([
        base_model,
        layers.GlobalAveragePooling2D(name="global_avg_pool"),
        layers.Dropout(HEAD_DROPOUT, name="head_dropout"),  # Chống overfitting
        layers.Dense(dense_units, activation="relu",
                     name=f"dense_{dense_units}"),
        layers.Dense(NUM_CLASSES, activation="softmax",
                     name="output_softmax"),
    ])

    model = models.Sequential(model_layers, name=MODEL_DISPLAY_NAMES[model_name])
    return model


# ─── MODEL BUILDERS ───────────────────────────────────────
def build_mobilenetv2(input_shape: tuple = (*IMAGE_SIZE, 3)) -> tf.keras.Model:
    """
    MobileNetV2 — Mô hình chính theo paper.

    Đặc điểm:
      • Lightweight: ~2.6M parameters (nhỏ nhất trong 3 model)
      • Nhanh nhất: ~37s training time (theo paper)
      • Accuracy cao nhất: 98.48% (theo paper)
      • Dùng Depthwise Separable Convolutions → hiệu quả trên thiết bị nhúng

    Kiến trúc:
        MobileNetV2 (frozen, ImageNet)
            → GlobalAveragePooling2D
            → Dense(300, ReLU)      ← 300 theo paper
            → Dense(3, Softmax)

    Args:
        input_shape: Shape đầu vào (H, W, C), mặc định (224, 224, 3)

    Returns:
        tf.keras.Model: MobileNetV2 model chưa compile
    """
    base = MobileNetV2(
        input_shape = input_shape,
        include_top = False,       # Bỏ classification head gốc
        weights     = "imagenet",  # Transfer learning từ ImageNet
    )
    base.trainable = False         # Đóng băng toàn bộ base

    return _build_head(base, HEAD_UNITS["mobilenetv2"], "mobilenetv2",
                       preprocess_fn=mobilenet_v2.preprocess_input)


def build_densenet121(input_shape: tuple = (*IMAGE_SIZE, 3)) -> tf.keras.Model:
    """
    DenseNet121 — Mô hình so sánh thứ nhất.

    Đặc điểm:
      • Trung bình: ~7.2M parameters
      • Chậm nhất: ~404s training time (theo paper) — cần GPU
      • Accuracy: 90.91% (theo paper)
      • Dense connections: mỗi layer kết nối với tất cả layers trước

    Kiến trúc:
        DenseNet121 (frozen, ImageNet)
            → GlobalAveragePooling2D
            → Dense(256, ReLU)
            → Dense(3, Softmax)

    Args:
        input_shape: Shape đầu vào (H, W, C), mặc định (224, 224, 3)

    Returns:
        tf.keras.Model: DenseNet121 model chưa compile
    """
    base = DenseNet121(
        input_shape = input_shape,
        include_top = False,
        weights     = "imagenet",
    )
    base.trainable = False

    return _build_head(base, HEAD_UNITS["densenet121"], "densenet121",
                       preprocess_fn=densenet.preprocess_input)


def build_inceptionv3(input_shape: tuple = (*IMAGE_SIZE, 3)) -> tf.keras.Model:
    """
    InceptionV3 — Mô hình tối ưu việc sử dụng tài nguyên.

    Thuật toán chính (Inception Module):
      • Thay vì chọn một kích thước bộ lọc (filter size) cố định (như 3x3 hay 5x5),
        Inception chạy nhiều kích thước bộ lọc cùng một lúc (1x1, 3x3, 5x5) song song,
        cùng với Max Pooling.
      • Mạng tự học được kích thước bộ lọc nào là tốt nhất cho từng đặc trưng hình ảnh.
      • Sử dụng "1x1 convolutions" để giảm số lượng kênh (dimensionality reduction),
        nhờ đó giảm đáng kể chi phí tính toán (compute cost) mặc dù mạng rất sâu (48 layers).

    Đặc điểm:
      • Khả năng nhận diện chi tiết: Cực tốt với các chi tiết có kích thước khác nhau (do đa filter).
      • Kích thước: ~23.8M parameters.
      • Khá phổ biến trong chẩn đoán ảnh y tế X-Quang.

    Kiến trúc:
        InceptionV3 (frozen, ImageNet)
            → GlobalAveragePooling2D
            → Dense(256, ReLU)
            → Dropout
            → Dense(3, Softmax)
    """
    base = InceptionV3(
        input_shape = input_shape,
        include_top = False,
        weights     = "imagenet",
    )
    base.trainable = False

    return _build_head(base, HEAD_UNITS["inceptionv3"], "inceptionv3",
                       preprocess_fn=inception_v3.preprocess_input)


# ─── FACTORY FUNCTION ─────────────────────────────────────
def build_model(model_name: str,
                input_shape: tuple = (*IMAGE_SIZE, 3)) -> tf.keras.Model:
    """
    Factory function — tạo model theo tên.

    Dùng trong main.py và layer3_training.py để chọn model linh hoạt.

    Args:
        model_name : Tên model: "mobilenetv2" | "densenet121" | "inceptionv3"
        input_shape: Shape đầu vào, mặc định (224, 224, 3)

    Returns:
        tf.keras.Model: Model chưa compile (compile ở Layer 3)

    Raises:
        ValueError: Nếu model_name không hợp lệ
    """
    builders = {
        "mobilenetv2": build_mobilenetv2,
        "densenet121" : build_densenet121,
        "inceptionv3" : build_inceptionv3,
    }

    name = model_name.lower().strip()
    if name not in builders:
        raise ValueError(
            f"❌ Model không hợp lệ: '{model_name}'\n"
            f"   Hỗ trợ: {SUPPORTED_MODELS}"
        )

    model = builders[name](input_shape)
    return model


# ─── COMPILE HELPER ───────────────────────────────────────
def compile_model(model: tf.keras.Model,
                  learning_rate: float = 1e-3) -> tf.keras.Model:
    """
    Compile model với optimizer Adam và loss categorical_crossentropy.

    Tách riêng khỏi build để Layer 3 có thể compile sau khi
    load checkpoint (tránh reset optimizer state).

    Args:
        model        : Model chưa compile
        learning_rate: Learning rate ban đầu (mặc định 1e-3)

    Returns:
        tf.keras.Model: Model đã compile, sẵn sàng train
    """
    model.compile(
        optimizer = tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss      = "categorical_crossentropy",
        metrics   = ["accuracy"],
    )
    return model


# ─── MODEL INFO HELPER ────────────────────────────────────
def print_model_info(model: tf.keras.Model):
    """
    In thông tin tóm tắt model: tổng params, trainable params,
    và so sánh với số liệu trong paper.

    Args:
        model: tf.keras.Model đã build
    """
    total_params     = model.count_params()
    trainable_params = sum(
        tf.size(w).numpy() for w in model.trainable_weights
    )
    frozen_params    = total_params - trainable_params

    # Tham chiếu từ paper
    paper_params = {
        "MobileNetV2": 2_643_187,
        "DenseNet121": 7_169_091,
        "InceptionV3": 21_802_784 + (2048*HEAD_UNITS.get("inceptionv3", 256)), # Tuỳ thuộc head
    }

    print(f"\n── {model.name} ─────────────────────────────")
    print(f"   Total params      : {total_params:>12,}")
    print(f"   Trainable params  : {trainable_params:>12,}  ← classification head")
    print(f"   Frozen params     : {frozen_params:>12,}  ← base model")

    if model.name in paper_params:
        paper_p = paper_params[model.name]
        match   = "✅" if abs(total_params - paper_p) < 10_000 else "⚠️ "
        print(f"   Paper params      : {paper_p:>12,}  {match}")

    print(f"   Input shape       : {model.input_shape}")
    print(f"   Output shape      : {model.output_shape}")


# ─── QUICK TEST ───────────────────────────────────────────
if __name__ == "__main__":
    print("=" * 55)
    print("  LAYER 2: MODEL LAYER — Kiểm tra kiến trúc")
    print("=" * 55)

    for name in SUPPORTED_MODELS:
        print(f"\n{'─'*55}")
        print(f"  Đang build: {MODEL_DISPLAY_NAMES[name]} ...")
        model = build_model(name)
        compile_model(model)
        print_model_info(model)

    print(f"\n{'='*55}")
    print("  Test factory function:")
    m = build_model("mobilenetv2")
    print(f"  build_model('mobilenetv2') → {m.name}  ✅")

    try:
        build_model("invalid_model")
    except ValueError as e:
        print(f"\n  build_model('invalid_model') → ValueError  ✅")
        print(f"  {str(e).splitlines()[0]}")

    print("\n✅ LAYER 2 kiểm tra xong — Sẵn sàng cho LAYER 3!")
