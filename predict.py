"""
╔══════════════════════════════════════════════════════════╗
║  PREDICT — Chẩn đoán X-Quang thực tế                     ║
║  Dùng mô hình đã huấn luyện để dự đoán ảnh mới          ║
╠══════════════════════════════════════════════════════════╣
║  Cách dùng:                                              ║
║    python predict.py "đường_dẫn_tới_ảnh.jpg"            ║
║                                                          ║
║  Tùy chọn:                                               ║
║    --model inceptionv3 (chọn mô hình, mặc định inceptionv3)║
║    --no-plot           (tắt hiển thị ảnh lên màn hình)   ║
╚══════════════════════════════════════════════════════════╝
"""

import os
import argparse
import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing import image
import matplotlib.pyplot as plt

from config import IMAGE_SIZE, CLASS_NAMES, OUTPUTS_ROOT, MODEL_DISPLAY_NAMES
from tensorflow.keras.applications import mobilenet_v2, densenet, inception_v3

def load_trained_model(model_name: str) -> tf.keras.Model:
    """Load mô hình tốt nhất đã được lưu từ quá trình huấn luyện."""
    model_path = os.path.join(OUTPUTS_ROOT, model_name.lower(), "best_model.keras")
    
    if not os.path.exists(model_path):
        raise FileNotFoundError(
            f"❌ Không tìm thấy file mô hình tại '{model_path}'.\n"
            f"Bạn đã huấn luyện mô hình '{model_name}' chưa?"
        )
    
    print(f"📦 Đang tải mô hình từ '{model_path}'...")
    
    # Keras cần biết hàm preprocess_input nào đã được dùng trong layer Lambda
    preprocess_fns = {
        "mobilenetv2": mobilenet_v2.preprocess_input,
        "densenet121": densenet.preprocess_input,
        "inceptionv3": inception_v3.preprocess_input,
    }
    
    fn = preprocess_fns.get(model_name.lower())
    
    model = tf.keras.models.load_model(
        model_path,
        custom_objects={'preprocess_input': fn}
    )
    return model

def predict_image(model: tf.keras.Model, img_path: str, show_plot: bool = True):
    """Đọc ảnh, dự đoán và in kết quả."""
    if not os.path.exists(img_path):
        raise FileNotFoundError(f"❌ Không tìm thấy file ảnh tại '{img_path}'")

    print(f"🖼️ Đang xử lý ảnh: {img_path}")
    
    # 1. Đọc và thay đổi kích thước ảnh cho khớp với model
    img = image.load_img(img_path, target_size=IMAGE_SIZE)
    
    # 2. Chuyển đổi ảnh thành ma trận numpy (0-255)
    img_array = image.img_to_array(img)
    
    # 3. Thêm chiều batch (1, 224, 224, 3)
    img_batch = np.expand_dims(img_array, axis=0)

    # 4. Dự đoán
    # (Ảnh gốc 0-255 sẽ tự động được chuẩn hoá qua layer 'preprocess_input' bên trong model)
    predictions = model.predict(img_batch, verbose=0)[0]
    
    # 5. Phân tích kết quả
    predicted_class_idx = np.argmax(predictions)
    predicted_class_name = CLASS_NAMES[predicted_class_idx]
    confidence = predictions[predicted_class_idx] * 100

    # Hiển thị Terminal
    print("\n" + "═" * 50)
    print("  KẾT QUẢ CHẨN ĐOÁN AI")
    print("═" * 50)
    print(f"  Kết luận : {predicted_class_name.upper()}")
    print(f"  Độ tin cậy: {confidence:.2f}%")
    print("─" * 50)
    print("  Chi tiết các lớp:")
    for name, prob in zip(CLASS_NAMES, predictions):
        print(f"    - {name:<15}: {prob * 100:>6.2f}%")
    print("═" * 50 + "\n")

    # Hiển thị trực quan (Plot)
    if show_plot:
        plt.figure(figsize=(6, 6))
        # Hiển thị ảnh gốc
        plt.imshow(img)
        plt.axis('off')
        
        # Đổi màu tiêu đề tùy theo kết quả (Màu đỏ nếu viêm phổi, xanh nếu bình thường)
        color = 'red' if 'pneumonia' in predicted_class_name.lower() else 'green'
        title = f"AI CHẨN ĐOÁN: {predicted_class_name.upper()} ({confidence:.1f}%)"
        
        plt.title(title, color=color, fontweight='bold', fontsize=14, pad=15)
        plt.show()

def main():
    parser = argparse.ArgumentParser(description="Chẩn đoán Viêm Phổi qua ảnh X-Quang sử dụng AI")
    parser.add_argument("image_path", type=str, help="Đường dẫn đến file ảnh X-Quang cần chẩn đoán")
    parser.add_argument("--model", type=str, default="inceptionv3", help="Tên mô hình muốn sử dụng (ví dụ: inceptionv3, mobilenetv2)")
    parser.add_argument("--no-plot", action="store_true", help="Không hiển thị cửa sổ ảnh")
    
    args = parser.parse_args()

    # Dùng utf-8 cho terminal Windows để không lỗi font tiếng Việt
    import sys
    if sys.platform == "win32":
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    try:
        model = load_trained_model(args.model)
        predict_image(model, args.image_path, show_plot=not args.no_plot)
    except Exception as e:
        print(f"\n❌ Đã xảy ra lỗi: {e}")

if __name__ == "__main__":
    main()
