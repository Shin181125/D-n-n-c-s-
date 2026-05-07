import sys
if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import os
import io
import numpy as np
import tensorflow as tf
from flask import Flask, request, jsonify, render_template
from werkzeug.utils import secure_filename
from tensorflow.keras.preprocessing import image
from tensorflow.keras.applications import mobilenet_v2, densenet, inception_v3

from config import IMAGE_SIZE, CLASS_NAMES, OUTPUTS_ROOT

app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # Tối đa 16MB
app.config['UPLOAD_FOLDER'] = 'uploads'

# Đảm bảo thư mục upload tồn tại
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

# ─── LOAD MODEL TOÀN CỤC ─────────────────────────────────
# Mặc định load InceptionV3
MODEL_NAME = "inceptionv3"
global_model = None

def load_ai_model():
    global global_model
    model_path = os.path.join(OUTPUTS_ROOT, MODEL_NAME, "best_model.keras")
    
    if not os.path.exists(model_path):
        print(f"⚠️ Không tìm thấy file mô hình '{model_path}'. Chạy 'py -3.11 main.py' trước.")
        return None
        
    preprocess_fns = {
        "mobilenetv2": mobilenet_v2.preprocess_input,
        "densenet121": densenet.preprocess_input,
        "inceptionv3": inception_v3.preprocess_input,
    }
    
    fn = preprocess_fns.get(MODEL_NAME)
    
    print(f"📦 Đang nạp mô hình {MODEL_NAME.upper()}...")
    model = tf.keras.models.load_model(
        model_path,
        custom_objects={'preprocess_input': fn}
    )
    print("✅ Nạp mô hình thành công!")
    return model

# ─── API ENDPOINTS ───────────────────────────────────────

@app.route('/')
def index():
    """Giao diện chính"""
    # Gửi CLASS_NAMES sang Frontend để biết có bao nhiêu lớp (2 hoặc 3 lớp)
    return render_template('index.html', classes=CLASS_NAMES)

@app.route('/predict', methods=['POST'])
def predict():
    """Nhận ảnh từ web và chẩn đoán"""
    global global_model
    if global_model is None:
        global_model = load_ai_model()
        if global_model is None:
            return jsonify({'error': 'Chưa nạp được mô hình AI. Vui lòng kiểm tra lại.'}), 500

    if 'file' not in request.files:
        return jsonify({'error': 'Không có tệp tin nào được tải lên.'}), 400
        
    file = request.files['file']
    if file.filename == '':
        return jsonify({'error': 'Không có tệp tin nào được chọn.'}), 400

    try:
        # Lưu file tạm thời
        filename = secure_filename(file.filename)
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(filepath)
        
        # Tiền xử lý ảnh
        img = image.load_img(filepath, target_size=IMAGE_SIZE)
        img_array = image.img_to_array(img)
        img_batch = np.expand_dims(img_array, axis=0)
        
        # Chẩn đoán
        predictions = global_model.predict(img_batch, verbose=0)[0]
        
        # Format kết quả
        predicted_idx = int(np.argmax(predictions))
        predicted_class = CLASS_NAMES[predicted_idx]
        confidence = float(predictions[predicted_idx])
        
        details = []
        for name, prob in zip(CLASS_NAMES, predictions):
            details.append({
                'name': name,
                'probability': float(prob * 100)
            })
            
        # Xoá file sau khi dự đoán xong để dọn dẹp
        os.remove(filepath)
        
        return jsonify({
            'success': True,
            'predicted_class': predicted_class,
            'confidence': confidence * 100,
            'details': details
        })

    except Exception as e:
        return jsonify({'error': str(e)}), 500


if __name__ == '__main__':
    # Nạp model ngay khi khởi động server
    global_model = load_ai_model()
    print("\n🚀 Server đang chạy tại: http://127.0.0.1:5000\n")
    app.run(debug=True, use_reloader=False)
