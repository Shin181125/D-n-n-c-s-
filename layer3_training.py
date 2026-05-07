"""
╔══════════════════════════════════════════════════════════╗
║  LAYER 3 — TRAINING LAYER                                ║
║  Training, Callbacks, Evaluation, Visualization         ║
╠══════════════════════════════════════════════════════════╣
║  Callbacks theo paper:                                   ║
║    • ModelCheckpoint  — lưu model tốt nhất              ║
║    • EarlyStopping    — dừng sớm nếu không cải thiện    ║
║    • ReduceLROnPlateau — giảm lr khi val_loss bình ổn   ║
║    • CSVLogger        — ghi log từng epoch ra file      ║
╚══════════════════════════════════════════════════════════╝
"""

import os
import time
import json
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import tensorflow as tf
from tensorflow.keras import callbacks
from sklearn.metrics import classification_report, confusion_matrix

# Import từ các layer khác
from layer2_model import compile_model


# ─── CONFIG (import từ config.py) ────────────────────────
from config import (
    CLASS_NAMES, OUTPUTS_ROOT,
    EPOCHS, LEARNING_RATE,
    FINETUNE_LR, FINETUNE_LAYERS_PERCENT,
    CB_MONITOR, CB_MONITOR_MODE,
    CB_PATIENCE_EARLY, CB_PATIENCE_LR, CB_LR_FACTOR, CB_LR_MIN,
)


# ─── CALLBACKS ────────────────────────────────────────────
def get_callbacks(model_name: str, output_dir: str) -> list:
    """
    Tạo danh sách callbacks theo paper.

    4 callbacks:
      1. ModelCheckpoint  — Lưu model khi val_loss giảm
      2. EarlyStopping    — Dừng nếu val_loss không giảm
      3. ReduceLROnPlateau — Giảm lr×0.5 nếu val_loss không giảm 5 epoch
      4. CSVLogger        — Ghi history từng epoch ra CSV

    LƯU Ý: ModelCheckpoint và EarlyStopping cùng monitor val_loss
    (ổn định hơn val_accuracy vì val_accuracy bão hoà ở ~99% khi
    validation set nhỏ). EarlyStopping có restore_best_weights=True.

    Args:
        model_name : Tên model để đặt tên file checkpoint
        output_dir : Thư mục lưu kết quả

    Returns:
        list: Danh sách tf.keras.callbacks
    """
    os.makedirs(output_dir, exist_ok=True)

    checkpoint_path = os.path.join(output_dir, "best_model.keras")
    csv_log_path    = os.path.join(output_dir, "training_log.csv")

    cb_list = [
        # 1. Lưu model tốt nhất theo val_loss
        callbacks.ModelCheckpoint(
            filepath        = checkpoint_path,
            monitor         = CB_MONITOR,
            mode            = CB_MONITOR_MODE,
            save_best_only  = True,
            verbose         = 1,
        ),

        # 2. Dừng sớm nếu val_loss không cải thiện sau N epoch
        callbacks.EarlyStopping(
            monitor             = CB_MONITOR,
            mode                = CB_MONITOR_MODE,
            patience            = CB_PATIENCE_EARLY,
            restore_best_weights= True,
            verbose             = 1,
        ),

        # 3. Giảm lr nếu val_loss bình ổn
        callbacks.ReduceLROnPlateau(
            monitor  = "val_loss",
            factor   = CB_LR_FACTOR,
            patience = CB_PATIENCE_LR,
            min_lr   = CB_LR_MIN,
            verbose  = 1,
        ),

        # 4. Ghi log CSV
        callbacks.CSVLogger(
            filename = csv_log_path,
            append   = False,
        ),
    ]

    print(f"✅ Callbacks ({len(cb_list)}):")
    print(f"   • ModelCheckpoint   → {checkpoint_path}")
    print(f"   • EarlyStopping     (patience={CB_PATIENCE_EARLY}, monitor={CB_MONITOR})")
    print(f"   • ReduceLROnPlateau (patience={CB_PATIENCE_LR}, factor={CB_LR_FACTOR})")
    print(f"   • CSVLogger         → {csv_log_path}")

    return cb_list


# ─── VISUALIZATION ────────────────────────────────────────
def plot_training_curves(history, output_dir: str, model_name: str):
    """
    Vẽ đồ thị Accuracy và Loss qua từng epoch.

    Args:
        history   : Kết quả từ model.fit()
        output_dir: Thư mục lưu ảnh
        model_name: Tên model để đặt title
    """
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle(f"Training Curves — {model_name}", fontsize=14, fontweight="bold")

    # ── Accuracy ──────────────────────────────────────────
    axes[0].plot(history.history["accuracy"],
                 label="Train", color="steelblue", linewidth=2)
    axes[0].plot(history.history["val_accuracy"],
                 label="Validation", color="orange",
                 linewidth=2, linestyle="--")
    axes[0].set_title("Accuracy")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Accuracy")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    axes[0].set_ylim([0, 1.05])

    # ── Loss ──────────────────────────────────────────────
    axes[1].plot(history.history["loss"],
                 label="Train", color="steelblue", linewidth=2)
    axes[1].plot(history.history["val_loss"],
                 label="Validation", color="orange",
                 linewidth=2, linestyle="--")
    axes[1].set_title("Loss")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Loss")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    save_path = os.path.join(output_dir, "training_curves.png")
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"   📊 Training curves → {save_path}")


def plot_confusion_matrix(y_true: np.ndarray,
                          y_pred: np.ndarray,
                          output_dir: str,
                          model_name: str):
    """
    Vẽ Confusion Matrix dạng heatmap.

    Args:
        y_true    : Nhãn thực tế (integer array)
        y_pred    : Nhãn dự đoán (integer array)
        output_dir: Thư mục lưu ảnh
        model_name: Tên model để đặt title
    """
    cm = confusion_matrix(y_true, y_pred)

    # Tính accuracy từng class để hiển thị trên diagonal
    cm_norm = cm.astype("float") / cm.sum(axis=1, keepdims=True)

    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    fig.suptitle(f"Confusion Matrix — {model_name}",
                 fontsize=14, fontweight="bold")

    # ── Raw counts ────────────────────────────────────────
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues",
        xticklabels=CLASS_NAMES,
        yticklabels=CLASS_NAMES,
        ax=axes[0],
    )
    axes[0].set_title("Số lượng (Raw Counts)")
    axes[0].set_ylabel("Thực tế")
    axes[0].set_xlabel("Dự đoán")

    # ── Normalized (%) ────────────────────────────────────
    sns.heatmap(
        cm_norm, annot=True, fmt=".2%", cmap="Greens",
        xticklabels=CLASS_NAMES,
        yticklabels=CLASS_NAMES,
        ax=axes[1],
    )
    axes[1].set_title("Tỉ lệ (Normalized %)")
    axes[1].set_ylabel("Thực tế")
    axes[1].set_xlabel("Dự đoán")

    plt.tight_layout()
    save_path = os.path.join(output_dir, "confusion_matrix.png")
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"   📊 Confusion matrix → {save_path}")


# ─── SAVE RESULTS ─────────────────────────────────────────
def save_results(results: dict, output_dir: str):
    """
    Lưu kết quả đánh giá ra file JSON và TXT.

    Args:
        results   : Dict chứa metrics (accuracy, loss, time, report...)
        output_dir: Thư mục lưu
    """
    # Lưu JSON summary
    json_path = os.path.join(output_dir, "results_summary.json")
    json_data = {k: v for k, v in results.items()
                 if k != "classification_report"}
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(json_data, f, indent=2, ensure_ascii=False)

    # Lưu classification report dạng TXT
    txt_path = os.path.join(output_dir, "classification_report.txt")
    with open(txt_path, "w", encoding="utf-8") as f:
        f.write(f"Model: {results.get('model_name', 'unknown')}\n")
        f.write(f"Test Accuracy : {results.get('test_accuracy', 0):.4f}\n")
        f.write(f"Test Loss     : {results.get('test_loss', 0):.4f}\n")
        f.write(f"Training Time : {results.get('training_time_s', 0):.1f}s\n")
        f.write(f"Epochs ran    : {results.get('epochs_ran', 0)}\n")
        f.write("\n" + "─" * 50 + "\n")
        f.write("Classification Report:\n\n")
        f.write(results.get("classification_report", "N/A"))

    print(f"   💾 Results JSON   → {json_path}")
    print(f"   💾 Report TXT     → {txt_path}")


# ─── MAIN TRAINING FUNCTION ───────────────────────────────
def train_and_evaluate(
    model         : tf.keras.Model,
    train_ds      : tf.data.Dataset,
    val_ds        : tf.data.Dataset,
    test_ds       : tf.data.Dataset,
    class_weights : dict,
    model_name    : str,
    epochs        : int = EPOCHS,
    learning_rate : float = LEARNING_RATE,
    finetune      : bool = True,
) -> dict:
    """
    Pipeline training và evaluation hoàn chỉnh cho một model.

    Quy trình 2 giai đoạn:
      Phase 1 (Warm-up): Train head only, backbone frozen
      Phase 2 (Fine-tune): Unlock top 20% backbone layers, lr cực nhỏ

    Args:
        model        : tf.keras.Model chưa compile (từ Layer 2)
        train_ds     : Training dataset (từ Layer 1)
        val_ds       : Validation dataset (từ Layer 1)
        test_ds      : Test dataset (từ Layer 1)
        class_weights: Dict {0: w0, 1: w1, 2: w2} (từ Layer 1)
        model_name   : "mobilenetv2" | "densenet121" | "resnet50"
        epochs       : Số epoch tối đa (chia đôi cho 2 phase)
        learning_rate: Learning rate khởi đầu
        finetune     : Bật/tắt fine-tuning backbone

    Returns:
        dict: Kết quả đánh giá
    """
    display_name = model_name.upper()
    output_dir   = os.path.join(OUTPUTS_ROOT, model_name)
    os.makedirs(output_dir, exist_ok=True)

    print(f"\n{'═'*55}")
    print(f"  TRAINING: {display_name}")
    print(f"{'═'*55}")

    # ── Chia epochs cho 2 phase ─────────────────────────────
    if finetune:
        warmup_epochs   = max(epochs // 2, 5)
        finetune_epochs = epochs - warmup_epochs
    else:
        warmup_epochs   = epochs
        finetune_epochs = 0

    # ══════════════════════════════════════════════════════════
    #  PHASE 1: WARM-UP — Train head only (backbone frozen)
    # ══════════════════════════════════════════════════════════
    print(f"\n  ━ Phase 1: Warm-up (head only, {warmup_epochs} epochs) ━")
    compile_model(model, learning_rate=learning_rate)

    cb_list = get_callbacks(model_name, output_dir)

    t_start = time.time()

    history = model.fit(
        train_ds,
        epochs          = warmup_epochs,
        validation_data = val_ds,
        class_weight    = class_weights,
        callbacks       = cb_list,
        verbose         = 1,
    )

    warmup_time = time.time() - t_start
    warmup_epochs_ran = len(history.history["accuracy"])
    print(f"\n  ⏱  Phase 1 time : {warmup_time:.1f}s ({warmup_epochs_ran} epochs)")

    # ══════════════════════════════════════════════════════════
    #  PHASE 2: FINE-TUNING — Unlock top layers of backbone
    # ══════════════════════════════════════════════════════════
    finetune_epochs_ran = 0
    finetune_time = 0

    if finetune and finetune_epochs > 0:
        print(f"\n  ━ Phase 2: Fine-tuning (top {int(FINETUNE_LAYERS_PERCENT*100)}% backbone, {finetune_epochs} epochs) ━")

        # Tìm base model (backbone) trong Sequential
        base_model = None
        for layer in model.layers:
            if hasattr(layer, 'layers') and len(layer.layers) > 10:
                base_model = layer
                break

        if base_model is not None:
            # Mở khoá toàn bộ
            base_model.trainable = True

            # Freeze các layer đầu, chỉ giữ top 20% trainable
            total_layers = len(base_model.layers)
            freeze_until = int(total_layers * (1 - FINETUNE_LAYERS_PERCENT))

            for layer in base_model.layers[:freeze_until]:
                layer.trainable = False

            trainable_count = sum(1 for l in base_model.layers if l.trainable)
            print(f"     Backbone layers: {total_layers} total, "
                  f"{trainable_count} unfrozen (from layer {freeze_until})")

            # Re-compile với lr cực nhỏ
            compile_model(model, learning_rate=FINETUNE_LR)

            # Callbacks mới cho phase 2 (append CSV)
            ft_output_dir = output_dir
            ft_cb_list = [
                callbacks.ModelCheckpoint(
                    filepath       = os.path.join(ft_output_dir, "best_model.keras"),
                    monitor        = CB_MONITOR,
                    mode           = CB_MONITOR_MODE,
                    save_best_only = True,
                    verbose        = 1,
                ),
                callbacks.EarlyStopping(
                    monitor             = CB_MONITOR,
                    mode                = CB_MONITOR_MODE,
                    patience            = CB_PATIENCE_EARLY,
                    restore_best_weights= True,
                    verbose             = 1,
                ),
                callbacks.ReduceLROnPlateau(
                    monitor  = "val_loss",
                    factor   = CB_LR_FACTOR,
                    patience = CB_PATIENCE_LR,
                    min_lr   = CB_LR_MIN,
                    verbose  = 1,
                ),
                callbacks.CSVLogger(
                    filename = os.path.join(ft_output_dir, "training_log.csv"),
                    append   = True,  # Append to phase 1 log
                ),
            ]

            t_ft_start = time.time()

            history_ft = model.fit(
                train_ds,
                epochs          = warmup_epochs_ran + finetune_epochs,
                initial_epoch   = warmup_epochs_ran,
                validation_data = val_ds,
                class_weight    = class_weights,
                callbacks       = ft_cb_list,
                verbose         = 1,
            )

            finetune_time = time.time() - t_ft_start
            finetune_epochs_ran = len(history_ft.history["accuracy"])

            # Merge histories cho visualization
            for key in history.history:
                if key in history_ft.history:
                    history.history[key].extend(history_ft.history[key])

            print(f"\n  ⏱  Phase 2 time : {finetune_time:.1f}s ({finetune_epochs_ran} epochs)")
        else:
            print("  ⚠️  Không tìm thấy backbone — bỏ qua fine-tuning")

    # ── Tổng kết training ────────────────────────────────────
    total_time = warmup_time + finetune_time
    total_epochs = warmup_epochs_ran + finetune_epochs_ran
    total_params = model.count_params()

    print(f"\n  ⏱  Total time   : {total_time:.1f}s")
    print(f"  📈 Total epochs : {total_epochs}/{epochs}")
    print(f"  📊 Total params  : {total_params:,}")

    # EarlyStopping(restore_best_weights=True) đã tự động quay về epoch
    # có val_loss thấp nhất
    best_model = model

    # ── Evaluate trên test set ─────────────────────────────
    print(f"\n  Đánh giá trên Test Set...")
    test_loss, test_acc = best_model.evaluate(test_ds, verbose=1)
    print(f"\n  ✅ Test Accuracy : {test_acc:.4f} ({test_acc*100:.2f}%)")
    print(f"     Test Loss     : {test_loss:.4f}")

    # Step 6: Predictions cho confusion matrix
    y_pred_prob = best_model.predict(test_ds, verbose=0)
    y_pred      = np.argmax(y_pred_prob, axis=1)

    # Lấy ground truth labels từ dataset
    y_true = np.concatenate([
        np.argmax(labels.numpy(), axis=1)
        for _, labels in test_ds
    ])

    # Classification report
    report = classification_report(
        y_true, y_pred,
        target_names=CLASS_NAMES,
        digits=4,
    )
    print(f"\n── Classification Report ────────────────────────")
    print(report)

    # Step 7: Visualize
    print(f"\n  Lưu kết quả vào '{output_dir}/'...")
    plot_training_curves(history, output_dir, display_name)
    plot_confusion_matrix(y_true, y_pred, output_dir, display_name)

    results = {
        "model_name"           : display_name,
        "test_accuracy"        : round(float(test_acc), 6),
        "test_loss"            : round(float(test_loss), 6),
        "training_time_s"      : round(total_time, 1),
        "epochs_ran"           : total_epochs,
        "total_params"         : total_params,
        "classification_report": report,
    }
    save_results(results, output_dir)

    print(f"\n  ✅ {display_name} hoàn thành!\n")
    return results


# ─── QUICK TEST ───────────────────────────────────────────
if __name__ == "__main__":
    print("=" * 55)
    print("  LAYER 3: TRAINING LAYER — Kiểm tra Callbacks")
    print("=" * 55)

    # Test callbacks khởi tạo không lỗi
    test_output_dir = os.path.join(OUTPUTS_ROOT, "test_run")
    cb = get_callbacks("mobilenetv2", test_output_dir)
    print(f"\n✅ Callbacks khởi tạo: {len(cb)} callbacks")
    for c in cb:
        print(f"   • {c.__class__.__name__}")

    # Kiểm tra thư mục tạo thành công
    assert os.path.exists(test_output_dir), "outputs/test_run/ phải tồn tại"
    print(f"\n✅ Output dir tạo thành công: '{test_output_dir}'")

    # Dọn thư mục test
    import shutil
    shutil.rmtree(test_output_dir)
    print("✅ Dọn thư mục test xong.")

    print("\n✅ LAYER 3 kiểm tra xong — Sẵn sàng cho main.py!")
