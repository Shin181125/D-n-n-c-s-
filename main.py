"""
╔══════════════════════════════════════════════════════════╗
║  MAIN — Pipeline Điều phối                               ║
║  Kết nối Layer 1 → Layer 2 → Layer 3                    ║
╠══════════════════════════════════════════════════════════╣
║  Cách dùng:                                              ║
║    python main.py                   # Chỉ MobileNetV2   ║
║    python main.py --all             # So sánh các model ║
║    python main.py --model densenet  # DenseNet121        ║
╚══════════════════════════════════════════════════════════╝
"""

import argparse
import os
import sys

# ─── IMPORT CÁC LAYER ──────────────────────────────────
from layer1_data    import load_datasets, print_dataset_stats
from layer2_model   import build_model
from layer3_training import train_and_evaluate
from config import (
    SUPPORTED_MODELS, MODEL_DISPLAY_NAMES, PAPER_RESULTS,
    OUTPUTS_ROOT, EPOCHS, LEARNING_RATE,
)


# ─── CONSTANTS ───────────────────────────────────────────
# Map alias ngắn → tên đầy đủ
MODEL_ALIASES = {
    "mobilenet"  : "mobilenetv2",
    "mobilenetv2": "mobilenetv2",
    "densenet"   : "densenet121",
    "densenet121": "densenet121",
    "inception"  : "inceptionv3",
    "inceptionv3": "inceptionv3",
}




# ─── CLI PARSER ───────────────────────────────────────────
def parse_args():
    parser = argparse.ArgumentParser(
        prog        = "main.py",
        description = "Pneumonia Detection — 3-Layer Architecture (MobileNetV2 paper)",
        formatter_class=argparse.RawTextHelpFormatter,
    )

    group = parser.add_mutually_exclusive_group()
    group.add_argument(
        "--all",
        action  = "store_true",
        default = False,
        help    = "Train và so sánh các model: MobileNetV2, DenseNet121, InceptionV3",
    )
    group.add_argument(
        "--model",
        type    = str,
        default = None,
        metavar = "NAME",
        help    = (
            "Chọn model cụ thể:\n"
            "  mobilenet / mobilenetv2  → MobileNetV2 (mặc định)\n"
            "  densenet  / densenet121  → DenseNet121\n"
            "  inception / inceptionv3  → InceptionV3"
        ),
    )
    parser.add_argument(
        "--epochs",
        type    = int,
        default = 50,
        help    = "Số epoch tối đa (mặc định: 50)",
    )
    parser.add_argument(
        "--lr",
        type    = float,
        default = LEARNING_RATE,
        help    = f"Learning rate ban đầu (mặc định: {LEARNING_RATE})",
    )
    parser.add_argument(
        "--no-finetune",
        action  = "store_true",
        default = False,
        help    = "Tắt fine-tuning backbone (chỉ train head)",
    )
    return parser.parse_args()


# ─── PRINT COMPARISON TABLE ───────────────────────────────
def print_comparison_table(all_results: list):
    """
    In bảng so sánh kết quả các model sau khi train xong.

    Args:
        all_results: List các dict kết quả từ train_and_evaluate()
    """
    print(f"\n{'═'*75}")
    print(f"  KẾT QUẢ SO SÁNH — {len(all_results)} MODEL(S)")
    print(f"{'═'*75}")
    print(f"  {'Model':<15} {'Test Acc':>10} {'Paper Acc':>10} "
          f"{'Params':>12} {'Time':>8} {'Epochs':>7}")
    print(f"  {'─'*13} {'─'*10} {'─'*10} {'─'*12} {'─'*8} {'─'*7}")

    for r in all_results:
        name     = r["model_name"]
        key      = name.lower().replace(" ", "")
        paper    = PAPER_RESULTS.get(key, {})
        p_acc    = f"{paper.get('accuracy', 0)*100:.2f}%" if paper else "N/A"
        diff     = r["test_accuracy"] - paper.get("accuracy", 0)
        sign     = "+" if diff >= 0 else ""
        acc_str  = f"{r['test_accuracy']*100:.2f}%({sign}{diff*100:.2f}%)"

        print(f"  {name:<15} {acc_str:>18} {p_acc:>10} "
              f"  {r['total_params']:>10,} "
              f"  {r['training_time_s']:>6.1f}s "
              f"  {r['epochs_ran']:>5}")

    print(f"{'═'*75}")
    print("  * (+/-) so với kết quả paper")

    # Model tốt nhất
    best = max(all_results, key=lambda x: x["test_accuracy"])
    print(f"\n  🏆 Model tốt nhất: {best['model_name']} "
          f"({best['test_accuracy']*100:.2f}%)")


# ─── RUN SINGLE MODEL ────────────────────────────────────
def run_model(model_key: str,
              train_ds, val_ds, test_ds,
              class_weights: dict,
              epochs: int,
              learning_rate: float,
              finetune: bool = True) -> dict:
    """
    Build, train và evaluate một model.

    Args:
        model_key    : Key hợp lệ trong SUPPORTED_MODELS
        train_ds     : Training dataset
        val_ds       : Validation dataset
        test_ds      : Test dataset
        class_weights: Class weights từ Layer 1
        epochs       : Số epoch tối đa
        learning_rate: Learning rate ban đầu
        finetune     : Bật/tắt fine-tuning backbone

    Returns:
        dict: Kết quả từ train_and_evaluate()
    """
    model = build_model(model_key)
    result = train_and_evaluate(
        model         = model,
        train_ds      = train_ds,
        val_ds        = val_ds,
        test_ds       = test_ds,
        class_weights = class_weights,
        model_name    = model_key,
        epochs        = epochs,
        learning_rate = learning_rate,
        finetune      = finetune,
    )
    return result


# ─── MAIN ────────────────────────────────────────────────
def main():
    args = parse_args()

    print("╔══════════════════════════════════════════════════════════╗")
    print("║  PNEUMONIA DETECTION — 3-Layer Architecture              ║")
    print("║  Based on: MobileNetV2 + Model Callback paper            ║")
    print("╚══════════════════════════════════════════════════════════╝")

    # ── LAYER 1: Load dữ liệu ─────────────────────────────
    print("\n" + "─" * 55)
    print("  LAYER 1 — DATA LAYER")
    print("─" * 55)
    print_dataset_stats()

    train_ds, val_ds, test_ds, class_weights = load_datasets()


    # ── Xác định model(s) cần train ───────────────────────
    if args.all:
        models_to_run = SUPPORTED_MODELS  # Cả 3
    elif args.model:
        alias = args.model.lower().strip()
        if alias not in MODEL_ALIASES:
            valid = list(MODEL_ALIASES.keys())
            print(f"\n❌ Model '{args.model}' không hợp lệ.")
            print(f"   Hợp lệ: {valid}")
            sys.exit(1)
        models_to_run = [MODEL_ALIASES[alias]]
    else:
        models_to_run = ["mobilenetv2"]   # Mặc định

    print(f"\n  Model(s) sẽ train: "
          f"{[MODEL_DISPLAY_NAMES[m] for m in models_to_run]}")
    print(f"  Max epochs       : {args.epochs}")
    print(f"  Learning rate    : {args.lr}")
    print(f"  Fine-tuning      : {'ON' if not args.no_finetune else 'OFF'}")
    print(f"  Output dir       : {OUTPUTS_ROOT}/")

    # ── LAYER 2 + LAYER 3: Build, Train, Evaluate ─────────
    all_results = []
    for model_key in models_to_run:
        import tensorflow as tf
        tf.keras.backend.clear_session()  # Tránh tràn RAM GPU khi train liên tiếp
        
        try:
            result = run_model(
                model_key     = model_key,
                train_ds      = train_ds,
                val_ds        = val_ds,
                test_ds       = test_ds,
                class_weights = class_weights,
                epochs        = args.epochs,
                learning_rate = args.lr,
                finetune      = not args.no_finetune,
            )
            all_results.append(result)
        except Exception as e:
            print(f"\n❌ LỖI KHI CHẠY {model_key.upper()}: {e}")
            all_results.append({
                "model_name": model_key.upper(),
                "test_accuracy": 0.0,
                "epochs_ran": 0,
                "params": 0,
                "time": 0.0
            })

    # ── Kết quả tổng hợp ──────────────────────────────────
    print_comparison_table(all_results)

    print(f"\n✅ Pipeline hoàn thành!")
    print(f"   Kết quả lưu tại: {os.path.abspath(OUTPUTS_ROOT)}/")


if __name__ == "__main__":
    main()
