"""
╔══════════════════════════════════════════════════════════╗
║  SETUP DATA — Tải dataset tự động từ Kaggle             ║
║  Chỉ cần chạy MỘT LẦN trước khi train                  ║
╠══════════════════════════════════════════════════════════╣
║  Dataset: COVID-19 Radiography Database                  ║
║  Source : kaggle.com/tawsifurrahman/                     ║
║           covid19-radiography-database                   ║
║                                                          ║
║  Cách dùng:                                              ║
║    python setup_data.py                                  ║
║                                                          ║
║  Hoặc truyền credentials qua CLI:                        ║
║    python setup_data.py --username <u> --key <k>        ║
╚══════════════════════════════════════════════════════════╝
"""

import os
import sys
import json
import shutil
import random
import argparse
import subprocess
from pathlib import Path


# ─── CONFIG ──────────────────────────────────────────────
# Mặc định tải bộ Covid (có 3 lớp: Covid, Normal, Viral Pneumonia)
# Dùng --dataset pneumonia để tải bộ Pneumonia (có 2 lớp: Normal, Pneumonia)
KAGGLE_DATASET_COVID      = "tawsifurrahman/covid19-radiography-database"
KAGGLE_DATASET_PNEUMONIA  = "paultimothymooney/chest-xray-pneumonia"

DOWNLOAD_DIR    = "kaggle_raw"    # Thư mục tạm chứa file tải về
OUTPUT_TRAIN    = "data/train"
OUTPUT_TEST     = "data/test"

# Số ảnh mỗi lớp (None = dùng toàn bộ, chia 80/20)
N_TRAIN = None
N_TEST  = None

# Map tên thư mục Kaggle → tên lớp trong project (Mặc định cho COVID dataset)
CLASS_MAP = {
    "COVID"           : "Covid",
    "Normal"          : "Normal",
    "Viral Pneumonia" : "Viral Pneumonia",
}

# Map cho PNEUMONIA dataset
CLASS_MAP_PNEUMONIA = {
    "NORMAL"    : "Normal",
    "PNEUMONIA" : "Pneumonia",
}

SEED = 42


# ─── HELPERS ─────────────────────────────────────────────
def install_kaggle():
    """Cài kaggle nếu chưa có."""
    try:
        import kaggle  # noqa
        print("✅ kaggle đã được cài đặt.")
    except ImportError:
        print("📦 Đang cài đặt kaggle...")
        subprocess.check_call([sys.executable, "-m", "pip", "install", "kaggle", "-q"])
        print("✅ kaggle đã cài xong.")


def setup_credentials(username: str, key: str):
    """
    Lưu Kaggle credentials vào đúng vị trí.

    Windows : C:\\Users\\<user>\\.kaggle\\kaggle.json
    Linux   : ~/.kaggle/kaggle.json
    """
    if sys.platform == "win32":
        kaggle_dir = Path(os.environ["USERPROFILE"]) / ".kaggle"
    else:
        kaggle_dir = Path.home() / ".kaggle"

    kaggle_dir.mkdir(exist_ok=True)
    kaggle_json = kaggle_dir / "kaggle.json"

    with open(kaggle_json, "w") as f:
        json.dump({"username": username, "key": key}, f)

    # Đặt permission (quan trọng trên Linux/Mac)
    if sys.platform != "win32":
        os.chmod(kaggle_json, 0o600)

    print(f"✅ Credentials lưu tại: {kaggle_json}")


def read_existing_credentials():  # -> Optional[Tuple[str, str]]
    """Đọc credentials từ file kaggle.json nếu đã tồn tại."""
    if sys.platform == "win32":
        kaggle_json = Path(os.environ["USERPROFILE"]) / ".kaggle" / "kaggle.json"
    else:
        kaggle_json = Path.home() / ".kaggle" / "kaggle.json"

    if kaggle_json.exists():
        with open(kaggle_json) as f:
            data = json.load(f)
        return data.get("username"), data.get("key")
    return None


# ─── DOWNLOAD ────────────────────────────────────────────
def _find_kaggle_exe():  # -> Optional[str]
    """Tim duong dan toi kaggle.exe (ho tro Microsoft Store Python)."""
    import glob as _glob
    import shutil as _shutil
    # 1. Thu trong PATH truoc
    found = _shutil.which("kaggle")
    if found:
        return found
        
    # 2. Thu trong thu muc Scripts cua sys.executable
    scripts_dir = os.path.join(os.path.dirname(sys.executable), "Scripts")
    kaggle_in_scripts = os.path.join(scripts_dir, "kaggle.exe")
    if os.path.exists(kaggle_in_scripts):
        return kaggle_in_scripts
        
    # 3. Tim trong LocalCache (Microsoft Store Python)
    local_cache = os.path.join(os.environ.get("LOCALAPPDATA", ""), "Packages")
    matches = _glob.glob(os.path.join(
        local_cache,
        "PythonSoftwareFoundation.Python.3*",
        "LocalCache", "local-packages", "Python3*",
        "Scripts", "kaggle.exe"
    ))
    return matches[0] if matches else None


def download_dataset(dataset_name: str):
    """Tai dataset bang kaggle.exe."""
    print(f"\nDang tai: {dataset_name}")
    print(f"   Luu vao: '{DOWNLOAD_DIR}/'")
    print("   (Co the mat vai phut tuy toc do mang...)\n")

    os.makedirs(DOWNLOAD_DIR, exist_ok=True)

    kaggle_exe = _find_kaggle_exe()
    if kaggle_exe is None:
        raise RuntimeError(
            "Khong tim thay kaggle.exe!\n"
            "Hay chay: pip install kaggle\n"
            "Sau do them Scripts/ vao PATH va thu lai."
        )

    print(f"   Dung: {kaggle_exe}\n")
    result = subprocess.run([
        kaggle_exe, "datasets", "download",
        "-d", dataset_name,
        "-p", DOWNLOAD_DIR,
        "--unzip",
    ], check=False)

    if result.returncode != 0:
        raise RuntimeError(
            "Tai Kaggle that bai!\n"
            "Kiem tra username, API key va ten dataset."
        )
    print("\nTai xong!")


def find_dataset_root(download_dir: str) -> Path:
    """
    Tự động tìm thư mục gốc của dataset sau khi giải nén.
    Tìm thư mục chứa ít nhất 2 trong số CLASS_MAP keys.
    """
    base = Path(download_dir)
    # Thêm NORMAL và PNEUMONIA vào candidate để tìm chest-xray-pneumonia
    candidates = list(base.rglob("COVID")) + list(base.rglob("Normal")) + list(base.rglob("NORMAL")) + list(base.rglob("PNEUMONIA"))

    if not candidates:
        raise FileNotFoundError(
            f"Không tìm thấy thư mục dataset trong '{download_dir}'.\n"
            f"Hãy kiểm tra lại: kaggle dataset có đúng không?"
        )

    # Lấy parent của thư mục tìm thấy
    dataset_root = candidates[0].parent
    print(f"   Dataset root: {dataset_root}")
    return dataset_root


# ─── ORGANIZE DATA ────────────────────────────────────────
def count_images(folder: Path) -> int:
    """Đếm tổng số ảnh trong thư mục (bao gồm subfolders)."""
    exts = {".png", ".jpg", ".jpeg"}
    return sum(1 for f in folder.rglob("*") if f.suffix.lower() in exts)


def get_image_files(class_folder: Path) -> list:
    """Lấy danh sách file ảnh trong một thư mục lớp."""
    exts = {".png", ".jpg", ".jpeg"}
    imgs = [
        f for f in class_folder.iterdir()
        if f.is_file() and f.suffix.lower() in exts
    ]
    return sorted(imgs)


def organize_dataset(dataset_root: Path, use_class_map_direct: bool = False):
    """
    To chuc lai dataset thanh cau truc train/test.

    Args:
        dataset_root       : Thu muc goc chua cac lop
        use_class_map_direct: True neu ten thu muc = ten lop (khong can map)
    """
    random.seed(SEED)

    print(f"\nTo chuc dataset...")
    print(f"   Source : {dataset_root}")
    print(f"   Output : {OUTPUT_TRAIN}/ va {OUTPUT_TEST}/\n")

    # Tao thu muc dau ra
    for split in [OUTPUT_TRAIN, OUTPUT_TEST]:
        for dst_cls in CLASS_MAP.values():
            os.makedirs(os.path.join(split, dst_cls), exist_ok=True)

    stats = {}

    # Chon mapping
    mapping = {v: v for v in CLASS_MAP.values()} if use_class_map_direct else CLASS_MAP

    for src_name, dst_name in mapping.items():
        src_dir = dataset_root / src_name
        if not src_dir.exists():
            if not use_class_map_direct:
                for candidate in dataset_root.iterdir():
                    if src_name.lower() in candidate.name.lower():
                        src_dir = candidate
                        break

        if not src_dir.exists():
            print(f"   SKIP: khong tim thay lop '{src_name}'")
            continue

        # Tim anh
        images_subdir = src_dir / "images"
        search_dir = images_subdir if images_subdir.exists() else src_dir
        imgs = get_image_files(search_dir)

        if not imgs:
            print(f"   SKIP: khong co anh trong '{search_dir}'")
            continue

        random.shuffle(imgs)
        total = len(imgs)

        if N_TRAIN is not None and N_TEST is not None:
            n_train = min(N_TRAIN, total)
            n_test  = min(N_TEST,  total - n_train)
        else:
            n_train = int(total * 0.8)
            n_test  = total - n_train

        train_imgs = imgs[:n_train]
        test_imgs  = imgs[n_train:n_train + n_test]

        for img in train_imgs:
            shutil.copy2(img, os.path.join(OUTPUT_TRAIN, dst_name, img.name))
        for img in test_imgs:
            shutil.copy2(img, os.path.join(OUTPUT_TEST, dst_name, img.name))

        stats[dst_name] = {"train": n_train, "test": n_test, "total": total}
        print(f"   {dst_name:<20} total={total:>5}  "
              f"train={n_train:>5}  test={n_test:>5}")

    return stats


def print_final_stats(stats: dict):
    """In bảng tổng kết sau khi tổ chức xong."""
    print(f"\n{'─'*55}")
    print(f"  KẾT QUẢ PHÂN CHIA DATASET")
    print(f"{'─'*55}")
    print(f"  {'Lớp':<22} {'Train':>7} {'Test':>7} {'Tổng':>7}")
    print(f"  {'─'*20} {'─'*7} {'─'*7} {'─'*7}")

    total_train = total_test = 0
    for cls, s in stats.items():
        print(f"  {cls:<22} {s['train']:>7} {s['test']:>7} {s['total']:>7}")
        total_train += s["train"]
        total_test  += s["test"]

    print(f"  {'─'*20} {'─'*7} {'─'*7} {'─'*7}")
    print(f"  {'TOTAL':<22} {total_train:>7} {total_test:>7} "
          f"{total_train+total_test:>7}")
    print(f"{'─'*55}")
    print(f"\n  ✅ data/train/  → {total_train} ảnh")
    print(f"  ✅ data/test/   → {total_test} ảnh")


# ─── CLEANUP ─────────────────────────────────────────────
def cleanup_raw(keep_raw: bool = False):
    """Xóa thư mục tạm sau khi copy xong."""
    if not keep_raw and os.path.exists(DOWNLOAD_DIR):
        shutil.rmtree(DOWNLOAD_DIR)
        print(f"\n🗑️  Đã xóa thư mục tạm '{DOWNLOAD_DIR}/'")
    elif keep_raw:
        print(f"\n📁 Giữ lại thư mục tạm '{DOWNLOAD_DIR}/'")


# ─── RE-SPLIT FROM EXISTING DATA ────────────────────────
def resplit_from_existing():
    """
    Phan chia lai tu data/ hien co (khong can tai lai).
    Gop toan bo anh tu train/ va test/ hien tai,
    sau do chia lai theo N_TRAIN va N_TEST moi.
    """
    random.seed(SEED)
    print("\nPhan chia lai tu data/ hien co...")

    # Thu muc tam de gop anh
    MERGE_DIR = "data_merge_tmp"
    for dst_cls in CLASS_MAP.values():
        os.makedirs(os.path.join(MERGE_DIR, dst_cls), exist_ok=True)

    # Gop tat ca anh tu train/ va test/ hien tai
    for dst_cls in CLASS_MAP.values():
        for split in [OUTPUT_TRAIN, OUTPUT_TEST]:
            src = os.path.join(split, dst_cls)
            if not os.path.exists(src):
                continue
            for f in os.listdir(src):
                if os.path.splitext(f)[1].lower() in {".png",".jpg",".jpeg"}:
                    dst_path = os.path.join(MERGE_DIR, dst_cls, f)
                    if not os.path.exists(dst_path):
                        shutil.copy2(os.path.join(src, f), dst_path)

    # Xoa train/ va test/ cu
    for split in [OUTPUT_TRAIN, OUTPUT_TEST]:
        if os.path.exists(split):
            shutil.rmtree(split)

    # Tao lai tu merged pool
    merge_root = Path(MERGE_DIR)
    stats = organize_dataset(merge_root, use_class_map_direct=True)

    # Don dep thu muc tam
    shutil.rmtree(MERGE_DIR)
    return stats


# ─── MAIN ────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(
        description="Tải và tổ chức COVID-19 Radiography Dataset từ Kaggle"
    )
    parser.add_argument("--username", type=str, default=None,
                        help="Kaggle username")
    parser.add_argument("--key",      type=str, default=None,
                        help="Kaggle API key")
    parser.add_argument("--keep-raw", action="store_true",
                        help="Giữ lại thư mục tải về sau khi tổ chức")
    parser.add_argument("--skip-download", action="store_true",
                        help="Bỏ qua bước tải (dùng nếu đã tải rồi)")
    parser.add_argument("--dataset", type=str, choices=["covid", "pneumonia"], default="covid",
                        help="Chọn dataset: covid (3 lớp, mặc định) hoặc pneumonia (2 lớp)")
    args = parser.parse_args()

    if sys.platform == "win32":
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    global CLASS_MAP
    if args.dataset == "pneumonia":
        dataset_to_download = KAGGLE_DATASET_PNEUMONIA
        CLASS_MAP = CLASS_MAP_PNEUMONIA
        print("🔧 Cấu hình: Sử dụng dataset PNEUMONIA (2 lớp)")
    else:
        dataset_to_download = KAGGLE_DATASET_COVID
        print("🔧 Cấu hình: Sử dụng dataset COVID-19 (3 lớp)")

    print("=" * 58)
    print("  SETUP DATA -- COVID-19 Radiography Dataset")
    print("=" * 58)

    # Step 1: Cài kaggle
    install_kaggle()

    # Step 2: Credentials
    if not args.skip_download:
        if args.username and args.key:
            setup_credentials(args.username, args.key)
        else:
            creds = read_existing_credentials()
            if creds:
                print(f"✅ Dùng credentials có sẵn (user: {creds[0]})")
            else:
                print("\n❌ Chưa có Kaggle credentials!")
                print("   Cách 1: python setup_data.py --username <u> --key <k>")
                print("   Cách 2: Đặt file kaggle.json vào:")
                if sys.platform == "win32":
                    print(f"     C:\\Users\\{os.environ.get('USERNAME', '<user>')}\\")
                    print(f"     .kaggle\\kaggle.json")
                else:
                    print(f"     ~/.kaggle/kaggle.json")
                print("\n   Lấy API key tại: https://www.kaggle.com/settings → API")
                sys.exit(1)

        # Step 3: Download
        download_dataset(dataset_to_download)

    # Step 4 & 5: Tim root va to chuc
    if args.skip_download:
        # Re-split tu data/ hien co
        stats = resplit_from_existing()
    else:
        dataset_root = find_dataset_root(DOWNLOAD_DIR)
        stats = organize_dataset(dataset_root)

    # Step 6: In thong ke
    print_final_stats(stats)

    # Step 7: Don dep (chi khi download that su)
    if not args.skip_download:
        cleanup_raw(keep_raw=args.keep_raw)

    print("\nDataset san sang! Chay tiep:")
    print("   python main.py")


if __name__ == "__main__":
    main()
