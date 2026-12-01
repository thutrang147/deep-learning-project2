from pathlib import Path

from huggingface_hub import snapshot_download

DATA_DIR = Path("data/raw/task3")

# tải các file trong repo Hugging Face
snapshot_download(
    repo_id="EZCon/taiwan-license-plate-recognition",
    repo_type="dataset",    # đây là repo dữ liệu
    local_dir=DATA_DIR, # mục lưu
    allow_patterns=["data/*", "README.md"], # chỉ lấy dữ liệu trong data/ và README
)

print("Đã tải dataset tại:", DATA_DIR.resolve())