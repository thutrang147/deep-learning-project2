from pathlib import Path
from urllib.request import urlretrieve
from zipfile import ZipFile
import gzip
import shutil

DATA_DIR = Path("data/raw/task2")

# link tải dataset từ UCI
URL = (
    "https://archive.ics.uci.edu/static/public/492/"
    "metro%2Binterstate%2Btraffic%2Bvolume.zip"
)

# lưu gói zip trên máy
zip_path = DATA_DIR / "traffic_dataset.zip"

# lưu csv sau khi giải nén
csv_path = DATA_DIR / "Metro_Interstate_Traffic_Volume.csv"

print("Đang tải dataset...")
# tải dataset từ url
urlretrieve(URL, zip_path)
print("Đã tải xong.")

with ZipFile(zip_path, "r") as archive:
    with archive.open("Metro_Interstate_Traffic_Volume.csv.gz") as compressed_file:
        with gzip.open(compressed_file, "rb") as csv_data:  # đọc và ghi dữ liệu dạng byte
            with open(csv_path, "wb") as output_file:
                shutil.copyfileobj(csv_data, output_file)   # chuyển dữ liệu đã giải nén sang file đích

print("Đã lưu CSV tại:", csv_path)
print("Dung lượng CSV:", csv_path.stat().st_size, "bytes")


