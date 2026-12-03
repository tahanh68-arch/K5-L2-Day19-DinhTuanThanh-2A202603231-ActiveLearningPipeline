# Chạy lại bài lab trên Windows

Bài làm được tạo với hỗ trợ của Codex: quan sát ảnh để tạo nhãn test và round0, rà nhãn model ở các vòng sau, chạy công cụ gốc và tổng hợp báo cáo. Các số liệu trong `results/` phải được sinh bằng công cụ, không sửa tay. Nhãn vẫn có thể có sai số quan sát, nhất là vật nhỏ và bị che.

## Môi trường

Lượt chạy dùng Python 3.13, Ultralytics 8.4.215, PyTorch 2.14.1+cu126, torchvision 0.29.1+cu126 và NVIDIA RTX 4050 Laptop 6 GB. Môi trường riêng ở `.venv/` không được commit. Python mặc định của máy là 3.15; dùng đúng executable của môi trường riêng.

Ví dụ tạo môi trường trên máy có Python 3.13:

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch==2.14.1 torchvision==0.29.1 --index-url https://download.pytorch.org/whl/cu126
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

## Huấn luyện và kiểm tra

```powershell
$env:PYTHONIOENCODING = 'utf-8'
$env:YOLO_CONFIG_DIR = Join-Path (Get-Location) 'out/yolo-config'
.\.venv\Scripts\python.exe tools/train.py round0 --weights yolo26n.pt
.\.venv\Scripts\python.exe tools/al.py unpack out/round0_results.zip --round round0
```

Trong lượt làm bài, checkpoint COCO có sẵn trên máy được sao chép vào `out/weights/yolo26n.pt`; mọi vòng dùng cùng tệp này. Có thể thay đối số weight bên trên bằng đường dẫn đó nếu tệp còn tồn tại. Không dùng `models/final.pt` làm weight khởi tạo khi chạy lại phép so sánh.

Tiếp tục soát và import nhãn của danh sách vòng kế tiếp trước khi chạy `train.py round1`, rồi `round2`. Mỗi vòng train lại từ COCO trên toàn bộ nhãn tích lũy. Giữ cấu hình gốc: 50 epoch, imgsz 640, batch 8, freeze 23, seed train 19; không chọn cấu hình theo điểm test. Công cụ lấy checkpoint epoch cuối (`last.pt`).

```powershell
.\.venv\Scripts\python.exe tools/al.py summary
Copy-Item results/round2/model.pt models/final.pt
.\.venv\Scripts\python.exe tools/al.py check
```

`out/` chứa trang gán nhãn, ảnh rà soát, log, dataset YOLO và ZIP kết quả để kiểm tra tại máy. Thư mục này bị Git bỏ qua. Các nhãn XML, thống kê chỉnh sửa, danh sách chọn và kết quả đánh giá nằm trong các thư mục được theo dõi của repo.

## Quyết định gán nhãn

- Test được quan sát và khóa trước baseline bằng `labels/test.sha256`; không thay nhãn sau khi xem kết quả.
- Round0 dùng seed 42 của công cụ gốc, 20 ảnh phân bố qua bảy recording, lọc khoảng cách ít nhất 3 giây.
- Gán pickup thông thường là `car`; van thùng kín và xe chuyên dụng là `truck`. Bỏ bus, rơ-moóc, người đang đi xe đạp, bóng và phản chiếu.
- `d19_007` và `d19_047`: bỏ khung rơ-moóc phía trước; không suy đoán phần xe kéo bị che. `d19_137`: bỏ rơ-moóc biển mũi tên công trường.
- `d19_037`, `d19_220`: chỉ gán pickup, không gán rơ-moóc kéo phía sau. `d19_266`: gán từng người có thân và chiều cao đạt ngưỡng, kể cả đang cúi cạnh xe.
- Ảnh chỉ có vật thấp hơn 16 px vẫn có nhãn rỗng và được duyệt. Không phóng đại box để đạt ngưỡng.
