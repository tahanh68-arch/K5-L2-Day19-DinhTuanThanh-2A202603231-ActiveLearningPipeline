# Báo cáo Day 19 · Active learning

Bài lab được thực hiện với hỗ trợ của Codex trong gán nhãn, rà soát ảnh, chạy pipeline và phân tích. Các phép đo dưới đây được sinh bằng công cụ gốc trong repo. Huấn luyện chạy trên GPU tại máy; notebook Colab được giữ để có thể chạy lại. Chi tiết môi trường và quyết định gán nhãn nằm trong [hướng dẫn chạy lại](docs/RUN_LOCAL.md).

## 1. Dữ liệu

- **Weight khởi tạo:** `yolo26n.pt` pretrained COCO. Baseline và cả ba lượt train dùng cùng checkpoint. Mỗi vòng khởi tạo lại từ COCO, học trên toàn bộ nhãn tích lũy; không tiếp tục từ weight vòng trước.
- **Dữ liệu gốc:** 288 ảnh 480 × 300, gồm 258 ảnh pool từ bảy recording và 30 ảnh test từ R04, R05, R06, mỗi recording test có 10 ảnh. Đã đối chiếu SHA-256 của đủ 288 ảnh với `tools/frame_hashes.json`, không có ảnh sai mã băm.
- **Bộ test:** 30/30 ảnh đã duyệt, 94 box: `car` 78, `truck` 8, `pedestrian` 8. Ba ảnh test không có vật đạt tiêu chí là `d19_068`, `d19_139`, `d19_267`; vẫn giữ và duyệt các ảnh này trong phép đo.
- **Khóa test:** nhãn test được khóa trước khi chạy baseline và huấn luyện. SHA-256 của `labels/test.xml` là `9f40f374b4b54e26ba16de4d09bbeab7847837b6cab71597e6c5764919a911b4`. Giữ nguyên nhãn test trong mọi phase. Bản nộp được gộp vào một commit `completed`; lịch sử nộp không giữ các commit phase riêng.
- **Chọn 20 ảnh vòng 0:** dùng `al.py init --seed 42`. R01, R02, R03, R07, R08, R09 mỗi recording có 3 ảnh; R10 có 2 ảnh. Cách chọn này tạo độ phủ nhiều đoạn ghi, ánh sáng và bối cảnh, đồng thời lọc khoảng cách dưới 3 giây trong cùng recording. Giữ nguyên danh sách do công cụ gợi ý.
- **Quy ước khi gán nhãn:** box ôm phần nhìn thấy, cao ít nhất 16 px; pickup thông thường thuộc `car`; xe tải, van giao hàng thân kín thuộc `truck`. Không gán bus, rơ-moóc, phản chiếu và người đang đi xe đạp. `d19_037`, `d19_220` chỉ gán pickup, bỏ rơ-moóc; `d19_007`, `d19_047` bỏ khung rơ-moóc che xe kéo; `d19_137` bỏ rơ-moóc biển mũi tên công trường. `d19_266` gán riêng người đang cúi cạnh xe. Không kéo rộng box để vượt ngưỡng kích thước.

| Lô nhãn | Ảnh đã duyệt | car | truck | pedestrian | Tổng box |
|---|---:|---:|---:|---:|---:|
| test | 30 | 78 | 8 | 8 | 94 |
| round0 | 20 | 29 | 4 | 5 | 38 |
| round1 | 15 | 58 | 5 | 3 | 66 |
| round2 | 15 | 36 | 3 | 6 | 45 |
| Train tích lũy cuối | 50 | 123 | 12 | 14 | 149 |

## 2. Kết quả từng phase

Bảng lấy từ [results/summary.md](results/summary.md), được sinh bằng `python tools/al.py summary`.

| Model | Ảnh train | mAP50 | Precision | Recall | F1 | AP50 car | AP50 truck | AP50 pedestrian |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| baseline | 0 | 0.701 | 0.786 | 0.819 | 0.802 | 0.873 | 0.337 | 0.893 |
| round0 | 20 | 0.762 | 0.882 | 0.713 | 0.788 | 0.896 | 0.596 | 0.795 |
| round1 | 35 | 0.818 | 0.849 | 0.840 | 0.845 | 0.933 | 0.656 | 0.865 |
| round2 | 50 | 0.817 | 0.860 | 0.851 | 0.856 | 0.936 | 0.665 | 0.850 |

Cấu hình giữ nguyên: 50 epoch, imgsz 640, batch 8, freeze 23, AdamW, lr0 0,001, seed train 19. Phiên bản thực chạy là Ultralytics 8.4.215 và PyTorch 2.14.1+cu126, GPU RTX 4050 Laptop. `models/final.pt` sao chép checkpoint epoch cuối của **round2**, đúng vòng cuối đã hoàn thành.

AP50 ghép dự đoán và nhãn cùng lớp tại IoU ≥ 0,5, tính cả dự đoán có confidence thấp được thu ở ngưỡng 0,001. Precision, Recall và F1 dùng confidence ≥ 0,25. mAP50 trung bình theo ba lớp có nhãn test, vì vậy không đồng nhất với độ chính xác của riêng lớp xe con. Log validation nội bộ của Ultralytics dùng ảnh train; số liệu test trong bảng được công cụ lab tính riêng sau train.

## 3. Từng vòng active learning

| Vòng | Ảnh đã duyệt / ảnh được chọn | Giữ / chỉnh / đổi lớp / thêm / xóa | Ảnh bất định tiêu biểu và nhận xét |
|---|---:|---|---|
| round1 | 15 / 15 | 57 / 4 / 0 / 5 / 3 | `d19_177`: điểm 0,9294, nhiều xe đỗ nhỏ và gần nhau. `d19_025`: điểm 0,8853, pickup che sedan và xe tải phía sau; phải sửa box gộp, thêm pickup bị sót. |
| round2 | 15 / 15 | 40 / 0 / 1 / 4 / 2 | `d19_012`: điểm 0,7810, bóng cây và chói sáng; xóa box trên trụ cứu hỏa. `d19_117`: điểm 0,7549, nhiều xe ở giao lộ; thêm sedan bị sót. `d19_008`: đổi van giao hàng từ car sang truck, thêm người bị che cạnh SUV. |

Điểm và danh sách chọn được lấy từ `results/round0/scores.csv` và `results/round1/scores.csv`; thống kê sửa nhãn lấy từ `labels/round1.edits.json`, `labels/round2.edits.json`. Dùng đủ, nguyên danh sách model chọn, không thay bằng ảnh dễ hơn. Cả hai vòng đều hoàn thành hết ảnh.

Điểm box là `1 − |2c − 1|`; điểm ảnh cộng ba box bất định nhất và chia ba. Ảnh không có box ở ngưỡng chấm điểm 0,05 nhận 0,5; tối đa hai ảnh dạng này được chọn mỗi vòng. Round2 có `d19_048`, `d19_061` không có pre-label; sau khi quan sát, không có vật đủ tiêu chí nên vẫn duyệt với 0 box. Bộ lọc khoảng cách thời gian và ảnh gần trùng được giữ nguyên. Điểm này là heuristic từ confidence, chưa phải phép đo bất định đã được hiệu chuẩn.

## 4. Phân tích

**So với baseline COCO:** mAP50 cuối tăng từ 0,700816 lên 0,816812, tương đương **11,60 điểm phần trăm**. AP50 `car` tăng 6,25 điểm phần trăm; `truck` tăng 32,79 điểm phần trăm; `pedestrian` giảm 4,24 điểm phần trăm. Lớp cải thiện nhiều nhất là `truck`, nhưng AP50 cuối của lớp này vẫn thấp nhất, 0,665. Phân biệt pickup, van và xe chuyên dụng theo quy ước của lab còn khó, trong khi tập train chỉ có 12 box truck.

**Thêm dữ liệu không bảo đảm mọi chỉ số cùng tăng:** round0 tăng mAP50 nhưng F1 giảm từ 0,802 xuống 0,788 vì recall ở ngưỡng 0,25 giảm. Round2 giảm mAP50 khoảng 0,11 điểm phần trăm so với round1, chủ yếu do AP50 pedestrian giảm từ 0,864583 xuống 0,850275; AP50 car và truck vẫn tăng nhẹ. Đồng thời F1 tăng từ 0,844920 lên 0,855615. Điều này phù hợp với việc AP xét thứ hạng dự đoán ở nhiều confidence, còn F1 chỉ xét một ngưỡng. Không chọn lại model theo điểm test.

Ở round2, ngưỡng 0,25 cho tổng **TP = 80, FP = 13, FN = 14**. Theo lớp: car có 71 TP, 10 FP, 7 FN; truck có 4 TP, 2 FP, 4 FN; pedestrian có 5 TP, 1 FP, 3 FN. AP50 truck tăng so với baseline nhưng recall truck ở ngưỡng này giảm từ 0,625 xuống 0,5; không thể diễn giải riêng AP tăng thành phát hiện được nhiều truck hơn tại mọi ngưỡng.

**Ví dụ lỗi trên model cuối:**

- **Bỏ sót `d19_266.jpg`:** người đang cúi cạnh cốp xe, box test `(276, 144, 299, 191)`, không có dự đoán pedestrian đủ ngưỡng ghép IoU 0,5. Giả thuyết là tư thế cúi, che khuất và màu quần áo lẫn với thân xe làm model khó nhận người. Một xe bị che ở `(236, 149, 263, 177)` cũng bị sót trong ảnh này.
- **Nhận nhầm `d19_267.jpg`:** model tạo box truck `(384.4, 150.6, 452.7, 211.7)`, confidence 0,4338, trên nhóm thùng rác ven đường. Ảnh này không có vật đạt tiêu chí trong nhãn test. Giả thuyết là các khối tối dạng hộp cùng phối cảnh ven đường giống phần sau xe tải; tập train ít ví dụ âm tương tự.
- **Sai lớp `d19_070.jpg`:** xe utility có nhãn truck `(325, 127, 480, 195)` bị dự đoán car với confidence 0,4541 và box gần khớp. Sai lớp gây một FN truck và một FP car, dù model đã định vị được vật.

Các tọa độ dự đoán ở trên lấy từ [test_predictions.csv](results/round2/test_predictions.csv). Ảnh minh họa dùng nhãn test màu xanh và dự đoán màu đỏ:

![Ví dụ bỏ sót và nhận nhầm trên round2](results/error_examples.jpg)

**Ảnh model chọn so với vòng 0:** round0 được phân bố khá đều qua bảy recording. Round1 tập trung R07 với 6/15 ảnh và có nhiều xe đỗ, xe che nhau, giao lộ và rơ-moóc gây nhầm. Round2 tập trung R03 với 5 ảnh, R08 với 4 ảnh; có cả cảnh chói sáng và hai ảnh không có box. Các mẫu này bổ sung lỗi cụ thể của model, nhưng phân bố chọn đã kém đều hơn vòng 0. Chưa có đối chứng chọn ngẫu nhiên ở cùng ngân sách, nên chưa thể kết luận phần cải thiện là do chiến lược active learning tốt hơn random sampling.

## 5. Giới hạn

Chỉ có 30 ảnh test từ ba recording, còn nhiều ảnh trong cùng đoạn có bối cảnh tương tự. Có 78 car nhưng chỉ 8 truck và 8 pedestrian; một trường hợp đổi đúng/sai đã làm recall của lớp hiếm thay đổi 12,5 điểm phần trăm. Chưa có nhiều seed, khoảng tin cậy hoặc test ở địa điểm khác, nên không suy rộng các chênh lệch nhỏ thành cải thiện chắc chắn trên giao thông thực tế.

Nhãn được tạo và rà bằng quan sát với hỗ trợ AI, chưa có vòng kiểm độc lập bởi người gán nhãn thứ hai. Vật nhỏ sát ngưỡng 16 px, xe bị che và ranh giới car/truck có thể còn sai khác. Kết quả cần được hiểu là đánh giá theo bộ nhãn đã chốt này. Nếu rà lại nhãn sau khi đã thấy điểm, phải coi đó là bộ test phiên bản mới và đo lại toàn bộ phase; không thay test âm thầm.

Dừng sau **round2** vì đã hoàn thành hai vòng active learning bắt buộc và 50 ảnh train. Giữ `selections/round3.txt`, `prelabels/round3.xml` do round2 sinh để có thể làm phần tự chọn; chưa train round3. Model cuối lấy round2 theo trình tự hoàn thành.

Nếu có thêm hai giờ: ưu tiên kiểm nhãn độc lập, rà vật nhỏ và các trường hợp car/truck khó; tiếp theo soát vòng3 để bổ sung xe tải, người bị che và ví dụ âm như thùng rác. Để kiểm chứng lợi ích của chọn mẫu, cần thêm đối chứng chọn ngẫu nhiên cùng số ảnh và nhiều seed, dùng tập validation riêng cho lựa chọn cấu hình và một bộ test mới độc lập cho đánh giá cuối.
