# Day 19 · Active learning: tự xây model phát hiện xe và người

Kết quả bài làm: [báo cáo](REPORT.md), [bảng so sánh](results/summary.md), [model cuối](models/final.pt) và [hướng dẫn chạy trên máy](docs/RUN_LOCAL.md).

**K5 L2 · Bài cá nhân · 240 phút · 100 điểm**

Bạn sẽ gán nhãn một bộ test cố định, chọn ảnh và huấn luyện YOLO26. Sau vòng đầu, model chọn những ảnh mà nó dự đoán kém chắc chắn để bạn kiểm và sửa nhãn. Cuối bài, bạn so sánh các vòng trên cùng bộ test.

```text
Chốt test → chọn và gán 20 ảnh → train, đo và chọn ảnh cho vòng sau
                                   ↑                         ↓
                             train và đo ← kiểm, sửa nhãn model gợi ý
```

## Cần có

- Git 2.28 trở lên để dùng `git init -b main`, Python 3.10 trở lên và một trình duyệt. Các lệnh `tools/al.py` trên laptop chỉ dùng thư viện chuẩn của Python.
- Tài khoản GitHub và Google Colab. Trong Colab, dùng runtime GPU (chẳng hạn T4 nếu có).

Mở Terminal trên macOS/Linux hoặc PowerShell trên Windows. Kiểm tra `git --version` và `python3 --version`. Trên Windows, dùng `py --version` và thay `python3` ở đầu mỗi lệnh bằng `py`. Nếu máy Windows dùng lệnh `python`, kiểm tra bằng `python --version` và dùng `python` cho các lệnh bên dưới.

Các lệnh import và unpack giả định trình duyệt lưu tệp trong `~/Downloads/`. Nếu tệp nằm ở nơi khác hoặc trình duyệt đổi tên khi tải lại, điền đường dẫn và tên tệp thực tế. Đặt đường dẫn trong dấu nháy nếu có khoảng trắng.

Xem [checkpoint và đầu ra từng bước](CHECKPOINTS.md), [quy tắc bài cá nhân](RULES.md) và [rubric 100 điểm](RUBRIC.md).

## Bước 0 · Tạo repo của bạn (20 phút)

1. Trên GitHub, tạo một repo **private** rỗng theo [mẫu tên repo K5 L2](SUBMISSION.md#tên-repo). Khi tạo, bỏ chọn các tùy chọn khởi tạo README, .gitignore và giấy phép.
2. Tải **kit Day 19** do lớp phát qua kênh chính thức. Giải nén ZIP vào thư mục riêng và mở terminal ở thư mục chứa README. Chạy lệnh kiểm tra sau và xác nhận phần trợ giúp hiện các lệnh `init`, `batch`, `import`, `unpack`, `summary` và `check`. Dùng kit ZIP để bắt đầu lịch sử Git của riêng bạn.

```bash
python3 tools/al.py --help
```

3. Khởi tạo Git. Thay các giá trị mẫu bằng bí danh, email noreply và URL repo của bạn. Lấy email noreply tại GitHub → **Settings → Emails**. Kiểm tra `git var GIT_AUTHOR_IDENT` hiện đúng bí danh và email noreply trước khi commit.

```bash
git init -b main
git config user.name "BI_DANH"
git config user.email "ID+TEN_TAI_KHOAN@users.noreply.github.com"
git var GIT_AUTHOR_IDENT
```

Sau khi xác nhận danh tính commit, thay URL mẫu rồi chạy các lệnh sau.

```bash
git add -A
git commit -m "Kit Day 19"
git remote add origin https://github.com/TEN_TAI_KHOAN/TEN_REPO.git
git push -u origin main
```

4. Đọc [hướng dẫn gán nhãn](docs/GUIDELINE.md) trước khi mở editor.

## Bước 1 · Gán và chốt bộ test (45 phút)

Gán từ đầu 30 ảnh trong `data/test/images/`. Mở `out/label/test.html` sau khi chạy lệnh dưới đây. Kiểm ảnh theo hướng dẫn, đánh dấu **Đã duyệt** cho từng ảnh và bấm **Tải XML**.

```bash
python3 tools/al.py batch test
```

Ảnh riêng lẻ có thể không có vật nào đạt tiêu chí. Cả bộ test phải có ít nhất một box hợp lệ. Import và commit test trước khi chạy baseline hoặc train. Giữ nguyên bản test đã chốt khi so sánh các vòng.

```bash
python3 tools/al.py import test ~/Downloads/test.xml
git add labels/test.xml labels/test.sha256
git commit -m "Chot bo test"
git push
```

## Bước 2 · Chọn và gán vòng 0 (30 phút)

Tạo danh sách 20 ảnh bằng lệnh sau. Bạn có thể thay seed `42`.

```bash
python3 tools/al.py init --seed 42
```

Nếu muốn chọn ảnh khác, sửa `selections/round0.txt` trước khi tạo trang gán nhãn. Giữ đúng 20 ID ảnh khác nhau trong `data/pool/images/`. Hai ảnh từ cùng một đoạn ghi phải cách nhau ít nhất ba giây. Ghi lý do chọn vào báo cáo.

Tạo trang gán nhãn sau khi đã lưu danh sách. Nếu đổi danh sách lần nữa, chạy lại lệnh này và mở trang HTML mới.

```bash
python3 tools/al.py batch round0
```

Mở `out/label/round0.html`, gán từ đầu, đánh dấu **Đã duyệt** và tải XML. Import nhãn rồi push để đưa kết quả lên Colab ở bước tiếp theo.

```bash
python3 tools/al.py import round0 ~/Downloads/round0.xml
git add selections/round0.txt labels/round0.xml
git commit -m "Nhan vong 0"
git push
```

## Bước 3 · Chạy baseline và train vòng 0 trên Colab (10 phút)

1. Vào Colab → **File → Upload notebook** và chọn `notebooks/Day19_ActiveLearning.ipynb`. Chọn runtime GPU.
2. **Đưa dữ liệu vào Colab.** Với repo private, chọn **Code → Download ZIP** trên GitHub sau khi push. Giữ `REPO_ZIP = "upload"` rồi chọn ZIP mới tải ở ô lấy nguồn. Dùng ZIP mới sau mỗi lần push. Với repo public đã được Key Coach chấp thuận, đặt `REPO_ZIP = ""`, điền `REPO_URL` và push trước mỗi vòng.
3. Đặt `ROUND = "round0"`. Dùng cùng `WEIGHTS` trong các vòng so sánh. Chạy các ô lần lượt và chờ dòng **Đã hoàn tất**.
4. **Đưa kết quả về laptop.** Tải `round0_results.zip` ở ô cuối của Colab. Trong terminal ở thư mục repo trên laptop, chạy lệnh sau.

```bash
python3 tools/al.py unpack ~/Downloads/round0_results.zip --round round0
```

Kiểm tra `results/baseline/metrics.json` và `results/round0/metrics.json`. Notebook đo baseline YOLO26 với trọng số COCO trước khi train trên nhãn của bạn. Kết quả train gồm danh sách ảnh và nhãn gợi ý cho vòng 1, lần lượt ở `selections/round1.txt` và `prelabels/round1.xml`.

## Bước 4 · Hai vòng active learning (2 × 35 phút)

### Vòng 1

Tạo trang `out/label/round1.html`. Soát, sửa nhãn model gợi ý theo [hướng dẫn gán nhãn](docs/GUIDELINE.md), đánh dấu **Đã duyệt** và tải XML.

```bash
python3 tools/al.py batch round1
```

```bash
python3 tools/al.py import round1 ~/Downloads/round1.xml
git add labels/round1.xml labels/round1.edits.json selections prelabels results
git commit -m "Nhan vong 1"
git push
```

Với repo private, tải ZIP mới của repo như ở bước 3. Đặt `ROUND = "round1"`, chạy các ô theo thứ tự, tải `round1_results.zip` và nhập kết quả vào repo trên laptop.

```bash
python3 tools/al.py unpack ~/Downloads/round1_results.zip --round round1
```

### Vòng 2

Dùng danh sách và nhãn gợi ý do vòng 1 sinh ra. Mở `out/label/round2.html`, soát nhãn, đánh dấu **Đã duyệt** và tải XML.

```bash
python3 tools/al.py batch round2
```

```bash
python3 tools/al.py import round2 ~/Downloads/round2.xml
git add labels/round2.xml labels/round2.edits.json selections prelabels results
git commit -m "Nhan vong 2"
git push
```

Với repo private, tải ZIP mới của repo. Đặt `ROUND = "round2"`, chạy các ô theo thứ tự, tải `round2_results.zip` và nhập kết quả.

```bash
python3 tools/al.py unpack ~/Downloads/round2_results.zip --round round2
```

Một ảnh được chọn có thể mở ra với 0 box gợi ý. Vẽ các box cần thiết rồi đánh dấu **Đã duyệt**. Nếu ảnh không có vật đạt tiêu chí, đánh dấu **Đã duyệt** với 0 box.

Model chọn tối đa 15 ảnh mỗi vòng và có thể chọn ít hơn sau khi lọc. Kiểm số ảnh đã duyệt so với danh sách `selections/roundN.txt` của vòng đó. Nếu đã duyệt hết danh sách model chọn, vòng gán nhãn đã đủ dù có dưới 15 ảnh. Nếu bạn chưa duyệt hết hoặc model không chọn được thêm ảnh, xem [cách lưu phần đã làm](SUBMISSION.md#nộp-phần-đã-hoàn-thành).

**Vòng 3 tự chọn.** Nếu còn giờ và model có chọn thêm ảnh, lặp lại từ `batch round3` đến `unpack ... --round round3`. Rubric giữ nguyên 100 điểm.

Cấu hình các vòng so sánh dùng 50 epoch, kích thước ảnh 640 và `freeze=23` (train đầu phát hiện). Nếu muốn thử cấu hình khác để học thêm, giữ kết quả thí nghiệm riêng và tránh dùng điểm test để chọn cấu hình.

### Model chọn ảnh thế nào

- Độ bất định của một box là `1 − |2c − 1|`, cao nhất khi độ tin cậy `c = 0,5`.
- Với ảnh có box, cộng điểm của tối đa ba box bất định nhất rồi chia cho ba. Ảnh không có box nhận điểm 0,5. Model chọn tối đa hai ảnh như vậy mỗi vòng.
- Model loại ảnh cách ảnh đã chọn dưới ba giây trong cùng đoạn ghi và ảnh gần như trùng hình. Xem cột `selected_for` trong `results/roundN/scores.csv` để biết ảnh nào được chọn cho vòng kế tiếp.

## Bước 5 · Báo cáo và nộp (30 phút)

1. Tạo bảng để điền [REPORT.md](REPORT.md). Điền theo số liệu thực tế, kể cả khi điểm vòng sau giảm.

```bash
python3 tools/al.py summary
```

2. Chép model từ **vòng cuối đã train và nhập kết quả** thành `models/final.pt`. Ví dụ, nếu vòng cuối là `round2`, dùng lệnh tương ứng với hệ điều hành.

**macOS/Linux**

```bash
cp results/round2/model.pt models/final.pt
```

**Windows PowerShell**

```powershell
Copy-Item results/round2/model.pt models/final.pt
```

3. Chạy kiểm tra, xem lại các tệp sẽ commit và push. Nếu còn thiếu tệp bắt buộc, xem [cách nộp phần đã làm](SUBMISSION.md#nộp-phần-đã-hoàn-thành).

```bash
python3 tools/al.py check
```

```bash
git status --short
git add -A
git commit -m "Nop bai Day 19"
git push
```

4. Nộp URL repo trên LMS theo [hướng dẫn nộp bài](SUBMISSION.md).

## Sự cố thường gặp

| Hiện tượng | Cách xử lý |
|---|---|
| Colab báo thiếu tệp trong `labels/`, `selections/` hoặc `prelabels/` | Kiểm tra đã commit và push các tệp cần thiết. Với repo private, tải lại **Code → Download ZIP** từ repo của bạn và chọn ZIP mới. Chạy lại từ ô lấy dữ liệu. |
| `test.xml đã bị sửa sau khi chốt` | Khôi phục cả `labels/test.xml` và `labels/test.sha256` từ commit chốt test. Thay `MA_COMMIT_CHOT_TEST` bằng mã commit thật rồi chạy `git restore --source=MA_COMMIT_CHOT_TEST -- labels/test.xml labels/test.sha256`. |
| ZIP hoặc kết quả báo nhãn train đã thay đổi, hoặc thiếu mã băm nhãn train | Push nhãn hiện tại và dùng kit mới chạy lại từ vòng có nhãn đã sửa hoặc được báo lỗi. Sau mỗi lượt train, tải và unpack ZIP mới. Kiểm tra lại danh sách ảnh vòng kế tiếp trước khi mở trang gán nhãn. |
| Colab hết lượt GPU | Dùng GPU lớp cung cấp nếu có. Trên máy đã có PyTorch, Pillow và Ultralytics tương thích với notebook, có thể chạy `python3 tools/train.py roundN --weights yolo26n.pt`, thay vòng và weight cho đúng. Kết quả ZIP nằm trong `out/`. |
| Không kịp gán hết một vòng train | Dùng `--partial` khi import và ghi số ảnh đã gán. [Hướng dẫn nộp phần đã hoàn thành](SUBMISSION.md#nộp-phần-đã-hoàn-thành) |

## Góp ý bài lab (30 giây)

Chọn **L2 · Day19** và để trống **Track**. Nếu form chưa có mục này, báo Coach.

[Mở form góp ý bài lab](https://docs.google.com/forms/d/e/1FAIpQLSd8Mh7YkGEn-hnaePgbli4KqJ8-rkzCrFOIjr3YyCcrDs1UHA/viewform?usp=publish-editor)
