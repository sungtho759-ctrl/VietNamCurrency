# Nhận diện mệnh giá tiền Việt Nam bằng SIFT + RANSAC + màu HSV

Đồ án học phần Thị giác máy tính – Nhóm 06. Nhận diện **10 mệnh giá** tiền Việt Nam: 500, 1.000, 2.000, 5.000,
10.000, 20.000, 50.000, 100.000, 200.000 và 500.000 đồng, bằng hai phương pháp để so sánh:

- **Truyền thống – SIFT + RANSAC + màu HSV** (phương pháp chính): đối sánh đặc trưng SIFT giữa ảnh đầu vào và ảnh
  mẫu, kiểm chứng bằng homography (RANSAC), chọn ảnh mẫu có nhiều inlier nhất và kết hợp màu HSV khi SIFT chưa đủ bằng
  chứng. Mỗi mệnh giá có 2 ảnh mẫu; mô hình màu học từ tập train.
- **Học sâu – YOLO11n:** huấn luyện trên cùng tập train.

Bộ dữ liệu gốc là [Vietnamese Currency](https://universe.roboflow.com/money-wnra1/vietnamese-currency-lgi9i-2rgsg/dataset/1)
(tác giả: money, Roboflow Universe, phiên bản 1, giấy phép CC BY 4.0). Bộ này không có tờ 500 đồng; nhóm tự chụp thêm ảnh tờ 500 và dùng cho cả hai phương pháp (xem mục
**Ghi chú về dữ liệu**).

Hai phương pháp được so sánh cạnh nhau trên giao diện web **VND Vision AI**, và kết hợp với nhau (YOLO định vị, SIFT +
màu nhận diện) trong chế độ nhận diện thời gian thực từ webcam và trong mục **Kết hợp YOLO + SIFT** của giao diện web.

## Cấu trúc thư mục

```
VietNamCurrency/
├── README.md
├── requirements.txt, requirements_yolo.txt
├── web/                           # Trang web của web_app.py (index.html, style.css, app.js, logo.svg)
├── api/                           # Hàm Python trên Vercel: index.py (dùng lại web_app.py), requirements.txt
├── vercel.json, .vercelignore     # Cấu hình triển khai Vercel (docs/vercel.md)
├── docs/
│   ├── realtime.md                # Chi tiết thiết kế + nhật ký thử nghiệm nhận diện thời gian thực
│   └── vercel.md                  # Triển khai giao diện web lên Vercel
├── src/
│   ├── evaluate_sift.py           # Logic nhận diện (SIFT, RANSAC, kết hợp màu, nhiều tờ) + đánh giá trên tập có nhãn
│   ├── color_model.py             # Đặc trưng màu HSV và bộ phân loại màu
│   ├── recognize.py               # Nhận diện mệnh giá trong một ảnh (dòng lệnh)
│   ├── gui.py                     # Giao diện đồ họa (Tkinter)
│   ├── web_app.py                 # Giao diện web VND Vision AI (Flask): so sánh SIFT + màu và YOLO11n, mục kết hợp
│   ├── realtime.py                # Nhận diện thời gian thực từ webcam / video (SIFT, YOLO, kết hợp)
│   ├── build_templates.py         # Loại ảnh train gần trùng, tạo ảnh mẫu bổ sung + mô hình màu
│   ├── tune_thresholds.py         # Dò tham số trên tập valid
│   ├── evaluate_multi_note.py     # Đánh giá nhận diện nhiều tờ trong một ảnh
│   ├── evaluate_hybrid.py         # Đánh giá chế độ kết hợp YOLO định vị + SIFT + màu nhận diện
│   ├── check_leakage.py           # Tìm ảnh test gần trùng valid/train -> data/test_clean.json
│   ├── evaluate_clean.py          # Tính lại chỉ số trên phần test sạch -> results/clean_test/
│   ├── view_errors.py             # Xuất bảng ảnh các tờ bị nhận diện lỗi
│   ├── run_comparison.sh          # Chạy lại tuần tự mọi cấu hình so sánh (đo thời gian cùng điều kiện)
│   ├── demo_sift.py               # Minh họa: điểm khóa SIFT trên một ảnh mẫu
│   ├── demo_matching.py           # Minh họa: đối sánh một ảnh mẫu với ảnh thử (ratio test, RANSAC)
│   ├── yolo_prepare.py            # Đổi nhãn COCO sang YOLO, loại ảnh train gần trùng
│   ├── yolo_train.py              # Huấn luyện YOLO11n
│   ├── yolo_evaluate.py           # Đánh giá YOLO với cùng chỉ số như SIFT + màu
│   ├── yolo_onnx.py               # Chạy YOLO11n từ best.onnx bằng cv2.dnn (không cần PyTorch, dùng trên Vercel)
│   └── compare_boxes.py           # So sánh theo kích thước tờ, hình đối chiếu
├── colab_yolo/                    # Notebook huấn luyện YOLO trên Google Colab (dữ liệu: yolo_prepare.py --zip)
├── data/
│   ├── templates/                 # 20 ảnh mẫu gốc: <mệnh giá>_<số thứ tự>
│   ├── templates_train/           # Ảnh mẫu bổ sung cắt từ tập train (build_templates.py)
│   ├── color_model.npz            # Mô hình màu: histogram HSV của 1.474 tờ train, kể cả 75 tờ 500 (build_templates.py)
│   ├── test_clean.json            # Danh sách ảnh test không rò rỉ (check_leakage.py)
│   ├── test_images/               # Ảnh thử cho recognize.py và gui.py
│   └── dataset/                   # Bộ dữ liệu Roboflow (+ 114 ảnh tờ 500 tự chụp): train / valid / test
│                                  #   + _annotations.coco.json
└── results/
    ├── sift_test/                 # Cấu hình mặc định trên tập test (+ errors/: ảnh các tờ lỗi)
    ├── comparison/                # Các cấu hình so sánh: baseline, tuned_thresholds, margin_rule,
    │                              #   color_only, color_only_reject, train_templates_color
    ├── clean_test/                # Chỉ số trên phần test sạch (summary.md)
    ├── parameter_search/          # Kết quả dò tham số trên tập valid
    ├── multi_note_valid/, multi_note_test/   # Nhận diện nhiều tờ (+ examples/)
    ├── hybrid_valid*/, hybrid_test*/         # Chế độ kết hợp YOLO + SIFT + màu
    ├── yolo/
    │   ├── yolo11n/               # Lần huấn luyện 10 lớp: weights/best.pt, results.csv, biểu đồ trên valid
    │   ├── evaluation_test/       # Đánh giá trên test bằng cùng chỉ số với SIFT + màu (yolo_evaluate.py)
    │   └── val_test/              # Biểu đồ của Ultralytics (PR, F1, ma trận nhầm lẫn) trên test
    └── figures/                   # Hình minh họa (pipeline, đối sánh, giao diện, kiểm tra nhãn…)
```

Mỗi thư mục kết quả đánh giá gồm: `report_banknote.txt`, `report_image.txt` (chỉ số), `predictions_*.csv`
(dự đoán từng mẫu) và `confusion_*.png` (ma trận nhầm lẫn).

## Cài đặt

```
pip install -r requirements.txt
```

Cần Python 3.8+ và OpenCV ≥ 4.4 (đã có sẵn SIFT). `data/templates_train/` và `data/color_model.npz` đã có sẵn;
nếu xóa thì tạo lại bằng `python src/build_templates.py`.

## Sử dụng

Các lệnh chạy từ thư mục dự án (script tự xác định thư mục dự án nên chạy từ đâu cũng được):

```
python src/gui.py                            # giao diện Tkinter
python src/web_app.py                        # giao diện web tại http://localhost:5000
python src/realtime.py                       # nhận diện thời gian thực từ webcam
python src/recognize.py                      # nhận diện data/test_images/query.jpg
python src/recognize.py duong/dan/anh.jpg    # nhận diện ảnh bất kỳ
python src/evaluate_sift.py --split test     # đánh giá trên tập test -> results/sift_test/
python src/view_errors.py                    # bảng ảnh các tờ lỗi -> results/sift_test/errors/
python src/build_templates.py                # tạo lại ảnh mẫu train + mô hình màu
python src/tune_thresholds.py --split valid  # dò tham số trên tập valid -> results/parameter_search/
```

## Giao diện

```
python src/gui.py
```

- **Mở ảnh...** hoặc **Chụp từ webcam** để nạp ảnh (mặc định mở sẵn `data/test_images/query.jpg`).
- **Nhận diện toàn ảnh:** SIFT tự định vị tờ tiền và vẽ khung homography – dùng cho ảnh chỉ có một tờ.
- **Nhận diện vùng chọn:** kéo chuột khoanh vùng một tờ tiền rồi bấm nút – chính xác nhất (ứng với kịch bản
  "theo tờ tiền" khi đánh giá), dùng được cả với ảnh có nhiều tờ.
- **Nhận diện tất cả các tờ:** tự tìm từng tờ trong ảnh (lặp SIFT + RANSAC), vẽ khung, liệt kê và tính tổng tiền.
- Bảng kết quả hiển thị mệnh giá, số cặp điểm khớp (hoặc "theo màu"), thời gian và 3 mệnh giá xếp đầu theo màu.
- **Nhận diện thời gian thực (webcam):** mở cửa sổ của `src/realtime.py` (mục dưới).

### Giao diện web (VND Vision AI)

```
pip install -r requirements_yolo.txt     # gồm ultralytics và flask
python src/web_app.py                      # rồi mở http://localhost:5000
```

Cùng một ảnh được gửi song song tới hai phương pháp, kết quả hiện cạnh nhau để so sánh: **truyền thống** (SIFT +
RANSAC + màu HSV, tự tìm mọi tờ – như "Nhận diện tất cả các tờ" ở trên) và **học sâu** (YOLO11n, ngưỡng chọn trên
valid). Mỗi bên vẽ khung lên ảnh và ghi số tờ; thời gian xử lý hiện bằng hai thanh cùng thang đo. Bảng "Đối chiếu từng
tờ" ghép tờ của hai phương pháp theo vị trí (IoU ≥ 0,3): mỗi dòng có ảnh cắt, mệnh giá kèm số cặp điểm khớp / độ tin
cậy và kết luận khớp, khác mệnh giá hay chỉ một bên thấy. Trên máy tính (cửa sổ từ 1180 × 560 px) mọi nội dung nằm
trong một màn hình; hẹp hơn thì xếp dọc. Nút "Chạy thử ảnh mẫu" nhận diện ngay một ảnh có nhiều tờ.

- **Quét trực tiếp:** camera chạy trong trình duyệt, có khung căn chỉnh ở giữa. "Chụp & nhận diện" xử lý một khung hình;
  "Nhận diện liên tục" cho mỗi phương pháp lấy khung hình mới nhất ngay khi xong lần trước (YOLO cập nhật nhiều lần trong
  lúc SIFT xử lý một khung). "Chỉ xét vùng trong khung" cắt ảnh theo khung căn chỉnh trước khi gửi.
- **Tải ảnh lên:** kéo thả, chọn tệp hoặc dán (Ctrl+V); có sẵn các ảnh mẫu trong `data/test_images/`.
- **Video:** kéo thả hoặc chọn tệp video. Đang phát thì nhận diện liên tục trên khung hình mới nhất (như camera); tạm
  dừng, tua hoặc hết video thì nhận diện khung hình đang đứng. Video được phát trong trình duyệt và không tải lên máy chủ
  (chỉ gửi từng khung hình), nên phải là định dạng trình duyệt đọc được: MP4 (H.264) hoặc WebM. Tệp do
  `realtime.py --record` ghi (MPEG-4 Part 2) cần chuyển sang H.264 trước.
- **Mục "Kết hợp YOLO + SIFT"** (chọn ở đầu trang, tách khỏi phần so sánh; dùng chung ảnh / camera ở khung
  đầu vào, đổi mục thì ảnh đang có được nhận diện lại): YOLO11n định vị từng tờ, SIFT + màu nhận diện mệnh giá trên vùng
  cắt (`POST /api/hybrid`, cùng hàm `Recognizers.classify_crop` và cấu hình chế độ `hybrid` của `realtime.py`: vùng cắt
  ≤ 400 px, luật inlier riêng, cổng bằng chứng, CLAHE dự phòng). Mỗi tờ ghi rõ nguồn của mệnh giá: **SIFT + màu** (khung
  nét liền, kèm số cặp điểm khớp và nhãn YOLO để đối chiếu; nhãn YOLO khác được gạch chân) hoặc **"?"** khi SIFT + màu
  chưa kết luận (khung cam nét đứt). Nhãn YOLO chỉ được dùng cho khung chưa
  kết luận khi SIFT đã thấy hoa văn tờ tiền (ứng viên ≥ 8 cặp khớp, khung homography gần chữ nhật) nhưng chưa chắc mệnh
  giá (`YOLO_LABEL_MIN_PATTERN` trong `web_app.py`; tắt công tắc "Dùng nhãn YOLO…" thì luôn hiện "?"). YOLO không thấy
  tờ nào thì thử ảnh xoay 180°, rồi SIFT + màu trên toàn ảnh với cùng cổng bằng chứng. Thời gian được tách thành phần
  YOLO và phần SIFT + màu.
- **Vì sao không dùng nhãn YOLO vô điều kiện:** YOLO chỉ học ảnh có tờ tiền nên coi thẻ ATM, thẻ bảo hiểm y tế là tờ
  tiền, kể cả với độ tin cậy cao. Trên 246 biến thể của 6 ảnh thẻ (5 ảnh webcam trong `results/realtime/` và một khung
  hình từ giao diện web), luôn dùng nhãn YOLO báo 132 biến thể ra tiền (chỉ nhận khi YOLO tin cậy ≥ 0,8: vẫn 34); luật
  hiện tại: 0. Đổi lại, F1 trên bộ dữ liệu giảm vì các tờ nhỏ, mờ (SIFT không thấy hoa văn) hiện "?" thay vì lấy nhãn
  YOLO: valid 94,83% → 88,52%, test 95,51% → 87,14% (`python src/evaluate_web_hybrid.py` → `results/web_hybrid_test/`).
  Luật được chọn trên valid trong các luật không để lọt thẻ nào.
- Máy chủ chỉ nghe trên `127.0.0.1`; camera cần trang mở qua `http://localhost` (hoặc https). Ảnh lớn được thu về cạnh
  dài 800 px trước SIFT; ảnh ≤ 640 px được phóng to ×1,5 như khi đánh giá nhiều tờ.
- Tùy chọn: `--port 8000` đổi cổng. Dừng máy chủ bằng `Ctrl+C` trong terminal; nếu chạy bằng nút Run (Code Runner) của
  VS Code thì kết quả nằm ở bảng Output, nơi `Ctrl+C` không có tác dụng, dùng `Ctrl+Alt+M` (Stop Code Run).

### Triển khai trên Vercel

Giao diện web có thể đưa lên [Vercel](https://vercel.com) để mở từ điện thoại hay máy khác qua HTTPS: import kho GitHub
tại <https://vercel.com/new> (Framework Preset: `Other`) rồi bấm **Deploy**, hoặc dùng `vercel --prod` của Vercel CLI.
Cấu hình có sẵn trong `vercel.json`, `.vercelignore` và `api/`.

Vì gói hàm Python của Vercel giới hạn 250 MB, bản trên Vercel không dùng PyTorch: YOLO11n chạy từ
`results/yolo/yolo11n/weights/best.onnx` bằng `cv2.dnn` (`src/yolo_onnx.py`), cho kết quả trùng `best.pt` trên cả 234
ảnh thử (cùng khung, cùng mệnh giá), chậm hơn (~0,2–0,3 s/ảnh). Phương pháp truyền thống và mục kết hợp giữ nguyên. Ảnh được thu về cạnh
dài 1.600 px trong trình duyệt trước khi gửi (Vercel giới hạn thân yêu cầu 4,5 MB). Chi tiết, các bước kiểm tra và giới
hạn (khởi động lạnh, quét camera liên tục): [docs/vercel.md](docs/vercel.md).

## Nhận diện thời gian thực

```
python src/realtime.py                            # webcam 0; chế độ hybrid nếu đã cài ultralytics, ngược lại sift
python src/realtime.py --mode yolo --camera 1     # chọn chế độ / webcam
python src/realtime.py --source video.mp4 --save ket_qua.mp4   # chạy trên video, ghi video kết quả
```


| Chế độ (phím) | Cách làm | Số tờ | Tốc độ nhận diện (CPU i5-12450H) |
|---|---|---|---|
| `sift` (1) | SIFT + RANSAC + màu trên toàn khung hình (`classify_image`) | 1 | ~1,4 lần/s |
| `yolo` (2) | YOLO11n, ngưỡng 0,35, NMS không phân lớp (chọn trên valid) | nhiều | ~6–10 lần/s |
| **`hybrid`** (3, mặc định) | YOLO định vị từng tờ, SIFT + màu nhận diện vùng cắt; chưa kết luận thì hiện "?" (`--yolo-label`: dùng nhãn YOLO) | nhiều | ~2–4 lần/s |

**Vì sao mặc định là `hybrid`:** khi thử bằng webcam, YOLO nhận một tờ 100.000 đồng lúc thành 500.000, lúc thành 10.000
(đúng điểm yếu đã thấy trên tập test). `src/evaluate_hybrid.py` so sánh ba cách gán nhãn trên cùng khung YOLO, chỉ số
như mục nhận diện nhiều tờ (đúng vị trí IoU ≥ 0,5 và đúng mệnh giá); chế độ được chọn trên **valid**:

| Cách gán nhãn | F1 valid | F1 test | Ảnh đúng tổng tiền (test) | F1 tờ 100.000 (valid / test) | F1 tờ 500.000 (valid / test) | F1 tờ 500 (valid / test) |
|---|---|---|---|---|---|---|
| YOLO | 92,47% | 93,38% | 80,26% | 86,5% / 87,4% | 78,6% / 80,4% | 90,5% / 100% |
| **hybrid** (SIFT + màu, không kết luận thì giữ nhãn YOLO) | **94,46%** | **94,26%** | **82,89%** | 94,4% / 95,4% | 91,6% / 93,1% | 97,4% / 100% |
| hybrid chặt (không kết luận thì bỏ khung) | 91,30% | 91,40% | 75,44% | 98,5% / 98,1% | 98,3% / 97,8% | 100% / 100% |
| **hybrid, vùng cắt ≤ 400 px** (cỡ vùng cắt dùng trong `realtime.py`) | 94,46% | 94,26% | 82,89% | 94,0% / 95,4% | 91,1% / 93,1% | 97,4% / 100% |

(YOLO 10 lớp, ngưỡng 0,35 và NMS không phân lớp như khi chọn trên valid; toàn bộ 458 ảnh valid và 228 ảnh test có tờ
tiền, kể cả ảnh tờ 500. F1 theo mệnh giá tính trên các khung đúng vị trí. Chi tiết: `results/hybrid_valid*/`,
`results/hybrid_test*/`. Với mô hình 9 lớp trước khi thêm tờ 500, F1 valid / test là 90,82% / 90,63% cho YOLO và
93,27% / 92,79% cho hybrid.)
Hybrid chặt gần như không nhận sai mệnh giá nhưng bỏ khoảng 7–8% số tờ, nên F1 chung thấp hơn.

Các cơ chế chính (chi tiết, số liệu và nhật ký các lần thử webcam: [docs/realtime.md](docs/realtime.md)):

- **Ổn định khung:** nhận diện chạy ở luồng riêng trên khung hình mới nhất, kết quả được bám vết giữa các lần nhận
  diện (ghép khung theo IoU) nên khung không chớp tắt; ở chế độ `hybrid`, mỗi vòng chỉ chạy SIFT + màu cho tối đa một
  tờ (ưu tiên tờ mới / tờ đang "?").
- **Chặn vật không phải tiền** (thẻ ATM, thẻ bảo hiểm y tế…): chỉ báo mệnh giá khi có ứng viên SIFT cùng mệnh giá với
  khung homography lệch ≤ 45° so với hình chữ nhật và ≥ 8 cặp khớp (≥ 4 nếu YOLO cũng nói mệnh giá đó); không đạt thì
  hiện khung xám "?" và không cộng vào tổng tiền. 200 vùng cắt thẻ: không vùng nào bị báo ra tiền (trước: 39).
- **CLAHE dự phòng:** vùng cắt ra "?" thì trích SIFT lại sau khi tăng tương phản cục bộ (giúp nhận mặt sau tờ 20.000
  polymer bị bạc màu dưới đèn phòng).
- **Khung YOLO yếu:** khi YOLO không có khung nào ≥ 0,25 (hay gặp với tờ cầm tay trước webcam), thử SIFT + màu trên tối
  đa 2 khung tin cậy 0,10–0,25 (chỉ nhận khi ≥ 8 cặp khớp), rồi mới chạy SIFT trên toàn khung hình. Trên bản ghi webcam
  thêm 14 khung nhận đúng nhưng số khung sai tăng từ 2 lên 6; tắt bằng `YOLO_WEAK = YOLO_KEEP` trong `realtime.py`.
- **Khung hiển thị của SIFT** được cắt theo vùng chứa các điểm khớp (inlier) nên không còn bị homography kéo méo ra
  ngoài tờ tiền.
- **Luật khoảng cách theo inlier riêng:** khi so mệnh giá thắng với đối thủ, bỏ các điểm SIFT mà cả hai cùng khớp
  (chân dung, quốc huy, quốc hiệu chung của mọi tờ polymer).

Phím: `1`/`2`/`3` đổi chế độ, `Space` tạm dừng, `S` lưu ảnh vào `results/realtime/`, `Q` hoặc `Esc` thoát.
Tùy chọn hữu ích: `--record goc.mp4` ghi hình gốc từ webcam để chạy lại bằng `--source`; `--no-show --sync --log log.csv`
chạy không cần màn hình và ghi kết quả từng khung ra CSV; `--yolo-label` dùng nhãn YOLO khi SIFT + màu chưa kết luận.

**Lưu ý:** cấu hình của `realtime.py` (cổng bằng chứng, inlier riêng, CLAHE dự phòng, vùng cắt ≤ 400 px) khác cấu hình
mặc định dùng trong các bảng đánh giá bên dưới. Cổng bằng chứng làm F1 trên bộ dữ liệu giảm (hybrid chặt, có CLAHE dự
phòng: 88,36% valid / 86,92% test; tính bằng `python src/evaluate_hybrid.py --crop-max 400 --clahe-du-phong 2` sau
khi đã chạy `--crop-max 400` và `--crop-max 400 --clahe 2`) đổi lấy việc không báo sai mệnh giá cho vật không phải tiền.

## Cấu hình mặc định (SIFT + màu)

Chọn trên tập **valid** (accuracy cao nhất với precision ≥ 95%). Hằng số ở đầu `src/evaluate_sift.py`,
dùng chung cho `recognize.py` và `evaluate_sift.py`:

| Hằng số | Giá trị | Ý nghĩa |
|---|---|---|
| `RANSAC_THRESH` | 12 | Sai số chiếu lại tối đa (pixel) |
| `MIN_INLIERS` | 8 | Số inlier tối thiểu để SIFT kết luận |
| `MIN_RATIO` | 0 | Tỷ lệ inlier / cặp khớp tối thiểu |
| `MAX_AREA` | 10 | Diện tích khung homography tối đa / diện tích ảnh |
| `MIN_MARGIN` | 1,3 | Mệnh giá thắng phải có số inlier ≥ 1,3 lần mệnh giá khác, nếu không thì "không xác định" |
| `K_TRAIN` | 0 | Số ảnh mẫu train mỗi mệnh giá (không dùng) |
| `COLOR_VETO` | 0 | Phủ quyết theo màu (tắt) |
| `AGREE_MIN` | 5 | SIFT chưa đủ ngưỡng nhưng ứng viên tốt nhất có ≥ 5 inlier và trùng mệnh giá màu xếp đầu thì nhận |
| `COLOR_FALLBACK` | 0,8 | SIFT không kết luận, màu tách biệt rõ (khoảng cách lớp 1 / lớp 2 ≤ 0,8) thì lấy theo màu |

Mọi hằng số đều có tùy chọn dòng lệnh trong `evaluate_sift.py` (`--ransac`, `--min-inliers`, `--min-ratio`,
`--max-area`, `--margin`, `--k-train`, `--color-veto`, `--agree-min`, `--color-fallback`), cùng `--chi-mau r`
(chỉ dùng màu, trả lời khi d1/d2 ≤ r), `--out` (thư mục kết quả trong `results/`) và `--limit N`.

Chạy lại **tất cả** cấu hình so sánh, tuần tự trong cùng điều kiện để thời gian so sánh được (~45–60 phút):

```
bash src/run_comparison.sh
```

## Kết quả trên tập test

**Phạm vi:** kịch bản "theo tờ tiền" nhận diện trên vùng cắt theo khung bao **có sẵn trong nhãn** (đã biết vị trí
từng tờ). Kịch bản "theo ảnh" chỉ áp dụng cho ảnh có đúng một tờ. Việc tự phát hiện nhiều tờ trong ảnh được đánh
giá riêng ở mục **Nhận diện nhiều tờ** bên dưới.

**Chỉ số:** *Accuracy* tính "không xác định" là sai; *Tỷ lệ trả lời* = số mẫu có kết quả / tổng số mẫu;
*Accuracy trên mẫu có kết quả* = số mẫu đúng / số mẫu có kết quả (khác với precision của từng lớp).
Accuracy = Tỷ lệ trả lời × Accuracy trên mẫu có kết quả.

Mọi giá trị tham số được chọn trên tập valid. Lưu ý: phân tích lỗi của cấu hình ban đầu được làm trên tập test và đã
định hướng việc thiết kế các cải tiến, nên kết quả test sau cải tiến có thể lạc quan hơn một chút. Rò rỉ giữa valid
và test đã được kiểm tra và không làm kết quả lạc quan hơn, xem mục **Kiểm tra rò rỉ giữa valid và test** (kết quả valid của
cấu hình mặc định: 87,06%).

Các bảng dưới tính trên **219 ảnh test gốc** của bộ dữ liệu (558 tờ). 10 ảnh tờ 500 tự chụp được báo cáo riêng ở mục
**Tờ 500 đồng**; số liệu đầy đủ cả 229 ảnh nằm trong `results/sift_test/`. Dòng mặc định đã chạy lại với mô hình màu
10 lớp; các dòng còn lại là kết quả từ trước khi thêm tờ 500 (mô hình màu 9 lớp). Thêm lớp 500 chỉ làm đổi một dự
đoán trên 558 tờ gốc: một tờ 5.000 chuyển từ đúng sang "không xác định" (accuracy trước đó 87,46%).

**Theo tờ tiền** (558 tờ). Thời gian đo khi chạy tuần tự mọi cấu hình bằng `src/run_comparison.sh` trên Intel Core
i5-12450H, một tiến trình, không gồm thời gian đọc ảnh và nạp ảnh mẫu:

| Cấu hình | Accuracy | Tỷ lệ trả lời | Accuracy trên mẫu có kết quả | Macro-F1 | Sai mệnh giá | Thời gian / tờ |
|---|---|---|---|---|---|---|
| Ban đầu (SIFT, RANSAC 5 px) | 57,89% | 59,32% | 97,58% | 70,82% | 8 | 320 ms |
| Tinh chỉnh ngưỡng + nới diện tích (SIFT) | 73,48% | 77,06% | 95,35% | 81,65% | 20 | 246 ms |
| Thêm luật khoảng cách 1,1 (SIFT) | 69,89% | 71,51% | 97,74% | 79,99% | 9 | 436 ms |
| Chỉ màu, luôn trả lời | 90,68% | 100% | 90,68% | 90,66% | 52 | 1 ms |
| Chỉ màu, từ chối khi d1/d2 > 0,9 | 84,77% | 89,43% | 94,79% | 89,29% | 26 | 1 ms |
| **SIFT + màu (mặc định, RANSAC 12 px)** | **87,28%** | 89,96% | 97,01% | **91,67%** | 15 | 409 ms |
| SIFT + 8 ảnh mẫu train + màu | 86,56% | 88,53% | **97,77%** | 91,28% | 11 | 1.251 ms |

Chỉ màu, nếu luôn trả lời, có accuracy cao nhất nhưng nhận sai 52 tờ (gấp ~3,5 lần SIFT + màu). Ở cùng quy tắc chọn
ngưỡng trên valid (accuracy trên mẫu có kết quả ≥ 95%), chỉ màu (ngưỡng 0,9) thấp hơn SIFT + màu ở cả accuracy và
accuracy trên mẫu có kết quả. Chỉ màu cũng cần biết trước vùng tờ tiền nên không dùng được khi nhận diện trên toàn ảnh.

**Theo ảnh** (87 ảnh chỉ có một tờ, nhận diện trên toàn ảnh):

| Cấu hình | Accuracy | Tỷ lệ trả lời | Accuracy trên mẫu có kết quả | Sai mệnh giá |
|---|---|---|---|---|
| Ban đầu (SIFT) | 57,47% | 57,47% | 100% | 0 |
| Tinh chỉnh ngưỡng + nới diện tích (SIFT) | 82,76% | 89,66% | 92,31% | 6 |
| Thêm luật khoảng cách 1,1 (SIFT) | 79,31% | 85,06% | 93,24% | 5 |
| **SIFT + màu trong khung SIFT (mặc định)** | **88,51%** | 91,95% | 96,25% | 3 |
| SIFT + 8 ảnh mẫu train + màu | 74,71% | 74,71% | 100% | 0 |

**Tờ 500 đồng (SIFT + màu).** Hai ảnh mẫu (mặt trước và mặt sau) nằm trong `data/templates/`, mô hình màu học thêm 75
tờ 500 trong ảnh train tự chụp. Kết quả với cấu hình mặc định:

| Tập | Theo tờ tiền (vùng cắt) | Theo ảnh một tờ | Tự tìm mọi tờ (IoU ≥ 0,5) |
|---|---|---|---|
| Test (lượt 10, 10 tờ) | **10/10** đúng | **10/10** đúng | 8/10 đúng, 2 khung lệch vị trí; 10/10 ảnh đúng tổng tiền |
| Valid (lượt 2, 8; 19 tờ) | 17/19 đúng, 2 "không xác định" | 9/10 đúng, 1 "không xác định" | – |

Không có tờ nào bị nhận sai mệnh giá. `build_templates.py` cũng cắt được 6 ảnh mẫu tờ 500 từ ảnh train
(`data/templates_train/500_t*.jpg`), nhưng thêm chúng vào không cải thiện kết quả trên valid, nên cấu hình mặc định
vẫn chỉ dùng 2 ảnh mẫu như các mệnh giá khác. Chỉ có một tờ 500 thật được chụp, nên kết quả này chưa nói lên khả năng
nhận các tờ 500 khác.

## Nhận diện nhiều tờ trong một ảnh

`detect_all()` trong `src/evaluate_sift.py` lặp SIFT + RANSAC:

1. Đối sánh mọi điểm SIFT còn lại của ảnh với các ảnh mẫu, lấy giả thuyết homography mạnh nhất làm vị trí một tờ.
2. Quyết định mệnh giá bằng các ứng viên **ở cùng vị trí** (luật khoảng cách chỉ so với mệnh giá khớp vào cùng chỗ,
   không so với tờ khác trong ảnh) kết hợp màu trong khung của tờ đó.
3. Loại các điểm SIFT nằm trong khung vừa tìm, lặp lại đến khi giả thuyết mạnh nhất không còn đủ inlier.

Ảnh được phóng to ×1,5 trước khi trích SIFT (`MULTI_UPSCALE`) để tờ nhỏ có thêm điểm đặc trưng; mức này chọn trên
tập valid trong {1; 1,5; 2}. Đối sánh K láng giềng (K = 6) được tính một lần, các vòng sau chỉ lọc láng giềng còn
hoạt động.

```
python src/evaluate_multi_note.py --split valid --phong-to 1 1.5 2 --workers 10   # chọn mức phóng to
python src/evaluate_multi_note.py --split test --phong-to 1.5                     # đánh giá cuối -> results/multi_note_test/
```

Một khung dự đoán đúng vị trí khi khung bao của nó có IoU ≥ 0,5 với khung bao trong nhãn (ghép một–một).
**Kết quả trên tập test** (218 ảnh, 558 tờ; chạy tuần tự):

| Ảnh | Số ảnh / tờ | Recall (vị trí + mệnh giá) | Precision (vị trí + mệnh giá) | F1 | Ảnh đếm đúng số tờ | Ảnh đúng tổng tiền | Thời gian / ảnh |
|---|---|---|---|---|---|---|---|
| Tất cả | 218 / 558 | 62,37% | 92,80% | 74,60% | 59,17% | 55,50% | 2,0 s |
| Có 1 tờ | 87 / 87 | 71,26% | 80,52% | 75,61% | 83,91% | 75,86% | 2,8 s |
| Có nhiều tờ | 131 / 471 | 60,72% | 95,97% | 74,38% | 42,75% | 41,98% | 1,5 s |

Nhận xét: hệ thống hầu như **không nhận thừa** (precision ~96% ở ảnh nhiều tờ) mà chủ yếu **bỏ sót** tờ nhỏ, mờ
(cảnh chụp xa, mỗi tờ ~70 px) – ở ảnh nhiều tờ, số tờ dự đoán không bao giờ vượt số tờ thật. Thỉnh thoảng
homography suy biến cho khung méo dù mệnh giá đúng. Với ảnh chỉ có một tờ, chế độ "Nhận diện toàn ảnh"
(`classify_image`, 88,51%) vẫn tốt hơn vì không yêu cầu khung đúng vị trí và cho phép khung lớn hơn ảnh.
Hướng cải thiện: kiểm tra hình dạng khung (gần chữ nhật, đúng tỷ lệ tờ tiền), kết hợp tách vùng tờ tiền bằng xử lý
ảnh hoặc dùng bộ phát hiện học sâu (YOLO) để tìm vị trí rồi nhận diện từng vùng bằng SIFT + màu.

## So sánh với YOLO

Mô hình YOLO11n được huấn luyện trên cùng bộ dữ liệu để so sánh, thêm lớp tờ 500 đồng (10 lớp). Tập train được loại
ảnh gần trùng valid/test (cùng ngưỡng dHash 70 bit, còn 633/1.622 ảnh), mọi ngưỡng chọn trên tập valid, chỉ số tính
bằng cùng hàm với SIFT + màu. Huấn luyện trên GPU Tesla T4 (Google Colab), 60 epoch, 11,5 phút; đánh giá và đo thời
gian trên CPU i5-12450H.

```
pip install -r requirements_yolo.txt
python src/yolo_prepare.py --zip   # đổi nhãn COCO sang YOLO -> data/dataset_yolo/ (+ colab_yolo/dataset_yolo.zip)
python src/yolo_train.py           # huấn luyện -> results/yolo/yolo11n_xoay/ (nên dùng GPU, hoặc notebook colab_yolo/)
python src/yolo_evaluate.py        # đánh giá -> results/yolo/evaluation_test/
python src/compare_boxes.py        # recall theo kích thước tờ, hình đối chiếu
```

**Thử thêm phép xoay bội 90°** (`--xoay`, mặc định 0,5, trong `yolo_train.py` và notebook; kết quả ở `results/yolo/yolo11n_xoay/`,
`evaluation_test_xoay/`, so sánh bằng `python src/yolo_rotation_test.py`). F1 tự tìm mọi tờ: valid 92,47% → 92,12%; test (228 ảnh)
93,38% → 93,84%; test xoay 90° / 180° / 270°: 90,69 / 91,33 / 91,21% → 92,64 / 91,67 / 91,53%. Khoảng tin cậy 95% của các chênh lệch
test gốc và xoay 90° đều chứa 0, và F1 valid không cao hơn, nên mô hình chính vẫn là `yolo11n` (không có phép xoay; huấn luyện lại bằng
`--xoay 0 --ten yolo11n`). Mọi số liệu dưới đây là của `yolo11n`.

**Kết quả trên tập test** (219 ảnh gốc của bộ dữ liệu, giống các bảng SIFT + màu; 10 ảnh tờ 500 báo cáo riêng ở dưới):

| Kịch bản | SIFT + màu | YOLO11n |
|---|---|---|
| Tự tìm mọi tờ: F1 (vị trí + mệnh giá) | 74,60% | **93,35%** |
| Tự tìm mọi tờ: ảnh đúng tổng tiền | 55,50% | **79,82%** |
| Tự tìm mọi tờ: thời gian / ảnh | 2,0 s | **0,10 s** (8 luồng), 0,15 s (1 luồng) |
| Đã biết vị trí: accuracy (558 tờ) | 87,28% | **88,17%** (YOLO chạy trên ảnh đầy đủ) |
| Đã biết vị trí: Macro-F1 | **91,67%** | 90,76% |
| Ảnh một tờ, cùng quy tắc ngưỡng: accuracy (87 ảnh) | **88,51%** | 87,36% (89,66% nếu luôn trả lời, sai 9 tờ) |

Trên vùng cắt theo khung bao, YOLO chỉ đạt 61,11% khi luôn trả lời. YOLO kém ở tờ 100.000 và 500.000 đồng (F1 80,34% và
72,09% trên ảnh đầy đủ), SIFT + màu vẫn trên 90%. Với quy tắc ngưỡng theo ảnh, ngưỡng chọn trên valid cho YOLO trả lời
94,25% số ảnh nhưng chỉ đúng 92,68% số ảnh có trả lời (dưới mức 95% đạt được trên valid). Chi tiết:
`results/yolo/evaluation_test/`. Hình `results/figures/sift_vs_yolo.jpg` (`compare_boxes.py`) vẽ với mô hình 10 lớp
trên toàn bộ 228 ảnh test có tờ tiền (kể cả 10 ảnh tờ 500): F1 tự tìm mọi tờ 74,71% (SIFT + màu) so với 93,38% (YOLO).

**Tờ 500 đồng** (10 ảnh test, một lượt chụp trên nền không có trong train): YOLO nhận đúng cả 10 tờ (AP50 0,995; một
ảnh thừa một khung trùng). Mô hình 9 lớp trước đó nhận 7 tờ thành 200.000, 2 tờ thành 50.000 và bỏ sót 2 tờ. Chỉ có
một tờ 500 dùng cho cả train/valid/test, nên kết quả này chưa cho biết khả năng nhận các tờ 500 khác.

**Chỉ số phát hiện của Ultralytics** (mAP, IoU 0,5): valid 0,969 (biểu đồ trong `results/yolo/yolo11n/`, cũng là tập
dùng để chọn `best.pt` nên hơi lạc quan), **test 0,972**, mAP50-95 test 0,871 (`results/yolo/val_test/`, nên dùng hình
này khi báo cáo). AP50 trên test theo lớp: thấp nhất là 500.000 (0,911), 100.000 (0,935) và 10.000 (0,956) – đều là tiền
polymer, khớp với lỗi nhầm mặt trước 100.000 thành 500.000 khi thử webcam; các lớp khác ≥ 0,98. Đường PR có dạng bậc
thang và rơi thẳng xuống ở mép phải là bình thường: mỗi bậc là một dự đoán đúng/sai, chỗ rơi là recall cao nhất đạt
được; lớp 500 chỉ có 19 tờ trong valid nên bậc rất thô.

So với mô hình 9 lớp trước khi thêm tờ 500 (cùng 219 ảnh test): F1 tự tìm mọi tờ 90,63% → 93,35%, ảnh đúng tổng tiền
75,23% → 79,82%; trên phần test sạch F1 gần như không đổi (97,47% → 97,05%).

## Ghi chú về dữ liệu

- **Lỗi tên lớp:** trong `_annotations.coco.json`, `category_id` 1–9 thực chất ứng với tên mệnh giá **sắp theo thứ
  tự chuỗi** (1000, 10000, 100000, 2000, 20000, 200000, 5000, 50000, 500000). `src/evaluate_sift.py` đã tự sửa ánh
  xạ này; chương trình khác dùng bộ dữ liệu cũng cần sửa tương tự (xem `results/figures/label_check.jpg`).
- **Rò rỉ dữ liệu:** Roboflow chia ngẫu nhiên các khung hình liên tiếp và các bản sao, bản lật của cùng một ảnh (có sẵn
  trong dữ liệu; phiên bản này không áp dụng tăng cường khi xuất) vào cả ba tập. `build_templates.py` loại mọi ảnh train có mã dHash 256 bit cách ảnh valid/test bất kỳ ≤ 70 bit trước khi tạo ảnh
  mẫu và mô hình màu (còn 559/1.537 ảnh train). Rò rỉ giữa valid và test được kiểm tra riêng ở mục dưới.
- **Tờ 500 đồng:** bộ dữ liệu gốc không có tờ 500, nên nhóm tự chụp 114 ảnh **một tờ** trong 11
  lượt (mỗi lượt một nền / ánh sáng), một số ảnh chụp chung với tờ khác. Ảnh được thu về 640×640 như ảnh Roboflow, khung
  gán bằng CVAT (gợi ý từ mô hình cũ rồi sửa tay), lớp `500` có `category_id` 10. Chia **theo lượt chụp** để ảnh cùng
  lượt không nằm ở hai tập: train 85 ảnh (lượt 0, 1, 3, 4, 5, 6, 7, 9), valid 19 (lượt 2, 8), test 10 (lượt 10); lượt
  của từng ảnh ghi ở `extra.luot_chup`. Ảnh gốc độ phân giải đầy đủ để ở `data/raw_500/` (không đưa vào git).
- **Hạn chế:** mô hình màu học từ ảnh cùng bộ dữ liệu (cùng tờ tiền, nền, điều kiện chụp tương tự), nên với ảnh chụp
  ở môi trường khác hẳn (đèn vàng, cân bằng trắng lệch) màu có thể kém tin cậy hơn.

## Kiểm tra rò rỉ giữa valid và test

Việc loại ảnh gần trùng ở trên chỉ áp dụng cho tập train. Tập valid và test vẫn chứa nhiều khung hình liên tiếp của
cùng cảnh. Mọi ngưỡng (và trọng số `best.pt` của YOLO) đều được chọn trên valid, nên cần kiểm tra xem kết quả test có
bị thổi phồng hay không.

```
python src/check_leakage.py                                # -> data/test_clean.json
python src/evaluate_clean.py                               # -> results/clean_test/summary.md
python src/tune_thresholds.py --split valid --bo-trung-test   # dò lại tham số trên valid không trùng test (~17 phút)
```

Một ảnh test bị coi là **rò rỉ** khi cùng tên ảnh gốc (trường `extra.name` của Roboflow) với một ảnh valid/train, hoặc
mã dHash cách một ảnh valid (kể cả bản lật) ≤ 70 bit. Trùng tên không luôn là trùng ảnh: trong 18 ảnh test trùng tên với
ảnh train, 12 ảnh là cùng một ảnh hoặc bản lật, 6 ảnh là tờ tiền khác. Kết quả: **133/219 ảnh test rò rỉ**, chỉ **85 ảnh (237 tờ) sạch**;
theo chiều ngược lại, 209/439 ảnh valid gần trùng test. `evaluate_clean.py` lọc lại các file dự đoán có sẵn,
không chạy lại mô hình.

| Chỉ số (tập test) | Toàn bộ | Sạch | Rò rỉ |
|---|---|---|---|
| SIFT + màu, theo tờ tiền: accuracy | 87,28% | **96,62%** | 80,37% |
| SIFT + màu, ảnh một tờ: accuracy | 88,51% (87 ảnh) | **90,62%** (32 ảnh) | 87,27% (55 ảnh) |
| SIFT + màu, tự tìm mọi tờ: F1 | 74,60% | **83,10%** | 67,46% |
| YOLO11n, tự tìm mọi tờ: F1 | 93,35% | **97,05%** | 90,60% |

Kết luận:

1. **Rò rỉ không làm kết quả test lạc quan hơn.** Trên phần sạch, mọi phương pháp đều đạt kết quả cao hơn. Nhiều khả năng
   phần rò rỉ chứa phần lớn ảnh khó, ví dụ các chuỗi khung hình video (43/133 ảnh, so với 7/85 ở phần sạch) bị chia sang cả
   valid lẫn test.
2. **Việc chọn tham số không bị ảnh hưởng bởi rò rỉ.** Dò lại toàn bộ 2.592 bộ tham số chỉ trên 560 tờ valid không
   trùng test (`results/parameter_search/results_valid_no_test_dup.txt`) cho **đúng cấu hình mặc định** (RANSAC
   12 px, 8 inlier, khoảng cách 1,3, đồng thuận 5, dự phòng màu 0,8).
3. Phần sạch nhỏ (85 ảnh) và dễ hơn phần rò rỉ, nên không thay thế được kết quả trên toàn bộ tập test. Các bảng ở
   trên vẫn dùng toàn bộ test; bảng này chỉ dùng để kiểm chứng. Thứ tự giữa các phương pháp không đổi, trừ chỉ màu
   (luôn trả lời), vốn vượt nhẹ SIFT + màu trên phần sạch (97,05% so với 96,62%) nhưng nhận sai 7 tờ so với 1 tờ.
4. Chưa làm: chia lại valid/test theo nhóm cảnh và huấn luyện lại YOLO. Riêng YOLO, `best.pt` được chọn theo valid,
   nhưng YOLO cũng đạt kết quả cao hơn trên phần sạch, nên không có dấu hiệu bị thổi phồng.
