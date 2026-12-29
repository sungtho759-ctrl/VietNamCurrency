"""Huấn luyện YOLO phát hiện và phân loại mệnh giá tiền (cần chạy yolo_prepare.py trước).

Chạy:  python src/yolo_train.py --epochs 60
Kết quả: results/yolo/<--ten>/weights/best.pt (mô hình tốt nhất theo tập valid) và các biểu đồ huấn luyện.

Tăng cường dữ liệu: mặc định của Ultralytics + xoay bội 90° (tang_cuong_xoay). Không dùng tham số degrees vì nhãn chỉ có
khung thẳng trục: xoay góc bất kỳ làm khung của tờ đang nghiêng phình ra, còn xoay bội 90° giữ khung khít như cũ.
Mô hình trong results/yolo/yolo11n/ được huấn luyện trước khi có phép xoay (tương đương --xoay 0).
"""
import argparse
import sys

import torch
from ultralytics import YOLO

from evaluate_sift import ROOT

sys.stdout.reconfigure(encoding="utf-8")


def tang_cuong_xoay(p):
    """Phép xoay 0/90/180/270° (chọn đều) với xác suất p, tức ảnh thật sự bị xoay với xác suất 0,75p.

    Truyền danh sách riêng sẽ thay các phép Albumentations mặc định của Ultralytics nên liệt kê lại chúng ở đây.
    """
    import albumentations as A  # Ultralytics lặng lẽ bỏ qua khi thiếu gói này, nên import để báo lỗi ngay

    return [A.RandomRotate90(p=p), A.Blur(p=0.01), A.MedianBlur(p=0.01), A.ToGray(p=0.01), A.CLAHE(p=0.01)]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mo-hinh", default="yolo11n.pt", help="Trọng số khởi tạo (học chuyển giao từ COCO)")
    parser.add_argument("--du-lieu", default="dataset_yolo", help="Thư mục dữ liệu trong data/")
    parser.add_argument("--ten", default="yolo11n_xoay",
                        help="Tên lần chạy trong results/yolo/ (yolo11n là mô hình web đang dùng, đừng ghi đè)")
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--patience", type=int, default=15, help="Dừng sớm sau số epoch không cải thiện trên valid")
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--threads", type=int, default=8, help="Số luồng CPU")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--xoay", type=float, default=0.5, help="Xác suất áp dụng phép xoay bội 90° (0 = tắt)")
    args = parser.parse_args()

    torch.set_num_threads(args.threads)
    model = YOLO(args.mo_hinh)
    model.train(data=str(ROOT / "data" / args.du_lieu / "currency.yaml"), epochs=args.epochs, patience=args.patience,
                batch=args.batch, imgsz=args.imgsz, device=args.device, seed=0, deterministic=True, workers=2,
                cache="ram", project=str(ROOT / "results" / "yolo"), name=args.ten, exist_ok=True, plots=True,
                augmentations=tang_cuong_xoay(args.xoay) if args.xoay > 0 else None)


if __name__ == "__main__":
    main()
