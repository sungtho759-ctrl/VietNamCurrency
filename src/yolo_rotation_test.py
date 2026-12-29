"""So sánh mô hình YOLO chính (yolo11n) và mô hình có phép xoay bội 90° (yolo11n_xoay) trên ảnh test xoay 0/90/180/270°.

Mỗi mô hình dùng ngưỡng tin cậy và kiểu NMS của riêng nó, đã chọn trên valid bởi yolo_evaluate.py (cần chạy trước cho cả
hai: mặc định, và --trong-so results/yolo/yolo11n_xoay/weights/best.pt --ra evaluation_test_xoay). Khoảng tin cậy 95% của
chênh lệch F1 tính bằng bootstrap theo ảnh; nó chưa tính dao động giữa các lần huấn luyện.

Chạy:  python src/yolo_rotation_test.py      # khoảng 2 phút trên CPU
Kết quả: results/yolo/evaluation_test_xoay/rotation.json
"""
import json
from multiprocessing import Pool

import cv2
import numpy as np
import torch
from ultralytics import YOLO

from evaluate_multi_note import match
from evaluate_sift import ROOT, load_split
from yolo_evaluate import chi_so, du_doan, nhom_theo_anh

YOLO_DIR = ROOT / "results" / "yolo"
MO_HINH = {"yolo11n": "evaluation_test", "yolo11n_xoay": "evaluation_test_xoay"}


def xoay_khung(bbox, rong, cao, k):
    """Khung [x, y, w, h] sau khi xoay ảnh k lần 90° ngược chiều kim đồng hồ (như np.rot90)."""
    x, y, w, h = bbox
    for _ in range(k):
        x, y, w, h = y, rong - x - w, h, w
        rong, cao = cao, rong
    return [x, y, w, h]


def chay(ten):
    """Trả về (chỉ số theo góc, mảng [góc, ảnh, (đúng, số khung, số tờ)])."""
    torch.set_num_threads(4)
    chon = json.loads((YOLO_DIR / MO_HINH[ten] / "results.json").read_text(encoding="utf-8"))["chon_tren_valid"]["nhieu_to"]
    model = YOLO(str(YOLO_DIR / ten / "weights" / "best.pt"))
    split_dir, cat, images, anns = load_split("test")
    per = nhom_theo_anh(anns)
    gts, preds = [[] for _ in range(4)], [[] for _ in range(4)]
    for iid in sorted(per):
        img = cv2.imread(str(split_dir / images[iid]["file_name"]))
        cao, rong = img.shape[:2]
        for k in range(4):
            gts[k].append([(cat[a["category_id"]], xoay_khung(a["bbox"], rong, cao, k)) for a in per[iid]])
            preds[k].append(du_doan(model, np.ascontiguousarray(np.rot90(img, k)), chon["agnostic"], chon["conf"]))
    dem = np.array([[[sum(p[i][0] == g[j][0] for i, j in match(p, g, 0.5)), len(p), len(g)]
                     for p, g in zip(preds[k], gts[k])] for k in range(4)])
    return {"conf": chon["conf"], **{str(90 * k): chi_so(preds[k], gts[k])["tat_ca"] for k in range(4)}}, dem


def f1(dem):
    """dem: [..., (đúng, số khung, số tờ)] -> F1 (%)."""
    return 200 * dem[..., 0] / (dem[..., 1] + dem[..., 2])


def main():
    with Pool(2) as pool:
        (cu, dem_cu), (moi, dem_moi) = pool.map(chay, list(MO_HINH))
    n = dem_cu.shape[1]
    lay = np.random.default_rng(0).integers(0, n, (5000, n))
    chenh = {}
    for ten, goc in (("0", [0]), ("90", [1]), ("180", [2]), ("270", [3]), ("90+180+270", [1, 2, 3])):
        a, b = dem_cu[goc].sum(0), dem_moi[goc].sum(0)
        ktc = np.percentile(f1(b[lay].sum(1)) - f1(a[lay].sum(1)), [2.5, 97.5])
        chenh[ten] = {"f1_cu": f1(a.sum(0)), "f1_moi": f1(b.sum(0)), "ktc95_chenh": ktc.tolist()}
        print(f"{ten:>10}: {chenh[ten]['f1_cu']:.2f}% -> {chenh[ten]['f1_moi']:.2f}%  KTC 95% [{ktc[0]:+.2f}; {ktc[1]:+.2f}]")
    (YOLO_DIR / "evaluation_test_xoay" / "rotation.json").write_text(
        json.dumps({"yolo11n": cu, "yolo11n_xoay": moi, "chenh_f1": chenh}, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
