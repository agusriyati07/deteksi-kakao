"""
audit_model.py  -- skrip verifikasi model kakao (dijalankan di komputer/Colab Anda).

Contoh:
  python audit_model.py --weights models/best.pt \
      --data-stretch  "/path/Tugas-Akhir-Kakao-2/data.yaml" \
      --data-original "/path/Kakao-TanpaResize/data.yaml"     # opsional (lihat catatan)

Yang dicetak:
  1. Identitas model (kelas, jumlah parameter, GFLOPs, argumen training).
  2. Metrik pada split TEST (bukan val) per kelas, pada dua kondisi ambang:
       - conf=0.001 -> mAP (cara baku Ultralytics)
       - conf=CONF  -> precision/recall pada ambang yang dipakai aplikasi web
  3. Jika --data-original diberikan: perbandingan data Stretch 640x640 (kondisi training)
     vs gambar berukuran asli yang akan di-letterbox saat inferensi (kondisi web).

Catatan --data-original: ekspor ulang dataset dari Roboflow TANPA langkah Resize
(cukup Auto-Orient, tanpa augmentasi), dengan split test yang SAMA. Label YOLO
dinormalisasi, jadi tetap valid pada gambar berukuran asli.
"""
import argparse

from ultralytics import YOLO


def identitas(model):
    print("=== IDENTITAS MODEL ===")
    print("task      :", model.task)
    print("kelas     :", model.names)
    model.info()                                   # layers, parameter, GFLOPs
    ta = (getattr(model, "ckpt", None) or {}).get("train_args", {})
    for k in ("model", "data", "epochs", "imgsz", "batch", "optimizer", "seed",
              "mosaic", "fliplr", "hsv_h", "hsv_s", "hsv_v", "scale", "translate", "erasing"):
        print(f"  train_args.{k}: {ta.get(k)}")
    print("versi ultralytics (runtime):", __import__("ultralytics").__version__)


def evaluasi(model, data, label, imgsz, conf):
    print(f"\n=== EVALUASI SPLIT TEST: {label} ===")
    for c, tujuan in ((0.001, "mAP baku (conf=0.001)"), (conf, f"P/R pada ambang web (conf={conf})")):
        m = model.val(data=data, split="test", imgsz=imgsz, conf=c, plots=False, verbose=False)
        print(f"-- {tujuan}")
        print(f"   semua kelas: P={m.box.mp:.3f}  R={m.box.mr:.3f}  mAP50={m.box.map50:.3f}  mAP50-95={m.box.map:.3f}")
        for i, idx in enumerate(m.box.ap_class_index):
            print(f"   {model.names[int(idx)]:<16} P={m.box.p[i]:.3f}  R={m.box.r[i]:.3f}  "
                  f"AP50={m.box.ap50[i]:.3f}  AP50-95={m.box.ap[i]:.3f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default="models/best.pt")
    ap.add_argument("--data-stretch", required=True, help="data.yaml dataset yang dipakai training")
    ap.add_argument("--data-original", default=None, help="data.yaml versi tanpa Resize (opsional)")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--conf", type=float, default=0.60)
    a = ap.parse_args()

    model = YOLO(a.weights)
    identitas(model)
    evaluasi(model, a.data_stretch, "Stretch 640x640 (kondisi training)", a.imgsz, a.conf)
    if a.data_original:
        evaluasi(model, a.data_original, "Ukuran asli + letterbox (kondisi web)", a.imgsz, a.conf)