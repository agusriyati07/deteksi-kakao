"""
uji_ambang.py
Diagnosis ambang deteksi pada beberapa gambar. TIDAK mengubah aplikasi.

Pemakaian (dari folder proyek, venv aktif):
    python uji_ambang.py models/best.pt foto1.jpg foto2.jpg

Untuk tiap gambar dicetak jumlah deteksi per kelas pada kombinasi conf dan iou
(NMS), serta berapa pasang kotak sekelas yang saling tumpang tindih (IoU > 0,3),
yaitu kandidat deteksi ganda pada satu buah. Nilai yang dipakai aplikasi saat
ini: conf=0,50 dan iou=0,70.
"""
import sys
from collections import Counter
from itertools import combinations

from ultralytics import YOLO

CONFS = (0.25, 0.35, 0.50)
IOUS = (0.45, 0.60, 0.70)
IMGSZ = 640  # sama dengan config.IMAGE_SIZE


def iou(a, b):
    lebar = min(a[2], b[2]) - max(a[0], b[0])
    tinggi = min(a[3], b[3]) - max(a[1], b[1])
    if lebar <= 0 or tinggi <= 0:
        return 0.0
    irisan = lebar * tinggi
    luas_a = (a[2] - a[0]) * (a[3] - a[1])
    luas_b = (b[2] - b[0]) * (b[3] - b[1])
    return irisan / (luas_a + luas_b - irisan)


def main(model_path, gambar):
    model = YOLO(model_path)
    for path in gambar:
        print(f"\n=== {path}")
        print(f"{'conf':>5} {'iou':>5}  {'jumlah per kelas':<45} pasangan_tumpang")
        for conf in CONFS:
            for nms in IOUS:
                hasil = model.predict(path, conf=conf, iou=nms, imgsz=IMGSZ, verbose=False)[0]
                kotak = [
                    (model.names[int(b.cls[0])], b.xyxy[0].tolist()) for b in hasil.boxes
                ]
                jumlah = dict(Counter(nama for nama, _ in kotak))
                tumpang = sum(
                    1
                    for (n1, b1), (n2, b2) in combinations(kotak, 2)
                    if n1 == n2 and iou(b1, b2) > 0.3
                )
                tanda = "  <- nilai aplikasi" if (conf, nms) == (0.50, 0.70) else ""
                print(f"{conf:5.2f} {nms:5.2f}  {str(jumlah):<45} {tumpang}{tanda}")


if __name__ == "__main__":
    if len(sys.argv) < 3:
        sys.exit("Pemakaian: python uji_ambang.py models/best.pt foto1.jpg [foto2.jpg ...]")
    main(sys.argv[1], sys.argv[2:])