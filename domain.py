"""
domain.py
Kelas domain untuk deteksi gambar dan video kakao.

Alur data:
YOLOv8Detector -> list[Detection] -> HasilDeteksi (record) ->
RiwayatDeteksi (JSON).

Seluruh tampilan dibangun dari record tersebut.
Semua konstanta dibaca dari config.py.
"""

from __future__ import annotations

import base64
import binascii
import io
import json
import os
import shutil
import subprocess
import threading
import time
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
from PIL import Image, UnidentifiedImageError
from ultralytics import YOLO

from config import (
    CONFIDENCE_THRESHOLD,
    FFMPEG_TIMEOUT,
    IMAGE_SIZE,
    IOU_THRESHOLD,
    MAX_PIXELS,
)

_BULAN = [
    "Jan", "Feb", "Mar", "Apr", "Mei", "Jun",
    "Jul", "Agu", "Sep", "Okt", "Nov", "Des",
]


# =========================================================
# UTILITAS
# =========================================================

def normalize_class_name(name: str) -> str:
    """Menyeragamkan nama kelas menjadi huruf kecil."""
    return str(name).strip().lower()


def cari_ffmpeg() -> Optional[str]:
    """Mencari executable ffmpeg (imageio-ffmpeg atau PATH sistem)."""
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return shutil.which("ffmpeg")


def decode_data_url(data_url: str) -> bytes:
    """Foto kamera data URL menjadi bytes gambar."""
    if not data_url or "," not in data_url:
        raise ValueError("Data foto dari kamera tidak valid.")

    encoded = data_url.split(",", 1)[1]

    try:
        return base64.b64decode(encoded, validate=True)
    except (binascii.Error, ValueError):
        raise ValueError(
            "Data foto dari kamera tidak valid."
        ) from None


def format_waktu(waktu: datetime) -> str:
    """Contoh: 10 Nov 2026, 14:05."""
    return (
        f"{waktu.day:02d} "
        f"{_BULAN[waktu.month - 1]} "
        f"{waktu.year}, {waktu:%H:%M}"
    )


def hex_ke_bgr(hex_color: str) -> tuple:
    """Mengubah warna HEX menjadi format BGR OpenCV."""
    value = hex_color.lstrip("#")
    return (
        int(value[4:6], 16),
        int(value[2:4], 16),
        int(value[0:2], 16),
    )


def gambar_kotak(frame: np.ndarray, kotak: list) -> None:
    """Menggambar kotak, nama kelas, dan confidence."""
    sisi_kecil = min(frame.shape[:2])
    tebal = max(2, int(round(sisi_kecil / 300)))
    skala = max(0.5, sisi_kecil / 900)
    tebal_teks = max(1, tebal - 1)
    font = cv2.FONT_HERSHEY_SIMPLEX

    for x1, y1, x2, y2, teks, warna in kotak:
        cv2.rectangle(
            frame,
            (x1, y1),
            (x2, y2),
            warna,
            tebal,
        )

        (tw, th), base = cv2.getTextSize(
            teks,
            font,
            skala,
            tebal_teks,
        )

        text_y = max(y1, th + base + 2)

        cv2.rectangle(
            frame,
            (x1, text_y - th - base - 2),
            (x1 + tw + 4, text_y),
            warna,
            -1,
        )

        cv2.putText(
            frame,
            teks,
            (x1 + 2, text_y - base - 1),
            font,
            skala,
            (255, 255, 255),
            tebal_teks,
            cv2.LINE_AA,
        )


# =========================================================
# BOUNDING BOX & DETECTION
# =========================================================

@dataclass
class BoundingBox:
    """Menyimpan koordinat bounding box."""

    x1: float
    y1: float
    x2: float
    y2: float

    def getCoordinates(self) -> tuple:
        return self.x1, self.y1, self.x2, self.y2


@dataclass
class Detection:
    """Satu objek hasil deteksi."""

    boundingBox: BoundingBox
    className: str
    confidence: float


def kotak_deteksi(
    det: Detection,
    colors: dict,
    labels: dict,
) -> tuple:
    """Mengubah hasil deteksi menjadi format kotak gambar."""
    x1, y1, x2, y2 = det.boundingBox.getCoordinates()
    return (
        int(x1),
        int(y1),
        int(x2),
        int(y2),
        f"{labels[det.className]} {det.confidence * 100:.1f}%",
        hex_ke_bgr(colors[det.className]),
    )


def anotasi_deteksi(
    image: np.ndarray,
    detections: list,
    colors: dict,
    labels: dict,
) -> np.ndarray:
    """Menghasilkan salinan citra yang sudah diberi kotak deteksi."""
    hasil = image.copy()
    gambar_kotak(
        hasil,
        [
            kotak_deteksi(d, colors, labels)
            for d in detections
        ],
    )
    return hasil


# =========================================================
# CITRA & IMAGE PROCESSOR
# =========================================================

class CitraKakao:
    """Representasi citra kakao."""

    def __init__(self, id: str, filePath: str = ""):
        self.id = id
        self.filePath = filePath
        self.imageFile: Optional[np.ndarray] = None

    @staticmethod
    def periksaResolusi(data: bytes) -> None:
        """Memeriksa lebar x tinggi dari HEADER berkas, tanpa mendekode.

        Berkas kecil dapat berisi citra beresolusi sangat besar yang baru
        menghabiskan RAM saat didekode, sehingga resolusi diperiksa lebih
        dulu. Jika header tidak terbaca, keputusan diserahkan ke
        cv2.imdecode dan pemeriksaan setelah dekode.
        """
        pesan = (
            "Resolusi gambar terlalu besar. "
            f"Maksimal {MAX_PIXELS // 1_000_000} juta piksel."
        )
        try:
            with Image.open(io.BytesIO(data)) as img:
                lebar, tinggi = img.size
        except Image.DecompressionBombError:
            raise ValueError(pesan) from None
        except (UnidentifiedImageError, OSError):
            return

        if lebar * tinggi > MAX_PIXELS:
            raise ValueError(pesan)

    @staticmethod
    def decodeBytes(data: bytes) -> np.ndarray:
        """Mendekode bytes JPG/PNG menjadi array BGR."""
        if not data:
            raise ValueError("File gambar kosong.")

        CitraKakao.periksaResolusi(data)

        image = cv2.imdecode(
            np.frombuffer(data, dtype=np.uint8),
            cv2.IMREAD_COLOR,
        )

        if image is None:
            raise ValueError(
                "File bukan gambar valid atau format tidak didukung."
            )

        if image.ndim != 3 or image.shape[2] != 3:
            raise ValueError(
                "Citra harus memiliki 3 kanal warna."
            )

        # Cadangan jika header tidak dapat dibaca oleh periksaResolusi().
        if image.shape[0] * image.shape[1] > MAX_PIXELS:
            raise ValueError(
                "Resolusi gambar terlalu besar. "
                "Perkecil gambar lalu coba lagi."
            )

        return image

    def loadFromBytes(self, data: bytes) -> np.ndarray:
        self.imageFile = self.decodeBytes(data)
        return self.imageFile

    def loadImage(self) -> np.ndarray:
        """Membaca citra dari filePath."""
        try:
            data = np.fromfile(
                self.filePath,
                dtype=np.uint8,
            ).tobytes()
        except OSError as e:
            raise ValueError(
                f"Gagal membaca file gambar: {e}"
            ) from e

        return self.loadFromBytes(data)


class ImageProcessor:
    """Memastikan citra terbaca dan valid sebelum deteksi.

    Resize (letterbox) dan normalisasi dilakukan otomatis
    oleh Ultralytics YOLOv8 saat inferensi.
    """

    def __init__(self, id: str):
        self.id = id

    def preprocessing(self, citra: CitraKakao) -> np.ndarray:
        if citra.imageFile is not None:
            return citra.imageFile

        return citra.loadImage()


# =========================================================
# YOLOV8 DETECTOR
# =========================================================

class YOLOv8Detector:
    """Menjalankan deteksi objek menggunakan YOLOv8.

    Konfigurasi (semua nilai dibaca dari config.py):
    - Confidence threshold: CONFIDENCE_THRESHOLD.
    - IoU NMS (class-wise): IOU_THRESHOLD, diteruskan eksplisit.
    - Image size: IMAGE_SIZE.
    - Filter kelas: hanya kelas yang digunakan dalam penelitian.

    Tidak terdapat aturan tambahan untuk menghapus deteksi
    kelas sehat berdasarkan overlap dengan kelas lain.
    """

    def __init__(
        self,
        modelPath: str,
        confidenceThreshold: float = CONFIDENCE_THRESHOLD,
        imageSize: int = IMAGE_SIZE,
        kelasDipakai=(),
        iouThreshold: float = IOU_THRESHOLD,
    ):
        self.modelPath = modelPath
        self.confidenceThreshold = float(confidenceThreshold)
        self.iouThreshold = float(iouThreshold)
        self.imageSize = int(imageSize)
        self.kelasDipakai = {
            normalize_class_name(n)
            for n in kelasDipakai
        }

        if not 0 < self.confidenceThreshold <= 1:
            raise ValueError(
                "Confidence threshold harus berada pada rentang (0, 1]."
            )

        if not 0 < self.iouThreshold <= 1:
            raise ValueError(
                "IoU threshold harus berada pada rentang (0, 1]."
            )

        if self.imageSize <= 0:
            raise ValueError(
                "Image size harus lebih besar dari 0."
            )

        self._model = YOLO(str(modelPath))

        # Mencegah pemanggilan model bersamaan dalam satu proses.
        self._lock = threading.Lock()

    @property
    def class_names(self) -> dict:
        """Mengembalikan ID dan nama kelas model."""
        return {
            i: normalize_class_name(n)
            for i, n in self._model.names.items()
        }

    def detect(self, image_source, waktu: Optional[dict] = None) -> list:
        """Mendeteksi objek pada satu citra atau satu frame video.

        Urutan proses: letterbox + normalisasi (internal Ultralytics),
        inferensi, filter confidence, NMS class-wise dengan iouThreshold,
        lalu koordinat dikembalikan ke ukuran citra asli.

        waktu (opsional): dict yang diisi waktu proses Ultralytics dalam
        milidetik, yaitu {"preprocess", "inference", "postprocess"}.
        """
        with self._lock:
            raw = self._model.predict(
                source=image_source,
                conf=self.confidenceThreshold,
                iou=self.iouThreshold,
                imgsz=self.imageSize,
                save=False,
                verbose=False,
            )[0]

        if waktu is not None:
            waktu.update(
                {
                    k: round(float(v), 2)
                    for k, v in (getattr(raw, "speed", None) or {}).items()
                    if v is not None
                }
            )

        detections = []

        for box in raw.boxes:
            class_id = int(box.cls[0])
            nama = normalize_class_name(
                self._model.names[class_id]
            )

            # Membatasi keluaran pada kelas penelitian.
            if self.kelasDipakai and nama not in self.kelasDipakai:
                continue

            x1, y1, x2, y2 = box.xyxy[0].tolist()
            detections.append(
                Detection(
                    BoundingBox(x1, y1, x2, y2),
                    nama,
                    float(box.conf[0]),
                )
            )

        return detections


# =========================================================
# HASIL & RIWAYAT
# =========================================================

@dataclass
class HasilDeteksi:
    """Satu hasil deteksi gambar atau video."""

    id: str
    tipe: str
    gambarHasil: str
    deteksiList: list
    jumlahTotal: int
    waktu: str = field(
        default_factory=lambda: format_waktu(datetime.now())
    )
    infoVideo: Optional[dict] = None
    thumbnail: Optional[str] = None
    waktuProsesMs: Optional[dict] = None

    def tampilkanHasil(self) -> dict:
        """Mengubah hasil deteksi menjadi record penyimpanan."""
        record = {
            "id": self.id,
            "tipe": self.tipe,
            "waktu": self.waktu,
            "gambar_hasil": self.gambarHasil,
            "jumlah_total": self.jumlahTotal,
            "deteksi_list": self.deteksiList,
        }

        if self.infoVideo:
            record["info_video"] = self.infoVideo

        if self.thumbnail:
            record["thumbnail"] = self.thumbnail

        if self.waktuProsesMs:
            record["waktu_proses_ms"] = self.waktuProsesMs

        return record


class RiwayatDeteksi:
    """Mengelola riwayat deteksi dalam file JSON."""

    _lock = threading.RLock()

    def __init__(
        self,
        filepath: Path,
        maksItem: int = 0,
    ):
        """maksItem: jumlah catatan terbaru; 0 berarti tanpa batas."""
        if (
            not isinstance(maksItem, int)
            or isinstance(maksItem, bool)
            or maksItem < 0
        ):
            raise ValueError(
                "maksItem harus berupa bilangan bulat >= 0."
            )

        self.filepath = Path(filepath)
        self.maksItem = maksItem

    def ambilSemua(self) -> list:
        with self._lock:
            if not self.filepath.exists():
                return []

            try:
                with open(
                    self.filepath,
                    "r",
                    encoding="utf-8",
                ) as file:
                    data = json.load(file)
            except json.JSONDecodeError:
                try:
                    os.replace(
                        self.filepath,
                        self.filepath.with_suffix(".json.rusak"),
                    )
                except OSError:
                    pass

                return []
            except OSError:
                return []

            return data if isinstance(data, list) else []

    def cari(self, record_id: str) -> Optional[dict]:
        return next(
            (
                r for r in self.ambilSemua()
                if r.get("id") == record_id
            ),
            None,
        )

    def _tulis(self, data: list) -> None:
        """Menulis JSON secara atomik."""
        self.filepath.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        temp = self.filepath.with_suffix(".json.tmp")

        with open(
            temp,
            "w",
            encoding="utf-8",
        ) as file:
            json.dump(
                data,
                file,
                ensure_ascii=False,
                indent=2,
            )

        os.replace(temp, self.filepath)

    def simpan(self, record: dict) -> list:
        """Menambah record dan mengembalikan record yang terpangkas."""
        with self._lock:
            data = self.ambilSemua() + [record]
            terpangkas = []

            if self.maksItem and len(data) > self.maksItem:
                terpangkas = data[:-self.maksItem]
                data = data[-self.maksItem:]

            self._tulis(data)
            return terpangkas

    def hapus(self, record_id: str) -> Optional[dict]:
        """Menghapus satu riwayat."""
        with self._lock:
            data = self.ambilSemua()
            target = next(
                (
                    r for r in data
                    if r.get("id") == record_id
                ),
                None,
            )

            if target is not None:
                self._tulis([
                    r for r in data
                    if r is not target
                ])

            return target

    def kosongkan(self) -> list:
        """Menghapus seluruh riwayat."""
        with self._lock:
            data = self.ambilSemua()
            self._tulis([])
            return data


# =========================================================
# VIDEO - INFERENSI YOLOV8 PER FRAME, TANPA TRACKING
# =========================================================

class VideoTidakValid(ValueError):
    """Error untuk video yang tidak valid."""


@dataclass
class HasilKelasVideo:
    """Ringkasan hasil deteksi satu kelas pada video.

    Tanpa tracking, objek yang sama di frame berbeda tidak dapat
    dikenali. Oleh karena itu, maksPerFrame adalah jumlah
    deteksi terbanyak dalam satu frame (batas bawah jumlah objek unik),
    bukan total objek.

    frameTerdeteksi: jumlah frame (yang dianalisis) tempat kelas ini muncul.
    confidenceRata: rata-rata confidence seluruh deteksi kelas ini.
    """

    className: str
    maksPerFrame: int
    frameTerdeteksi: int
    confidenceTertinggi: float
    confidenceRata: float = 0.0


class VideoProcessor:
    """Memproses video unggahan frame demi frame menggunakan YOLOv8."""

    def __init__(
        self,
        detector: YOLOv8Detector,
        colors: dict,
        labels: dict,
        frameStride: int = 1,
        maxSide: int = 1280,
        maxDurationSec: float = 60.0,
    ):
        self.detector = detector
        self.colors = colors
        self.labels = labels
        self.frameStride = max(1, int(frameStride))
        self.maxSide = maxSide
        self.maxDurationSec = float(maxDurationSec)

    def _resizeJikaPerlu(
        self,
        frame: np.ndarray,
    ) -> np.ndarray:
        sisi = max(frame.shape[:2])

        if self.maxSide and sisi > self.maxSide:
            skala = self.maxSide / sisi
            frame = cv2.resize(
                frame,
                (
                    int(frame.shape[1] * skala),
                    int(frame.shape[0] * skala),
                ),
                interpolation=cv2.INTER_AREA,
            )

        return frame

    def _deteksiFrame(
        self,
        frame: np.ndarray,
        stats: dict,
        waktu: Optional[dict] = None,
    ) -> list:
        """Deteksi satu frame dan memperbarui statistik kelas."""
        detections = self.detector.detect(frame, waktu)

        for det in detections:
            stat = stats.setdefault(
                det.className,
                {
                    "maks": 0,
                    "frame": 0,
                    "conf": 0.0,
                    "sum": 0.0,
                    "n": 0,
                },
            )
            stat["conf"] = max(stat["conf"], det.confidence)
            stat["sum"] += det.confidence
            stat["n"] += 1

        for nama, jumlah in Counter(
            d.className for d in detections
        ).items():
            stats[nama]["frame"] += 1
            stats[nama]["maks"] = max(stats[nama]["maks"], jumlah)

        return [
            kotak_deteksi(
                d,
                self.colors,
                self.labels,
            )
            for d in detections
        ]

    def _konversiH264(
        self,
        source: Path,
        destination: Path,
    ) -> bool:
        """Mengonversi video ke H.264 agar kompatibel dengan browser."""
        ffmpeg = cari_ffmpeg()
        if not ffmpeg:
            return False

        command = [
            ffmpeg,
            "-y",
            "-loglevel",
            "error",
            "-i",
            str(source),
            "-vf",
            "scale=trunc(iw/2)*2:trunc(ih/2)*2",
            "-c:v",
            "libx264",
            "-preset",
            "veryfast",
            "-crf",
            "23",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            "-an",
            str(destination),
        ]

        try:
            result = subprocess.run(
                command,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                check=False,
                timeout=FFMPEG_TIMEOUT,
            )
        except (OSError, subprocess.TimeoutExpired):
            return False

        return (
            result.returncode == 0
            and destination.exists()
            and destination.stat().st_size > 0
        )

    def proses(
        self,
        inputPath,
        outputPath,
    ) -> tuple:
        """Memproses video dan mengembalikan hasil kelas serta info."""
        input_path = Path(inputPath)
        output_path = Path(outputPath)
        temp_path = output_path.with_name(
            output_path.stem + "_tmp.mp4"
        )
        pesan_durasi = (
            f"Durasi video melebihi "
            f"{int(self.maxDurationSec)} detik."
        )

        cap = cv2.VideoCapture(str(input_path))
        if not cap.isOpened():
            raise VideoTidakValid(
                "Video tidak dapat dibuka. "
                "Pastikan file video valid."
            )

        fps = cap.get(cv2.CAP_PROP_FPS)
        if not fps or fps != fps or fps < 1 or fps > 240:
            fps = 25.0

        # Hanya frame yang dideteksi yang ditulis, maka FPS hasil
        # disesuaikan agar durasi video hasil tetap sama.
        fps_keluaran = fps / self.frameStride

        total_frame = int(
            cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0
        )
        if total_frame > 0 and total_frame / fps > self.maxDurationSec:
            cap.release()
            raise VideoTidakValid(pesan_durasi)

        stats: dict = {}
        writer = None
        index_frame = 0
        frame_diproses = 0
        maks_objek_frame = 0
        frame_terbaik = None
        objek_terbaik = -1
        total_model_ms = 0.0
        total_inferensi_ms = 0.0
        sukses = False
        mulai = time.perf_counter()

        try:
            while True:
                berhasil, frame = cap.read()
                if not berhasil:
                    break

                if index_frame / fps > self.maxDurationSec:
                    raise VideoTidakValid(pesan_durasi)

                # Frame yang tidak dideteksi dilewati (tidak ditulis),
                # sehingga tidak ada kotak lama yang terbawa.
                if index_frame % self.frameStride != 0:
                    index_frame += 1
                    continue

                frame = self._resizeJikaPerlu(frame)

                if writer is None:
                    tinggi, lebar = frame.shape[:2]
                    writer = cv2.VideoWriter(
                        str(temp_path),
                        cv2.VideoWriter_fourcc(*"mp4v"),
                        fps_keluaran,
                        (lebar, tinggi),
                    )
                    if not writer.isOpened():
                        raise RuntimeError(
                            "VideoWriter gagal dibuka."
                        )

                waktu: dict = {}
                kotak = self._deteksiFrame(frame, stats, waktu)
                total_model_ms += sum(waktu.values())
                total_inferensi_ms += waktu.get("inference", 0.0)
                frame_diproses += 1
                maks_objek_frame = max(
                    maks_objek_frame,
                    len(kotak),
                )

                gambar_kotak(frame, kotak)

                if len(kotak) > objek_terbaik:
                    frame_terbaik = frame.copy()
                    objek_terbaik = len(kotak)

                writer.write(frame)
                index_frame += 1

            if index_frame == 0:
                raise VideoTidakValid(
                    "Video kosong atau tidak memiliki frame."
                )

            sukses = True
            durasi_proses = time.perf_counter() - mulai
        finally:
            cap.release()

            if writer is not None:
                writer.release()

            if not sukses:
                temp_path.unlink(missing_ok=True)

        # Membuat thumbnail dari frame dengan deteksi terbanyak.
        thumbnail = (
            frame_terbaik is not None
            and bool(
                cv2.imwrite(
                    str(output_path.with_suffix(".jpg")),
                    frame_terbaik,
                )
            )
        )

        h264 = self._konversiH264(temp_path, output_path)
        if h264:
            temp_path.unlink(missing_ok=True)
        else:
            output_path.unlink(missing_ok=True)
            temp_path.replace(output_path)

        hasil = [
            HasilKelasVideo(
                nama,
                s["maks"],
                s["frame"],
                s["conf"],
                s["sum"] / s["n"] if s["n"] else 0.0,
            )
            for nama, s in stats.items()
        ]

        info = {
            "durasi": round(index_frame / fps, 1),
            "fps": round(fps, 1),
            "fps_keluaran": round(fps_keluaran, 2),
            "frame_total": index_frame,
            "frame_diproses": frame_diproses,
            "stride": self.frameStride,
            "h264": h264,
            "maks_objek_frame": maks_objek_frame,
            "thumbnail": thumbnail,
            # Rata-rata per frame: preprocess + inference + postprocess (ms).
            "rata_waktu_model_ms": round(total_model_ms / frame_diproses, 2),
            # Rata-rata waktu inferensi jaringan saja (ms).
            "rata_inferensi_ms": round(total_inferensi_ms / frame_diproses, 2),
            # Ujung ke ujung (baca, resize, deteksi, gambar, tulis),
            # tanpa konversi H.264.
            "waktu_proses_detik": round(durasi_proses, 2),
            "fps_pemrosesan": (
                round(frame_diproses / durasi_proses, 2)
                if durasi_proses > 0 else None
            ),
        }

        return hasil, info
