"""
app.py
Controller aplikasi deteksi hama dan penyakit kakao (YOLOv8).

Alur:
unggah gambar (file atau kamera) / video -> deteksi -> HasilDeteksi
disimpan ke riwayat -> redirect ke /klasifikasi/<id>.

Halaman hasil dan riwayat dibangun dari record riwayat melalui
untuk_tampilan(), sehingga memuat ulang halaman tidak mengulang deteksi.
"""

import logging
import math
import os
import re
import secrets
import shutil
import threading
from datetime import datetime
from pathlib import Path
from typing import Optional

import cv2
from flask import (
    Flask,
    jsonify,
    redirect,
    render_template,
    request,
    session,
    url_for,
)

from config import (
    ALLOWED_IMAGE_EXTENSIONS,
    ALLOWED_VIDEO_EXTENSIONS,
    BASE_DIR,
    CLASS_COLORS,
    CLASS_DATA,
    CLASS_LABEL,
    CLASS_ORDER,
    CLASS_SARAN,
    CONFIDENCE_THRESHOLD,
    IMAGE_SIZE,
    INFO_KELAS,
    IOU_THRESHOLD,
    IS_PRODUCTION,
    MAX_IMAGE_BYTES,
    MAX_PIXELS,
    MAX_VIDEO_BYTES,
    MODEL_PATH,
    RIWAYAT_MAKS,
    RIWAYAT_PER_HALAMAN,
    VIDEO_FRAME_STRIDE,
    VIDEO_MAX_DURATION,
    VIDEO_MAX_SIDE,
)
from domain import (
    CitraKakao,
    HasilDeteksi,
    ImageProcessor,
    RiwayatDeteksi,
    VideoProcessor,
    VideoTidakValid,
    YOLOv8Detector,
    anotasi_deteksi,
    cari_ffmpeg,
    decode_data_url,
)


# =========================================================
# LOGGING
# =========================================================

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("kakao")

MB = 1024 * 1024

_LABEL_KE_KUNCI = {
    data["label"]: key
    for key, data in CLASS_DATA.items()
}

_FORMAT_GAMBAR = ", ".join(
    sorted(e.upper() for e in ALLOWED_IMAGE_EXTENSIONS)
)

_FORMAT_VIDEO = ", ".join(
    sorted(e.upper() for e in ALLOWED_VIDEO_EXTENSIONS)
)

_HALAMAN_AKTIF = {
    "index": "home",
    "predict": "predict",
    "predict_video": "predict",
    "hasil_klasifikasi": "predict",
    "history": "history",
    "delete_history": "history",
    "clear_history": "history",
    "info": "info",
}

_STATUS_RIWAYAT = {
    "dihapus",
    "semua",
    "tidak-ditemukan",
    "ditolak",
}


# =========================================================
# PATH
# =========================================================

RESULT_FOLDER = BASE_DIR / "static" / "results"

DATA_FOLDER = BASE_DIR / "data"
RIWAYAT_FILE = DATA_FOLDER / "riwayat.json"
UPLOAD_FOLDER = DATA_FOLDER / "uploads"

LEGACY_RIWAYAT_FILE = BASE_DIR / "static" / "riwayat.json"

for folder in (
    UPLOAD_FOLDER,
    RESULT_FOLDER,
    DATA_FOLDER,
):
    folder.mkdir(parents=True, exist_ok=True)


# Migrasi riwayat lama jika diperlukan.
if LEGACY_RIWAYAT_FILE.is_file() and not RIWAYAT_FILE.exists():
    try:
        shutil.move(
            str(LEGACY_RIWAYAT_FILE),
            str(RIWAYAT_FILE),
        )
        logger.info(
            "riwayat.json dipindahkan ke %s",
            RIWAYAT_FILE,
        )
    except OSError:
        logger.exception(
            "Gagal memindahkan riwayat.json lama."
        )


RIWAYAT = RiwayatDeteksi(
    RIWAYAT_FILE,
    RIWAYAT_MAKS,
)


# =========================================================
# FLASK CONFIGURATION
app = Flask(__name__)
_secret = os.getenv("SECRET_KEY")

if not _secret:
    if IS_PRODUCTION:
        raise RuntimeError(
            "SECRET_KEY wajib diisi pada APP_ENV=production. "
            'Buat dengan: python -c "import secrets; '
            'print(secrets.token_hex(32))"'
        )

    _secret = secrets.token_hex(32)
    logger.warning(
        "SECRET_KEY tidak diatur; memakai kunci acak sementara."
    )

app.config["SECRET_KEY"] = _secret
app.config["MAX_CONTENT_LENGTH"] = MAX_VIDEO_BYTES + MB
app.config["MAX_FORM_MEMORY_SIZE"] = MAX_VIDEO_BYTES + MB


# =========================================================
# CSRF SEDERHANA (untuk aksi hapus riwayat)
# =========================================================

def _csrf_token() -> str:
    """Mengambil atau membuat token CSRF di session."""
    token = session.get("csrf_token")
    if not token:
        token = secrets.token_hex(16)
        session["csrf_token"] = token
    return token


def _csrf_valid() -> bool:
    """Memeriksa token CSRF pada form yang dikirim."""
    kirim = request.form.get("csrf_token", "")
    simpan = session.get("csrf_token", "")
    return bool(simpan) and secrets.compare_digest(
        kirim.encode("utf-8"),
        simpan.encode("utf-8"),
    )


# =========================================================
# TEMPLATE CONTEXT
# =========================================================

@app.context_processor
def inject_variabel_template():
    """Variabel umum yang digunakan oleh template."""
    return {
        "max_image_mb": MAX_IMAGE_BYTES // MB,
        "max_video_mb": MAX_VIDEO_BYTES // MB,
        "max_pixels_juta": MAX_PIXELS // 1_000_000,
        "max_video_seconds": VIDEO_MAX_DURATION,
        "confidence_pct": round(CONFIDENCE_THRESHOLD * 100),
        "active_page": _HALAMAN_AKTIF.get(request.endpoint),
        "csrf_token": _csrf_token,
    }


# =========================================================
# MODEL DETECTION
# =========================================================

detector: Optional[YOLOv8Detector] = None
video_processor: Optional[VideoProcessor] = None
model_error: Optional[str] = None

IMAGE_PROCESSOR = ImageProcessor(id="default")

# Mencegah beberapa video diproses secara bersamaan.
VIDEO_SLOT = threading.Lock()


def muat_model() -> None:
    """
    Memuat model best.pt.

    Confidence threshold dan IoU NMS diambil dari config.py.
    Ketidaksesuaian nama kelas model dan CLASS_ORDER selalu membuat
    model ditolak (di semua lingkungan), karena jika tidak, deteksi
    kelas yang tidak dikenal akan terbuang diam-diam oleh filter kelas.
    """
    global detector
    global video_processor
    global model_error

    if not MODEL_PATH.is_file():
        detector = None
        video_processor = None
        model_error = f"File model tidak ditemukan: {MODEL_PATH}"
        logger.error(model_error)
        return

    try:
        baru = YOLOv8Detector(
            modelPath=str(MODEL_PATH),
            confidenceThreshold=CONFIDENCE_THRESHOLD,
            imageSize=IMAGE_SIZE,
            kelasDipakai=CLASS_ORDER,
            iouThreshold=IOU_THRESHOLD,
        )

        # Pemeriksaan kesesuaian kelas model dan konfigurasi.
        nama_kelas_model = set(baru.class_names.values())
        nama_kelas_config = set(CLASS_ORDER)

        if nama_kelas_model != nama_kelas_config:
            pesan = (
                "Nama kelas model dan CLASS_ORDER tidak sinkron. "
                f"Model: {sorted(nama_kelas_model)} | "
                f"Konfigurasi: {sorted(nama_kelas_config)}"
            )
            raise RuntimeError(pesan)

        video_baru = VideoProcessor(
            detector=baru,
            colors=CLASS_COLORS,
            labels=CLASS_LABEL,
            frameStride=VIDEO_FRAME_STRIDE,
            maxSide=VIDEO_MAX_SIDE,
            maxDurationSec=VIDEO_MAX_DURATION,
        )

        detector = baru
        video_processor = video_baru
        model_error = None
        logger.info(
            "Model berhasil dimuat: %s | kelas: %s",
            MODEL_PATH,
            baru.class_names,
        )
    except Exception as exc:
        detector = None
        video_processor = None
        model_error = f"Model gagal dimuat: {exc}"
        logger.exception("Model gagal dimuat.")


# Memuat model saat aplikasi dijalankan.
muat_model()


# =========================================================
# UTILITIES
# =========================================================

def ekstensi(nama: str) -> str:
    """Mengambil ekstensi file."""
    return nama.rsplit(".", 1)[1].lower() if "." in nama else ""


def buat_id(awalan: str) -> str:
    """
    Membuat ID unik dari waktu dan token acak.

    Nama file asli pengguna sengaja tidak disertakan agar tidak
    bocor lewat URL, nama file hasil, atau riwayat.
    """
    return (
        f"{datetime.now():%Y%m%d_%H%M%S}_"
        f"{awalan}_{secrets.token_hex(4)}"
    )


def hapus_file_aman(
    folder: Path,
    nama: str,
) -> None:
    """Menghapus file hanya jika berada langsung di folder tujuan."""
    nama_aman = Path(str(nama)).name
    if not nama_aman:
        return

    target = (folder / nama_aman).resolve()
    if target.parent != folder.resolve():
        return

    if not target.is_file():
        return

    try:
        target.unlink()
    except OSError:
        logger.exception("Gagal menghapus %s", target)


def hapus_file_riwayat(
    record: dict,
) -> None:
    """Menghapus file hasil yang terkait dengan satu record."""
    for kunci in (
        "gambar_hasil",
        "thumbnail",
    ):
        hapus_file_aman(
            RESULT_FOLDER,
            record.get(kunci) or "",
        )


def _url_static(
    path: Optional[str],
) -> str:
    """Membuat URL file pada folder static."""
    return url_for("static", filename=path) if path else ""


def _urutkan_deteksi(
    items,
) -> list:
    """Mengurutkan daftar deteksi berdasarkan confidence tertinggi."""
    return sorted(
        items,
        key=lambda item: item["confidence"],
        reverse=True,
    )


# =========================================================
# DATA PRESENTATION
# =========================================================

def untuk_tampilan(
    record: dict,
) -> dict:
    """
    Mengubah record riwayat menjadi data untuk template.

    Tidak menjalankan deteksi ulang. Deteksi diringkas per kelas:
    - gambar: jumlah objek per kelas dan confidence tertinggi.
    - video: maksimum objek per frame, jumlah frame tempat kelas muncul,
      confidence tertinggi dan rata-rata.
    Record lama yang belum memiliki field baru tetap dapat ditampilkan.
    """
    is_video = record.get("tipe") == "video"
    kelompok: dict = {}
    jumlah_hitung = 0

    for item in record.get("deteksi_list") or []:
        # Menghapus akhiran "#n" milik format record lama.
        nama = re.sub(
            r"\s*#\d+\s*$",
            "",
            str(item.get("nama", "")),
        ).strip()

        kunci = _LABEL_KE_KUNCI.get(nama)
        jumlah = item.get("jumlah", 1) or 0
        confidence = item.get("confidence") or 0
        jumlah_hitung += jumlah

        grup = kelompok.setdefault(
            kunci or nama,
            {
                "kunci": kunci,
                "label": CLASS_LABEL.get(kunci, nama),
                "warna": CLASS_COLORS.get(kunci, "#6C757D"),
                "sehat": kunci == "sehat",
                "jumlah": 0,
                "confidence": 0,
                "frame_terdeteksi": None,
                "conf_rata": None,
            },
        )
        grup["jumlah"] += jumlah
        grup["confidence"] = max(grup["confidence"], confidence)

        if item.get("frame_terdeteksi") is not None:
            grup["frame_terdeteksi"] = item["frame_terdeteksi"]
        if item.get("confidence_rata") is not None:
            grup["conf_rata"] = item["confidence_rata"]

    ringkasan = _urutkan_deteksi(kelompok.values())

    # Daftar per objek (satu baris per kotak deteksi) untuk gambar.
    daftar_deteksi = []
    if not is_video:
        for item in _urutkan_deteksi(
            record.get("deteksi_list") or []
        ):
            nama = re.sub(
                r"\s*#\d+\s*$",
                "",
                str(item.get("nama", "")),
            ).strip()
            daftar_deteksi.append(
                {
                    "label": nama,
                    "confidence": item.get("confidence") or 0,
                }
            )
    terdeteksi = {g["kunci"] for g in ringkasan if g["kunci"]}

    total_objects = record.get("jumlah_total")
    if total_objects is None:
        total_objects = jumlah_hitung

    iv = record.get("info_video") or {}
    info_video = None

    if is_video and iv:
        info_video = {
            "durasi_detik": iv.get("durasi"),
            "frame_dianalisis": iv.get("frame_diproses"),
            "frame_total": iv.get("frame_total"),
            "stride": iv.get("stride", 1),
            "fps_sampel": round(
                iv.get("fps", 0) / max(1, iv.get("stride", 1)),
                2,
            ),
            "rata_waktu_model_ms": iv.get("rata_waktu_model_ms"),
            "fps_pemrosesan": iv.get("fps_pemrosesan"),
        }

    gambar_hasil = record.get("gambar_hasil")

    return {
        "id": record.get("id"),
        "is_video": is_video,
        "timestamp": record.get("waktu"),
        "video_url": _url_static(gambar_hasil) if is_video else "",
        "image_url": _url_static(
            record.get("thumbnail") if is_video else gambar_hasil
        ),
        "info_video": info_video,
        "ringkasan": ringkasan,
        "daftar_deteksi": daftar_deteksi,
        "total_objects": total_objects,
        "waktu_proses_ms": record.get("waktu_proses_ms"),
        "recommendations": [
            {
                "class_name": CLASS_DATA[k]["nama"],
                "saran": CLASS_SARAN[k],
                "sumber": CLASS_DATA[k]["sumber_saran"],
            }
            for k in CLASS_ORDER
            if k in terdeteksi
        ],
    }


def sumber_saran_untuk(recommendations: list) -> str:
    """Sumber yang dikutip pada halaman, hanya dari saran yang tampil.

    Kelas dengan sumber_saran None (saran umum) tidak menambah kutipan.
    """
    sumber = []
    for r in recommendations:
        if r["sumber"] and r["sumber"] not in sumber:
            sumber.append(r["sumber"])
    return "; ".join(sumber)


def tampilkan_error(
    pesan: str,
    status: int = 400,
    tab: Optional[str] = None,
    level: str = "danger",
):
    """Menampilkan pesan kesalahan pada halaman deteksi."""
    return (
        render_template(
            "klasifikasi.html",
            error=pesan,
            error_level=level,
            active_tab=tab,
        ),
        status,
    )


def halaman_hasil(
    record: dict,
    peringatan: Optional[str] = None,
):
    """Menampilkan hasil berdasarkan record riwayat."""
    t = untuk_tampilan(record)

    if (
        peringatan is None
        and t["is_video"]
        and (record.get("info_video") or {}).get("h264") is False
    ):
        peringatan = (
            "Video hasil tidak dikonversi ke H.264 "
            "(ffmpeg tidak ditemukan atau konversi gagal), "
            "sehingga mungkin tidak dapat diputar di browser."
        )

    return render_template(
        "klasifikasi.html",
        error=peringatan,
        error_level="warning",
        active_tab="video" if t["is_video"] else None,
        result_image=None if t["is_video"] else t["image_url"],
        result_video=t["video_url"] or None,
        video_info=t["info_video"],
        ringkasan=t["ringkasan"],
        daftar_deteksi=t["daftar_deteksi"],
        total_objects=t["total_objects"],
        waktu_proses_ms=t["waktu_proses_ms"],
        recommendations=t["recommendations"],
        sumber_saran=sumber_saran_untuk(t["recommendations"]),
    )


def selesai(
    hasil: HasilDeteksi,
):
    """Menyimpan hasil deteksi ke riwayat."""
    record = hasil.tampilkanHasil()

    try:
        for lama in RIWAYAT.simpan(record):
            hapus_file_riwayat(lama)
    except Exception:
        logger.exception("Gagal menyimpan riwayat.")
        return halaman_hasil(
            record,
            peringatan="Hasil ditampilkan, tetapi riwayat gagal disimpan.",
        )

    return redirect(
        url_for(
            "hasil_klasifikasi",
            record_id=record["id"],
        )
    )


# =========================================================
# ERROR HANDLER
# =========================================================

@app.errorhandler(413)
def file_terlalu_besar(_error):
    return tampilkan_error(
        (
            "Ukuran file terlalu besar. "
            f"Batas maksimal unggahan {MAX_VIDEO_BYTES // MB} MB."
        ),
        413,
    )


# =========================================================
# HOME
# =========================================================

@app.route("/", methods=["GET"])
def index():
    return render_template("home.html")


# =========================================================
# HEALTH CHECK
# =========================================================

@app.route("/health", methods=["GET"])
def health():
    """Pemeriksaan status aplikasi dan model."""
    siap = detector is not None and video_processor is not None

    payload = {
        "status": "ok" if siap else "model_tidak_tersedia",
        "model_siap": siap,
        "pesan": model_error,
        "ffmpeg": bool(cari_ffmpeg()),
        "confidence_threshold": CONFIDENCE_THRESHOLD,
        "iou_threshold": IOU_THRESHOLD,
        "image_size": IMAGE_SIZE,
        "nms": "class-wise",
        "video_frame_stride": VIDEO_FRAME_STRIDE,
        "kelas_model": detector.class_names if siap else None,
        "kelas_config": CLASS_ORDER,
    }

    if not IS_PRODUCTION:
        payload["model_path"] = str(MODEL_PATH)

    return jsonify(payload), 200 if siap else 503


# =========================================================
# IMAGE DETECTION
# =========================================================

@app.route(
    "/klasifikasi",
    methods=["GET", "POST"],
)
def predict():
    if request.method == "GET":
        return render_template("klasifikasi.html")

    if detector is None:
        return tampilkan_error(
            model_error or "Model deteksi belum tersedia.",
            503,
        )

    file = request.files.get("file")

    if file is not None and file.filename:
        # Unggah gambar.
        if ekstensi(file.filename) not in ALLOWED_IMAGE_EXTENSIONS:
            return tampilkan_error(
                f"Format file tidak didukung. Gunakan {_FORMAT_GAMBAR}."
            )

        data = file.read()
        if len(data) > MAX_IMAGE_BYTES:
            return tampilkan_error(
                (
                    "Ukuran gambar terlalu besar. "
                    f"Maksimal {MAX_IMAGE_BYTES // MB} MB."
                )
            )
    elif request.form.get("image_data"):
        # Kamera langsung.
        try:
            data = decode_data_url(request.form["image_data"])
        except ValueError as error:
            return tampilkan_error(str(error))
        if len(data) > MAX_IMAGE_BYTES:
            return tampilkan_error(
                (
                    "Ukuran foto kamera terlalu besar. "
                    f"Maksimal {MAX_IMAGE_BYTES // MB} MB."
                )
            )
    else:
        return tampilkan_error("Pilih gambar terlebih dahulu.")

    record_id = buat_id("gambar")
    result_filename = f"hasil_{record_id}.jpg"

    try:
        citra = CitraKakao(id=record_id)
        citra.loadFromBytes(data)
        IMAGE_PROCESSOR.preprocessing(citra)
        waktu: dict = {}
        detections = detector.detect(citra.imageFile, waktu)
        gambar_hasil = anotasi_deteksi(
            citra.imageFile,
            detections,
            CLASS_COLORS,
            CLASS_LABEL,
        )

        if not cv2.imwrite(
            str(RESULT_FOLDER / result_filename),
            gambar_hasil,
        ):
            raise RuntimeError("Gagal menyimpan gambar hasil.")
    except ValueError as error:
        return tampilkan_error(str(error))
    except Exception:
        logger.exception("Gagal memproses gambar.")
        hapus_file_aman(RESULT_FOLDER, result_filename)
        return tampilkan_error(
            (
                "Gambar tidak dapat diproses. "
                "Periksa format gambar dan log aplikasi."
            ),
            500,
        )

    deteksi_list = _urutkan_deteksi(
        {
            "nama": CLASS_LABEL[d.className],
            "jumlah": 1,
            "confidence": round(d.confidence * 100, 1),
        }
        for d in detections
    )

    return selesai(
        HasilDeteksi(
            id=record_id,
            tipe="gambar",
            gambarHasil=f"results/{result_filename}",
            deteksiList=deteksi_list,
            jumlahTotal=len(deteksi_list),
            waktuProsesMs=waktu,
        )
    )


# =========================================================
# VIDEO DETECTION
# =========================================================

@app.route(
    "/klasifikasi-video",
    methods=["POST"],
)
def predict_video():
    """Deteksi video menggunakan YOLOv8 per frame tanpa tracking."""
    def gagal(
        pesan: str,
        status: int = 400,
    ):
        return tampilkan_error(pesan, status, tab="video")

    file = request.files.get("video")
    if file is None or not file.filename:
        return gagal("Pilih video terlebih dahulu.")

    if detector is None:
        return gagal(
            model_error or "Model deteksi belum tersedia.",
            503,
        )

    if video_processor is None:
        return gagal("Pemroses video belum tersedia.", 503)

    ext = ekstensi(file.filename)
    if ext not in ALLOWED_VIDEO_EXTENSIONS:
        return gagal(
            f"Format video tidak didukung. Gunakan {_FORMAT_VIDEO}."
        )

    if not VIDEO_SLOT.acquire(blocking=False):
        return gagal(
            (
                "Server sedang memproses video lain. "
                "Coba lagi beberapa saat."
            ),
            503,
        )

    record_id = buat_id("video")
    upload_name = f"{record_id}.{ext}"
    upload_path = UPLOAD_FOLDER / upload_name
    result_filename = f"hasil_{record_id}.mp4"
    thumb_filename = f"hasil_{record_id}.jpg"

    try:
        try:
            file.save(upload_path)
        except OSError:
            logger.exception("Gagal menyimpan video unggahan.")
            return gagal(
                (
                    "Video gagal disimpan di server. "
                    "Periksa ruang penyimpanan."
                ),
                500,
            )

        if upload_path.stat().st_size > MAX_VIDEO_BYTES:
            return gagal(
                (
                    "Ukuran video terlalu besar. "
                    f"Maksimal {MAX_VIDEO_BYTES // MB} MB."
                )
            )

        try:
            hasil_kelas, info = video_processor.proses(
                upload_path,
                RESULT_FOLDER / result_filename,
            )
        except VideoTidakValid as error:
            hapus_file_aman(RESULT_FOLDER, result_filename)
            hapus_file_aman(RESULT_FOLDER, thumb_filename)
            return gagal(str(error))
        except Exception:
            logger.exception("Gagal memproses video.")
            hapus_file_aman(RESULT_FOLDER, result_filename)
            hapus_file_aman(RESULT_FOLDER, thumb_filename)
            return gagal(
                (
                    "Video tidak dapat diproses. "
                    "Pastikan file valid dan tidak rusak."
                ),
                500,
            )
    finally:
        hapus_file_aman(UPLOAD_FOLDER, upload_name)
        VIDEO_SLOT.release()

    deteksi_list = _urutkan_deteksi(
        {
            "nama": CLASS_LABEL[k.className],
            "jumlah": k.maksPerFrame,
            "confidence": round(k.confidenceTertinggi * 100, 1),
            "confidence_rata": round(k.confidenceRata * 100, 1),
            "frame_terdeteksi": k.frameTerdeteksi,
        }
        for k in hasil_kelas
    )

    return selesai(
        HasilDeteksi(
            id=record_id,
            tipe="video",
            gambarHasil=f"results/{result_filename}",
            deteksiList=deteksi_list,
            jumlahTotal=info["maks_objek_frame"],
            infoVideo=info,
            thumbnail=(
                f"results/{thumb_filename}"
                if info["thumbnail"]
                else None
            ),
        )
    )


# =========================================================
# RESULT PAGE
# =========================================================

@app.route(
    "/klasifikasi/<record_id>",
    methods=["GET"],
)
def hasil_klasifikasi(record_id):
    """Menampilkan hasil berdasarkan ID riwayat."""
    record = RIWAYAT.cari(record_id)
    if record is None:
        return tampilkan_error(
            (
                "Hasil deteksi tidak ditemukan. "
                "Mungkin sudah dihapus dari riwayat."
            ),
            404,
        )

    return halaman_hasil(record)


# =========================================================
# HISTORY
# =========================================================

@app.route(
    "/riwayat",
    methods=["GET"],
)
def history():
    """Menampilkan riwayat deteksi terbaru dengan paginasi."""
    status = request.args.get("status")
    if status not in _STATUS_RIWAYAT:
        status = None

    semua = list(reversed(RIWAYAT.ambilSemua()))
    total = len(semua)
    total_halaman = max(1, math.ceil(total / RIWAYAT_PER_HALAMAN))

    halaman = request.args.get("halaman", 1, type=int) or 1
    halaman = min(max(1, halaman), total_halaman)

    mulai = (halaman - 1) * RIWAYAT_PER_HALAMAN
    potongan = semua[mulai:mulai + RIWAYAT_PER_HALAMAN]

    return render_template(
        "riwayat.html",
        history_log=[untuk_tampilan(r) for r in potongan],
        status=status,
        total=total,
        halaman=halaman,
        total_halaman=total_halaman,
    )


@app.route(
    "/riwayat/hapus/<item_id>",
    methods=["POST"],
)
def delete_history(item_id):
    """Menghapus satu riwayat beserta file hasilnya."""
    if not _csrf_valid():
        return redirect(url_for("history", status="ditolak"))

    record = RIWAYAT.hapus(item_id)
    if record is None:
        return redirect(
            url_for(
                "history",
                status="tidak-ditemukan",
            )
        )

    hapus_file_riwayat(record)
    return redirect(
        url_for(
            "history",
            status="dihapus",
        )
    )


@app.route(
    "/riwayat/hapus-semua",
    methods=["POST"],
)
def clear_history():
    """Menghapus semua riwayat beserta file hasilnya."""
    if not _csrf_valid():
        return redirect(url_for("history", status="ditolak"))

    for record in RIWAYAT.kosongkan():
        hapus_file_riwayat(record)

    return redirect(
        url_for(
            "history",
            status="semua",
        )
    )


# =========================================================
# INFORMATION
# =========================================================

@app.route(
    "/info",
    methods=["GET"],
)
def info():
    return render_template(
        "info.html",
        info_kelas=INFO_KELAS,
    )


# =========================================================
# MAIN
# =========================================================

if __name__ == "__main__":
    app.run(
        host="0.0.0.0",
        port=int(os.getenv("PORT", "5000")),
        debug=False,
        use_reloader=False,
        threaded=True,
    )
