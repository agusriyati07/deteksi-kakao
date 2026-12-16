"""
config.py
Pusat konfigurasi: path, parameter model, batas file, dan data referensi kelas kakao.
"""
import os
from pathlib import Path


def _env_int(name: str, default: int) -> int:
    """Membaca environment variable bertipe integer dengan nilai cadangan."""
    try:
        return int(os.getenv(name, default))
    except (TypeError, ValueError):
        return default


# =========================================================
# KONFIGURASI LINGKUNGAN
# =========================================================
# "production" mewajibkan SECRET_KEY dari environment variable.
# Model yang nama kelasnya tidak sinkron dengan CLASS_ORDER selalu
# ditolak di semua lingkungan (lihat app.muat_model).
APP_ENV = os.getenv("APP_ENV", "development").strip().lower()
IS_PRODUCTION = APP_ENV == "production"

# =========================================================
# PATH
# =========================================================
BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = Path(os.getenv("MODEL_PATH", BASE_DIR / "models" / "best.pt"))

# KONFIGURASI MODEL
IMAGE_SIZE = 640
CONFIDENCE_THRESHOLD = 0.35
IOU_THRESHOLD = 0.7

# =========================================================
# KONFIGURASI FILE
# =========================================================
ALLOWED_IMAGE_EXTENSIONS = {"png", "jpg", "jpeg"}
ALLOWED_VIDEO_EXTENSIONS = {"mp4"}

MAX_IMAGE_BYTES = _env_int("MAX_IMAGE_MB", 20) * 1024 * 1024
MAX_VIDEO_BYTES = _env_int("MAX_VIDEO_MB", 200) * 1024 * 1024
MAX_PIXELS = 40_000_000  # +-120 MB RAM saat didekode

# Jumlah riwayat yang disimpan; 0 berarti tanpa batas.
RIWAYAT_MAKS = _env_int("RIWAYAT_MAKS", 0)
# Jumlah kartu riwayat per halaman.
RIWAYAT_PER_HALAMAN = max(1, _env_int("RIWAYAT_PER_HALAMAN", 12))

# =========================================================
# KONFIGURASI VIDEO UNGGAHAN
# =========================================================
# Batas durasi hanya melindungi server dari beban berlebih. Tentukan nilainya
# dari benchmark waktu proses per frame pada hosting yang dipakai.
VIDEO_MAX_DURATION = _env_int("VIDEO_MAX_DURATION", 60)

# 1 = setiap frame diproses. Jika n > 1, hanya frame ke-0, n, 2n, ... yang
# dideteksi DAN ditulis ke video hasil dengan FPS = FPS asli / n, sehingga
# setiap frame hasil memuat deteksinya sendiri. Catat nilai yang dipakai.
VIDEO_FRAME_STRIDE = max(1, _env_int("VIDEO_FRAME_STRIDE", 1))
VIDEO_MAX_SIDE = 1280
FFMPEG_TIMEOUT = 600  # batas waktu konversi H.264 (detik)

# =========================================================
# SUMBER SARAN
# =========================================================
SARAN_SUMBER = (
    "Maryani, Y., & Daniati, C. (2019). "
    "Buku Saku Hama dan Penyakit Tanaman Kakao. "
    "Direktorat Perlindungan Perkebunan, "
    "Direktorat Jenderal Perkebunan, "
    "Kementerian Pertanian."
)


# =========================================================
# DATA KELAS
# =========================================================
# "ciri"          : ciri yang tampak pada permukaan buah (dasar deteksi).
# "ciri_tambahan" : informasi yang tidak dapat dilihat model.
# "sumber_saran"  : sumber saran kelas tersebut (None = saran umum).
CLASS_DATA = {
    "sehat": {
        "nama": "Buah Kakao Sehat",
        "label": "Buah Sehat",
        "kategori": "Normal",
        "nama_ilmiah": "-",
        "gambar": "sehat.png",
        "posisi": "center 40%",
        "warna": "#3F5C3E",
        "ciri": [
            "Buah tidak menunjukkan gejala serangan hama maupun penyakit.",
            "Permukaan kulit buah tidak menunjukkan bercak, lubang gerekan, atau bekas tusukan.",
            "Buah memiliki kondisi fisik yang normal tanpa menunjukkan gejala kerusakan.",
        ],
        "ciri_tambahan": [],
        # VERIFIKASI: jika saran ini tidak ada di buku Maryani & Daniati (2019),
        # biarkan None (tampil sebagai saran umum) atau isi sumber lain.
        "sumber_saran": None,
        "saran": [
            "Tidak diperlukan tindakan pengendalian khusus untuk buah ini.",
            "Pertahankan kesehatan tanaman dengan pemupukan berimbang dan penyiraman yang cukup.",
            "Lakukan pemangkasan rutin untuk menjaga sirkulasi udara dan cahaya matahari yang optimal.",
            "Tetap lakukan pemantauan berkala agar gejala serangan hama atau penyakit dapat dideteksi sejak dini.",
        ],
    },
    "busuk buah": {
        "nama": "Busuk Buah",
        "label": "Busuk Buah",
        "kategori": "Penyakit",
        "nama_ilmiah": "Phytophthora palmivora",
        "gambar": "busuk.jpeg",
        "posisi": "center 40%",
        "warna": "#7A2E2E",
        "ciri": [
            (
                "Buah yang terinfeksi menunjukkan gejala busuk basah "
                "berwarna cokelat kehitaman dengan batas yang tegas. "
                "Infeksi dapat dimulai dari ujung, pangkal, maupun bagian tengah buah."
            ),
            (
                "Bercak berwarna cokelat berkembang dengan cepat sehingga "
                "dalam beberapa hari seluruh permukaan buah dapat menjadi "
                "busuk, basah, dan berwarna cokelat kehitaman."
            ),
            (
                "Pada kondisi lembap, permukaan buah dapat ditumbuhi serbuk "
                "berwarna putih yang merupakan spora Phytophthora palmivora "
                "dan dapat bercampur dengan jamur sekunder."
            ),
        ],
        "ciri_tambahan": [],
        "sumber_saran": SARAN_SUMBER,
        "saran": [
            (
                "Melakukan sanitasi dengan memetik seluruh buah yang busuk "
                "saat pemangkasan atau panen, serta mengumpulkan buah yang "
                "jatuh untuk kemudian dikubur dengan kedalaman minimal 30 cm."
            ),
            (
                "Melakukan pemangkasan tanaman kakao dan pohon pelindung "
                "untuk mengurangi kelembapan kebun."
            ),
            # VERIFIKASI: dosis dan volume semprot sama persis dengan sumber.
            (
                "Menyemprotkan jamur Trichoderma spp. pada buah kakao sehat "
                "sebagai tindakan preventif dengan dosis 2 kg/ha biakan padat "
                "dan volume semprot 500 l/ha."
            ),
            # VERIFIKASI: kemungkinan salah salin; tulis kepanjangan MS dan APH
            # sesuai sumber (dugaan: Metabolit Sekunder, Agens Pengendali Hayati).
            (
                "Melakukan aplikasi MS untuk meningkatkan APH "
                "dan vigor tanaman."
            ),
            (
                "Menanam varietas atau klon yang toleran, seperti DRC 16, "
                "atau klon berproduksi tinggi seperti ICCRI 03, ICCRI 04, "
                "BL 50, maupun klon unggul lokal."
            ),
        ],
    },
    "penggerek buah": {
        "nama": "Penggerek Buah",
        "label": "Penggerek Buah",
        "kategori": "Hama",
        "nama_ilmiah": "PBK / Conopomorpha cramerella",
        "gambar": "penggerek.jpg",
        "posisi": "center 40%",
        "warna": "#8C4A2F",
        "ciri": [
            (
                "Buah yang terserang menunjukkan gejala masak awal "
                "dengan warna yang tidak merata berupa belang kuning dan hijau."
            ),
            "Pada permukaan kulit buah terdapat lubang gerekan kecil.",
        ],
        # Ciri berikut tidak terlihat dari luar buah, sehingga bukan dasar deteksi.
        "ciri_tambahan": [
            "Bekas gerekan larva dapat terlihat ketika buah dibelah.",
            (
                "Larva yang masuk ke dalam buah kakao memakan bagian plasenta "
                "sehingga menyebabkan biji tidak terbentuk secara sempurna."
            ),
            (
                "Biji kakao berukuran kecil, tidak bernas, berwarna kehitaman, "
                "dan saling melekat satu dengan lainnya."
            ),
        ],
        "sumber_saran": SARAN_SUMBER,
        "saran": [
            (
                "Melakukan pemangkasan pemeliharaan secara berkala 3–4 kali "
                "dalam setahun untuk mengurangi kelembapan dan meningkatkan "
                "masuknya cahaya matahari ke lahan pertanaman."
            ),
            (
                "Melakukan pemupukan berimbang N, P, dan K dengan dosis sesuai "
                "anjuran atau menggunakan pupuk organik yang ditaburkan di "
                "sekeliling tanaman sekitar 50 cm dari tanaman."
            ),
            (
                "Melakukan panen sering dengan interval 4–7 hari sekali yang "
                "diikuti dengan sanitasi. Buah yang dipanen dibawa ke tempat "
                "penampungan hasil, kemudian segera dibelah dan diambil bijinya."
            ),
            (
                "Melakukan sanitasi kebun dengan mengambil semua buah yang "
                "terserang PBK dari pohon, sisa buah yang jatuh atau tercecer, "
                "serta mengumpulkan serasah daun di bawah pohon."
            ),
            (
                "Melakukan penyarungan buah menggunakan kantong plastik pada "
                "buah muda berukuran 8–15 cm. Dasar kantong dibiarkan terbuka "
                "sebagai ventilasi untuk mengatur kelembapan buah."
            ),
            (
                "Memanfaatkan semut hitam sebagai musuh alami imago PBK. "
                "Sarang dapat dibuat dari lipatan daun kelapa atau daun kakao "
                "yang digantungkan pada cabang."
            ),
            # VERIFIKASI: tulis kepanjangan MS dan APH sesuai sumber.
            (
                "Melakukan aplikasi MS APH dengan cara infus akar "
                "untuk meningkatkan vigor tanaman."
            ),
            (
                "Melakukan peremajaan atau rehabilitasi kebun yang sudah rusak "
                "dengan menggunakan klon kakao yang toleran terhadap PBK."
            ),
            (
                "Menggunakan insektisida sebagai alternatif terakhir pada "
                "kondisi eksplosi secara bijaksana dan sesuai dengan izin "
                "serta rekomendasi yang berlaku."
            ),
        ],
    },
    "kepik pengisap": {
        "nama": "Kepik Pengisap",
        "label": "Kepik Pengisap",
        "kategori": "Hama",
        "nama_ilmiah": "Helopeltis sp.",
        "gambar": "kepik.png",
        "posisi": "center 40%",
        "warna": "#C08A34",
        "ciri": [
            (
                "Pada permukaan buah terdapat bercak bekas tusukan "
                "berwarna cokelat kehitaman."
            ),
            (
                "Serangan pada buah muda berukuran sekitar 8 cm dapat "
                "menyebabkan buah menjadi kering dan mati."
            ),
            (
                "Buah yang masih dapat berkembang setelah terserang "
                "menunjukkan permukaan kulit yang retak dan berkerut."
            ),
        ],
        # Gejala pada pucuk/ranting tidak terlihat pada citra buah.
        "ciri_tambahan": [
            (
                "Serangan pada pucuk menyebabkan pucuk layu dan mati, "
                "sedangkan ranting menjadi kering dan meranggas."
            ),
        ],
        "sumber_saran": SARAN_SUMBER,
        "saran": [
            (
                "Memanfaatkan semut hitam (Dolichoderus thoracicus). "
                "Populasinya dapat ditingkatkan dengan pemasangan sarang buatan "
                "dari daun kakao kering atau daun kelapa."
            ),
            # VERIFIKASI: dosis dan volume semprot sama persis dengan sumber.
            (
                "Memanfaatkan APH Beauveria bassiana dengan dosis "
                "1–1,5 kg biakan padat/ha atau 50–100 g spora/ha "
                "dengan volume semprot 500 l/ha."
            ),
            # VERIFIKASI: tulis kepanjangan MS sesuai sumber.
            (
                "Melakukan aplikasi MS dengan cara infus akar "
                "untuk meningkatkan vigor tanaman."
            ),
            (
                "Melakukan penyemprotan pestisida nabati berupa ekstrak "
                "daun mimba, tembakau, babadotan, sirsak, dan bahan "
                "nabati lainnya dengan konsentrasi 2,5–5%."
            ),
            (
                "Penyemprotan insektisida kimia digunakan sebagai pilihan "
                "terakhir apabila intensitas serangan Helopeltis sp. berat "
                "dan harus menggunakan produk yang terdaftar."
            ),
        ],
    },
}

# =========================================================
# DATA TURUNAN
# =========================================================
# CLASS_ORDER: daftar kelas penelitian dan urutan TAMPILAN saran.
# Indeks kelas model (0-3) TIDAK ditentukan di sini, tetapi oleh
# model.names pada best.pt (berasal dari data.yaml saat pelatihan).
CLASS_ORDER = [
    "penggerek buah",
    "kepik pengisap",
    "busuk buah",
    "sehat",
]
CLASS_LABEL = {key: data["label"] for key, data in CLASS_DATA.items()}
CLASS_COLORS = {key: data["warna"] for key, data in CLASS_DATA.items()}
CLASS_SARAN = {key: data["saran"] for key, data in CLASS_DATA.items()}
INFO_KELAS = [
    {
        "key": key,
        "nama": data["nama"],
        "kategori": data["kategori"],
        "nama_ilmiah": data["nama_ilmiah"],
        "gambar": data["gambar"],
        "posisi": data["posisi"],
        "ciri": data["ciri"],
        "ciri_tambahan": data["ciri_tambahan"],
    }
    for key, data in CLASS_DATA.items()
]
