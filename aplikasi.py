import streamlit as st
import heapq
import math
import time
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Polygon, Circle
from matplotlib.lines import Line2D

# ==========================================
# KONFIGURASI HALAMAN & GAYA TAMPILAN
# ==========================================
st.set_page_config(
    page_title="Smart City AI Route Engine",
    page_icon="🏙️",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .block-container { padding-top: 1.2rem; padding-bottom: 2rem; }
    div[data-testid="stMetric"] {
        background: linear-gradient(135deg, #161b22 0%, #1c2331 100%);
        border: 1px solid #30363d;
        padding: 12px 16px;
        border-radius: 12px;
        box-shadow: 0 4px 12px rgba(0,0,0,0.25);
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# ==========================================
# DATA SPASIAL KOTA (14 LANDMARK & ZONA)
# ==========================================
CITY_NODES = {
    "Bandara Internasional": {"pos": (0.8, 6.2), "tipe": "transport", "zona": "Barat Laut"},
    "Kawasan Industri Barat": {"pos": (1.0, 3.6), "tipe": "industri", "zona": "Barat"},
    "Pelabuhan Logistik": {"pos": (1.2, 1.0), "tipe": "transport", "zona": "Barat Daya"},
    "Kampus Utama": {"pos": (3.2, 5.8), "tipe": "publik", "zona": "Utara"},
    "Perumahan Hijau": {"pos": (3.0, 3.8), "tipe": "hunian", "zona": "Tengah Barat"},
    "Stasiun Sentral": {"pos": (3.4, 1.6), "tipe": "transport", "zona": "Selatan"},
    "Taman Kota": {"pos": (5.4, 4.9), "tipe": "taman", "zona": "Pusat"},
    "CBD / Pusat Bisnis": {"pos": (5.6, 3.1), "tipe": "bisnis", "zona": "Pusat"},
    "Pasar Induk": {"pos": (5.5, 1.1), "tipe": "bisnis", "zona": "Selatan"},
    "RS Umum Pusat": {"pos": (7.8, 6.0), "tipe": "publik", "zona": "Timur Laut"},
    "Stadion Metropolitan": {"pos": (8.0, 4.0), "tipe": "publik", "zona": "Timur"},
    "Sentra Kuliner": {"pos": (7.9, 2.0), "tipe": "bisnis", "zona": "Tenggara"},
    "Terminal Terpadu": {"pos": (10.2, 5.2), "tipe": "transport", "zona": "Timur Jauh"},
    "Gudang Distribusi Timur": {"pos": (10.3, 1.8), "tipe": "industri", "zona": "Timur Jauh"},
}

# Format Edge: (u, v, jarak_km, jenis_jalan, rawan_banjir, sensitif_macet)
CITY_EDGES = [
    ("Bandara Internasional", "Kampus Utama", 3.4, "tol", False, False),
    ("Bandara Internasional", "Kawasan Industri Barat", 3.1, "arteri", False, True),
    ("Kawasan Industri Barat", "Perumahan Hijau", 2.4, "kota", False, True),
    ("Kawasan Industri Barat", "Pelabuhan Logistik", 3.2, "arteri", True, True),
    ("Pelabuhan Logistik", "Stasiun Sentral", 2.8, "arteri", True, True),
    ("Kampus Utama", "Perumahan Hijau", 2.3, "kota", False, False),
    ("Kampus Utama", "Taman Kota", 2.8, "arteri", False, True),
    ("Kampus Utama", "RS Umum Pusat", 5.2, "tol", False, False),
    ("Perumahan Hijau", "Stasiun Sentral", 2.5, "kota", False, True),
    ("Perumahan Hijau", "CBD / Pusat Bisnis", 3.0, "arteri", False, True),
    ("Stasiun Sentral", "Pasar Induk", 2.4, "kota", True, True),
    ("Stasiun Sentral", "CBD / Pusat Bisnis", 2.9, "arteri", False, True),
    ("Taman Kota", "CBD / Pusat Bisnis", 2.1, "kota", False, False),
    ("Taman Kota", "RS Umum Pusat", 3.1, "arteri", False, True),
    ("CBD / Pusat Bisnis", "Pasar Induk", 2.3, "kota", True, True),
    ("CBD / Pusat Bisnis", "Stadion Metropolitan", 2.9, "arteri", False, True),
    ("CBD / Pusat Bisnis", "Sentra Kuliner", 2.8, "kota", False, True),
    ("Pasar Induk", "Sentra Kuliner", 2.9, "arteri", True, True),
    ("RS Umum Pusat", "Stadion Metropolitan", 2.3, "kota", False, False),
    ("RS Umum Pusat", "Terminal Terpadu", 3.0, "tol", False, False),
    ("Stadion Metropolitan", "Sentra Kuliner", 2.2, "kota", False, True),
    ("Stadion Metropolitan", "Terminal Terpadu", 2.9, "arteri", False, True),
    ("Sentra Kuliner", "Gudang Distribusi Timur", 3.1, "arteri", False, True),
    ("Terminal Terpadu", "Gudang Distribusi Timur", 3.8, "tol", False, False),
    ("Pelabuhan Logistik", "Pasar Induk", 4.9, "tol", False, False),
]

# ==========================================
# FUNGSI PERHITUNGAN BOBOT DINAMIS & AI
# ==========================================
def hitung_faktor_jam(jam):
    """Menghitung pengali kemacetan berdasarkan jam operasional kota."""
    if 7 <= jam <= 9:
        return 1.85, "Jam Sibuk Pagi (Padat)"
    elif 16 <= jam <= 19:
        return 2.10, "Jam Pulang Kerja (Macet Parah)"
    elif 12 <= jam <= 13:
        return 1.35, "Jam Istirahat Siang (Ramai)"
    elif 22 <= jam or jam <= 5:
        return 0.85, "Dini Hari / Malam (Sangat Lancar)"
    return 1.0, "Jam Normal (Lancar)"


def bangun_graf_kota(mode_optimasi, jam, cuaca, ruas_blokir_manual):
    """Membangun graf berbobot sesuai kondisi lalu lintas, cuaca, dan tujuan AI."""
    graf = {n: {} for n in CITY_NODES}
    detail_ruas = []
    faktor_jam, _ = hitung_faktor_jam(jam)

    for u, v, jarak, jenis, rawan_banjir, sensitif_macet in CITY_EDGES:
        nama_ruas = f"{u} ↔ {v}"

        # Cek penutupan manual atau banjir saat hujan badai
        if nama_ruas in ruas_blokir_manual:
            detail_ruas.append((u, v, jarak, 0, jenis, "blocked_manual"))
            continue
        if cuaca == "Hujan Badai (Banjir Titik Rendah)" and rawan_banjir:
            detail_ruas.append((u, v, jarak, 0, jenis, "blocked_flood"))
            continue

        # Kecepatan dasar (km/jam)
        kecepatan = 80.0 if jenis == "tol" else (48.0 if jenis == "arteri" else 35.0)

        # Dampak jam sibuk & hujan pada kecepatan
        pengali_hambatan = 1.0
        if sensitif_macet and faktor_jam > 1.0:
            pengali_hambatan *= faktor_jam
        if cuaca == "Hujan Ringan":
            pengali_hambatan *= 1.2
        elif cuaca == "Hujan Badai (Banjir Titik Rendah)":
            pengali_hambatan *= 1.45

        kecepatan_aktual = max(12.0, kecepatan / pengali_hambatan)
        waktu_menit = (jarak / kecepatan_aktual) * 60.0
        biaya_eco = jarak * (0.85 if jenis == "tol" else 1.0) * (1.0 + (pengali_hambatan - 1.0) * 0.45)

        if mode_optimasi == "Rute Terpendek (Jarak - km)":
            bobot = round(jarak, 2)
        elif mode_optimasi == "Rute Tercepat (Waktu - Menit)":
            bobot = round(waktu_menit, 2)
        else:
            bobot = round(biaya_eco, 2)

        status_lalin = "macet" if pengali_hambatan >= 1.65 else ("padat" if pengali_hambatan >= 1.25 else "lancar")
        graf[u][v] = {"bobot": bobot, "jarak": jarak, "waktu": round(waktu_menit, 1), "eco": round(biaya_eco, 2)}
        graf[v][u] = {"bobot": bobot, "jarak": jarak, "waktu": round(waktu_menit, 1), "eco": round(biaya_eco, 2)}
        detail_ruas.append((u, v, jarak, bobot, jenis, status_lalin))

    return graf, detail_ruas


def heuristik(a, b, mode_optimasi):
    """Fungsi heuristik h(n) admissible untuk A* dan Greedy Search."""
    x1, y1 = CITY_NODES[a]["pos"]
    x2, y2 = CITY_NODES[b]["pos"]
    dist_euclid = math.hypot(x2 - x1, y2 - y1) * 1.15
    if mode_optimasi == "Rute Tercepat (Waktu - Menit)":
        return round((dist_euclid / 80.0) * 60.0, 2)
    elif mode_optimasi == "Eco-Routing (Hemat Energi)":
        return round(dist_euclid * 0.85, 2)
    return round(dist_euclid, 2)


def jalankan_algoritma_single(graf, awal, tujuan, algoritma, mode_optimasi):
    """Menjalankan Dijkstra (UCS), A*, atau Greedy Best-First Search."""
    t0 = time.perf_counter()
    g_score = {n: float("inf") for n in graf}
    g_score[awal] = 0.0
    sebelumnya = {n: None for n in graf}

    h_awal = heuristik(awal, tujuan, mode_optimasi)
    f_awal = 0.0 if algoritma == "Dijkstra (UCS)" else h_awal
    open_set = [(f_awal, 0.0, awal)]
    visited = set()
    urutan_eksplorasi = []
    log_rows = []

    while open_set:
        f_curr, g_curr, curr = heapq.heappop(open_set)
        if curr in visited:
            continue

        visited.add(curr)
        urutan_eksplorasi.append(curr)
        h_curr = heuristik(curr, tujuan, mode_optimasi)
        log_rows.append(
            {
                "Langkah": len(urutan_eksplorasi),
                "Titik Dievaluasi": curr,
                "Zona": CITY_NODES[curr]["zona"],
                "g(n) Biaya Riil": round(g_curr, 2),
                "h(n) Heuristik": round(h_curr, 2),
                "f(n) Prioritas": round(f_curr, 2),
            }
        )

        if curr == tujuan:
            break

        for tetangga, info in graf[curr].items():
            if tetangga in visited:
                continue
            g_baru = g_curr + info["bobot"]
            if g_baru < g_score[tetangga]:
                g_score[tetangga] = g_baru
                sebelumnya[tetangga] = curr
                h_next = heuristik(tetangga, tujuan, mode_optimasi)
                if algoritma == "Dijkstra (UCS)":
                    f_next = g_baru
                elif algoritma == "A* (A-Star)":
                    f_next = g_baru + h_next
                else:  # Greedy Best-First Search
                    f_next = h_next
                heapq.heappush(open_set, (f_next, g_baru, tetangga))

    elapsed_ms = (time.perf_counter() - t0) * 1000

    jalur = []
    node = tujuan
    while node is not None:
        jalur.insert(0, node)
        node = sebelumnya[node]

    if not jalur or jalur[0] != awal:
        return None, 0, 0, 0, urutan_eksplorasi, elapsed_ms, pd.DataFrame(log_rows)

    # Hitung akumulasi metrik riil sepanjang jalur terpilih
    total_jarak = sum(graf[jalur[i]][jalur[i + 1]]["jarak"] for i in range(len(jalur) - 1))
    total_waktu = sum(graf[jalur[i]][jalur[i + 1]]["waktu"] for i in range(len(jalur) - 1))
    total_eco = sum(graf[jalur[i]][jalur[i + 1]]["eco"] for i in range(len(jalur) - 1))

    return (
        jalur,
        round(total_jarak, 2),
        round(total_waktu, 1),
        round(total_eco, 2),
        urutan_eksplorasi,
        elapsed_ms,
        pd.DataFrame(log_rows),
    )


def rencanakan_multi_stop(graf, awal, tujuan, daftar_singgah, algoritma, mode_optimasi):
    """Menyusun urutan kunjungan titik singgah terdekat (Nearest Neighbor) lalu mencari rute tiap segmen."""
    sisa = [w for w in daftar_singgah if w not in (awal, tujuan)]
    urutan_titik = [awal]
    posisi_sekarang = awal

    while sisa:
        berikutnya = min(sisa, key=lambda kandidat: heuristik(posisi_sekarang, kandidat, mode_optimasi))
        urutan_titik.append(berikutnya)
        sisa.remove(berikutnya)
        posisi_sekarang = berikutnya
    urutan_titik.append(tujuan)

    jalur_penuh = []
    tot_j, tot_w, tot_e, tot_ms = 0.0, 0.0, 0.0, 0.0
    semua_eksplorasi = []
    semua_log = []

    for idx in range(len(urutan_titik) - 1):
        u, v = urutan_titik[idx], urutan_titik[idx + 1]
        jlr, jrk, wkt, eco, exp, ms, df_l = jalankan_algoritma_single(graf, u, v, algoritma, mode_optimasi)
        if jlr is None:
            return None, 0, 0, 0, semua_eksplorasi, tot_ms, pd.DataFrame()
        jalur_penuh.extend(jlr if idx == 0 else jlr[1:])
        tot_j += jrk
        tot_w += wkt
        tot_e += eco
        tot_ms += ms
        semua_eksplorasi.extend(exp)
        df_l["Segmen"] = f"Segmen {idx + 1}"
        semua_log.append(df_l)

    df_gabung = pd.concat(semua_log, ignore_index=True)
    df_gabung["Langkah"] = range(1, len(df_gabung) + 1)
    return jalur_penuh, round(tot_j, 2), round(tot_w, 1), round(tot_e, 2), semua_eksplorasi, tot_ms, df_gabung


# ==========================================
# HEADER & SIDEBAR KONTROL KOTA
# ==========================================
st.title("🏙️ Smart City AI Route & Logistics Engine")
st.caption(
    "Simulasi Navigasi Perkotaan Berbasis Kecerdasan Buatan: "
    "Optimasi Multi-Objektif dengan **A***, **Dijkstra (UCS)**, dan **Greedy Best-First Search**."
)

with st.sidebar:
    st.header("🛰️ Pusat Kendali Kota")

    algoritma_pilihan = st.selectbox(
        "Algoritma Pencarian AI:",
        ["A* (A-Star)", "Dijkstra (UCS)", "Greedy Best-First Search"],
        index=0,
    )

    mode_optimasi = st.selectbox(
        "Tujuan Optimasi Agen:",
        [
            "Rute Tercepat (Waktu - Menit)",
            "Rute Terpendek (Jarak - km)",
            "Eco-Routing (Hemat Energi)",
        ],
        index=0,
    )

    st.divider()
    st.subheader("📍 Rencana Perjalanan")
    daftar_nama_node = list(CITY_NODES.keys())
    titik_awal = st.selectbox("Titik Berangkat:", daftar_nama_node, index=0)
    titik_tujuan = st.selectbox("Tujuan Akhir:", daftar_nama_node, index=len(daftar_nama_node) - 1)
    titik_singgah = st.multiselect(
        "Titik Singgah (Multi-Stop):",
        [n for n in daftar_nama_node if n not in (titik_awal, titik_tujuan)],
        help="AI akan mengurutkan kunjungan titik singgah secara otomatis.",
    )

    st.divider()
    st.subheader("🌦️ Kondisi Lalu Lintas & Cuaca")
    jam_operasional = st.slider("Jam Simulasi Kota:", min_value=0, max_value=23, value=8, format="%02d:00")
    _, deskripsi_jam = hitung_faktor_jam(jam_operasional)
    st.caption(f"Status Lalu Lintas: **{deskripsi_jam}**")

    kondisi_cuaca = st.selectbox(
        "Cuaca Perkotaan:",
        ["Cerah", "Hujan Ringan", "Hujan Badai (Banjir Titik Rendah)"],
        index=0,
    )

    semua_ruas_str = [f"{u} ↔ {v}" for u, v, _, _, _, _ in CITY_EDGES]
    ruas_blokir = st.multiselect("Penutupan Jalan Darurat:", semua_ruas_str)

if titik_awal == titik_tujuan:
    st.warning("⚠️ Titik Berangkat dan Tujuan Akhir tidak boleh sama.")
    st.stop()

# Bangun graf & jalankan 3 algoritma sekaligus untuk bahan komparasi
graf_kota, detail_ruas_kota = bangun_graf_kota(mode_optimasi, jam_operasional, kondisi_cuaca, ruas_blokir)

hasil_semua_algo = {}
for algo in ["A* (A-Star)", "Dijkstra (UCS)", "Greedy Best-First Search"]:
    hasil_semua_algo[algo] = rencanakan_multi_stop(
        graf_kota, titik_awal, titik_tujuan, titik_singgah, algo, mode_optimasi
    )

jalur_aktif, tot_jarak, tot_waktu, tot_eco, explored_aktif, ms_aktif, log_aktif = hasil_semua_algo[algoritma_pilihan]

# ==========================================
# DASHBOARD METRIK UTAMA
# ==========================================
c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("Estimasi Waktu", f"{tot_waktu} mnt" if jalur_aktif else "Terputus", f"{jam_operasional:02d}:00 WIB")
c2.metric("Total Jarak", f"{tot_jarak} km" if jalur_aktif else "-", f"{len(jalur_aktif)-1} Ruas" if jalur_aktif else "0 Ruas")
c3.metric("Indeks Konsumsi Energi", f"{tot_eco} pts" if jalur_aktif else "-", "Eco Score")
c4.metric("Node Dievaluasi AI", f"{len(explored_aktif)} Titik", algoritma_pilihan)
c5.metric("Waktu Komputasi", f"{ms_aktif:.3f} ms", kondisi_cuaca.split(" ")[0])

if jalur_aktif:
    st.success(f"**Rute Rekomendasi ({algoritma_pilihan}):**  {'  ➔  '.join(jalur_aktif)}")
else:
    st.error("❌ **Akses Kota Terputus!** Kombinasi banjir dan penutupan jalan memutus seluruh rute menuju tujuan.")

# ==========================================
# TABS: PETA KOTA, BENCHMARK AI, LOG DATA
# ==========================================
tab_kota, tab_benchmark, tab_log = st.tabs(
    ["🗺️ Peta Digital Smart City", "📊 Benchmark 3 Algoritma AI", "📋 Log Eksekusi & Data Ruas"]
)

with tab_kota:
    fig, ax = plt.subplots(figsize=(12, 6.5))
    fig.patch.set_facecolor("#0b0f17")
    ax.set_facecolor("#0f1622")

    # 1. Gambar Blok Kawasan Perkotaan (Background Zones)
    zona_kota = [
        # (x, y, width, height, warna, label_zona)
        (0.2, 2.7, 2.0, 2.1, "#1f2430", "ZONA INDUSTRI BARAT"),
        (4.6, 4.3, 1.7, 1.3, "#122b22", "TAMAN KOTA"),
        (4.8, 2.4, 1.7, 1.5, "#1b2436", "DISTRIK BISNIS (CBD)"),
        (2.3, 3.2, 1.6, 1.4, "#231f33", "KAWASAN HUNIAN"),
        (9.5, 1.1, 1.5, 1.6, "#1f2430", "LOGISTIK TIMUR"),
    ]
    for zx, zy, zw, zh, zcol, zlbl in zona_kota:
        rect = FancyBboxPatch(
            (zx, zy), zw, zh, boxstyle="round,pad=0.15,rounding_size=0.25",
            facecolor=zcol, edgecolor="#253045", linewidth=1, alpha=0.65, zorder=0
        )
        ax.add_patch(rect)
        ax.text(zx + zw / 2, zy + zh - 0.12, zlbl, fontsize=6.8, color="#5c6b89", ha="center", fontweight="bold", zorder=1)

    # 2. Gambar Sungai Utama Membelah Kota
    sungai_x = np.linspace(4.1, 4.6, 100)
    sungai_y = np.linspace(0.2, 6.8, 100)
    sungai_curve = 4.35 + 0.28 * np.sin(sungai_y * 1.15)
    ax.plot(sungai_curve, sungai_y, color="#123c69", linewidth=18, alpha=0.55, solid_capstyle="round", zorder=1)
    ax.plot(sungai_curve, sungai_y, color="#1d63b8", linewidth=8, alpha=0.45, solid_capstyle="round", zorder=1)
    ax.text(4.35, 6.45, "SUNGAI METRO", fontsize=7, color="#4ea8de", rotation=84, ha="center", fontweight="bold", zorder=2)

    # 3. Kumpulkan Edge Rute Terpilih
    edge_terpilih = set()
    if jalur_aktif and len(jalur_aktif) > 1:
        for i in range(len(jalur_aktif) - 1):
            u, v = jalur_aktif[i], jalur_aktif[i + 1]
            edge_terpilih.add((u, v))
            edge_terpilih.add((v, u))

    # 4. Gambar Jaringan Jalan (Tol, Arteri, Jalan Kota)
    satuan = "mnt" if "Waktu" in mode_optimasi else ("km" if "Jarak" in mode_optimasi else "pts")
    for u, v, jarak, bobot, jenis, status in detail_ruas_kota:
        x1, y1 = CITY_NODES[u]["pos"]
        x2, y2 = CITY_NODES[v]["pos"]
        mx, my = (x1 + x2) / 2, (y1 + y2) / 2

        if status in ("blocked_manual", "blocked_flood"):
            ax.plot([x1, x2], [y1, y2], color="#f85149", linestyle="--", linewidth=1.8, alpha=0.7, zorder=2)
            teks_blok = "🌊 BANJIR" if status == "blocked_flood" else "⛔ TUTUP"
            ax.text(
                mx, my, teks_blok, fontsize=7.5, fontweight="bold", color="#ff7b72", ha="center", va="center",
                bbox=dict(boxstyle="round,pad=0.18", facecolor="#1c1215", edgecolor="#f85149", lw=0.8), zorder=5
            )
            continue

        is_selected = (u, v) in edge_terpilih
        if is_selected:
            ax.plot([x1, x2], [y1, y2], color="#00f5d4", linewidth=9.5, alpha=0.22, solid_capstyle="round", zorder=3)
            ax.plot([x1, x2], [y1, y2], color="#00f5d4", linewidth=3.6, solid_capstyle="round", zorder=4)
            col_lbl, col_brd = "#00f5d4", "#00f5d4"
        else:
            if jenis == "tol":
                # Jalan tol: garis ganda oranye-emas
                ax.plot([x1, x2], [y1, y2], color="#7c5318", linewidth=4.2, alpha=0.75, zorder=2)
                ax.plot([x1, x2], [y1, y2], color="#e3b341", linewidth=1.1, linestyle="--", alpha=0.85, zorder=2)
                col_lbl, col_brd = "#e3b341", "#6e4c1e"
            elif status == "macet":
                ax.plot([x1, x2], [y1, y2], color="#da3633", linewidth=2.5, alpha=0.8, zorder=2)
                col_lbl, col_brd = "#ff7b72", "#da3633"
            elif status == "padat":
                ax.plot([x1, x2], [y1, y2], color="#d29922", linewidth=2.2, alpha=0.75, zorder=2)
                col_lbl, col_brd = "#e3b341", "#9e6a03"
            else:
                ax.plot([x1, x2], [y1, y2], color="#2d3748", linewidth=2.2, zorder=2)
                col_lbl, col_brd = "#8b949e", "#30363d"

        tag_tol = "[TOL] " if jenis == "tol" else ""
        ax.text(
            mx, my, f"{tag_tol}{bobot} {satuan}", fontsize=7.5,
            fontweight="bold" if is_selected else "normal",
            color=col_lbl, ha="center", va="center", zorder=6,
            bbox=dict(boxstyle="round,pad=0.18", facecolor="#0d1117", edgecolor=col_brd, lw=0.8, alpha=0.92),
        )

    # 5. Gambar Titik Landmark Kota
    explored_set = set(explored_aktif)
    ikon_tipe = {"transport": "▲", "industri": "■", "publik": "✚", "hunian": "⌂", "taman": "♣", "bisnis": "◆"}

    for node, meta in CITY_NODES.items():
        x, y = meta["pos"]
        simbol = ikon_tipe.get(meta["tipe"], "●")

        if node == titik_awal:
            c_fill, c_edge, sz = "#2ea043", "#ffffff", 640
        elif node == titik_tujuan:
            c_fill, c_edge, sz = "#f85149", "#ffffff", 640
        elif node in titik_singgah:
            c_fill, c_edge, sz = "#a371f7", "#ffffff", 560
        elif jalur_aktif and node in jalur_aktif:
            c_fill, c_edge, sz = "#00bbf9", "#ffffff", 500
        elif node in explored_set:
            c_fill, c_edge, sz = "#d29922", "#8b949e", 410
        else:
            c_fill, c_edge, sz = "#1f2937", "#4b5563", 380

        ax.scatter(x, y, s=sz, color=c_fill, edgecolors=c_edge, linewidth=2, zorder=7)
        ax.text(x, y, simbol, fontsize=9.5, color="white", ha="center", va="center", fontweight="bold", zorder=8)
        ax.text(
            x, y - 0.43, node, fontsize=8.3, fontweight="bold", color="#f0f6fc", ha="center", zorder=9,
            bbox=dict(boxstyle="round,pad=0.16", facecolor="#0b0f17", edgecolor="none", alpha=0.85),
        )

    legenda = [
        Line2D([0], [0], marker="o", color="w", label="Start", markerfacecolor="#2ea043", markersize=9, lw=0),
        Line2D([0], [0], marker="o", color="w", label="Tujuan", markerfacecolor="#f85149", markersize=9, lw=0),
        Line2D([0], [0], marker="o", color="w", label="Singgah", markerfacecolor="#a371f7", markersize=9, lw=0),
        Line2D([0], [0], marker="o", color="w", label="Dieksplorasi AI", markerfacecolor="#d29922", markersize=9, lw=0),
        Line2D([0], [0], color="#00f5d4", lw=3.2, label="Rute Optimal"),
        Line2D([0], [0], color="#e3b341", lw=2.2, ls="--", label="Jalan Tol"),
        Line2D([0], [0], color="#da3633", lw=2.2, label="Macet"),
        Line2D([0], [0], color="#f85149", lw=1.6, ls="--", label="Banjir/Tutup"),
    ]
    ax.legend(
        handles=legenda, loc="upper center", bbox_to_anchor=(0.5, 1.06),
        ncol=8, frameon=False, labelcolor="#c9d1d9", fontsize=8.2
    )

    ax.set_xlim(-0.2, 11.4)
    ax.set_ylim(0.2, 6.9)
    ax.axis("off")
    st.pyplot(fig, use_container_width=True)

with tab_benchmark:
    st.subheader("⚔️ Perbandingan Kinerja 3 Algoritma AI pada Kondisi Kota Saat Ini")
    baris_komparasi = []
    for nama_algo, res in hasil_semua_algo.items():
        jlr, jrk, wkt, eco, exp, ms, _ = res
        baris_komparasi.append(
            {
                "Algoritma AI": nama_algo,
                "Status Rute": "Ditemukan" if jlr else "Terputus",
                "Total Jarak (km)": jrk if jlr else None,
                "Estimasi Waktu (Menit)": wkt if jlr else None,
                "Skor Energi (Eco)": eco if jlr else None,
                "Jumlah Node Dieksplorasi": len(exp),
                "Waktu Eksekusi (ms)": round(ms, 3),
                "Urutan Rute": " → ".join(jlr) if jlr else "-",
            }
        )
    df_bench = pd.DataFrame(baris_komparasi)
    st.dataframe(df_bench, use_container_width=True, hide_index=True)

    if jalur_aktif:
        col_g1, col_g2 = st.columns(2)
        with col_g1:
            fig_b1, ax_b1 = plt.subplots(figsize=(5.5, 3.2))
            fig_b1.patch.set_facecolor("#0e1117")
            ax_b1.set_facecolor("#0e1117")
            warna_bar = ["#00f5d4", "#3b82f6", "#f59e0b"]
            bars = ax_b1.bar(df_bench["Algoritma AI"], df_bench["Jumlah Node Dieksplorasi"], color=warna_bar, width=0.5)
            ax_b1.set_title("Efisiensi Eksplorasi Ruang Keadaan (Lebih Kecil = Lebih Hemat)", color="white", fontsize=9.5)
            ax_b1.tick_params(colors="#c9d1d9", labelsize=8)
            for b in bars:
                ax_b1.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.2, f"{int(b.get_height())}", color="white", ha="center", fontsize=8.5)
            for s in ["top", "right"]:
                ax_b1.spines[s].set_visible(False)
            for s in ["bottom", "left"]:
                ax_b1.spines[s].set_color("#30363d")
            st.pyplot(fig_b1, use_container_width=True)

        with col_g2:
            fig_b2, ax_b2 = plt.subplots(figsize=(5.5, 3.2))
            fig_b2.patch.set_facecolor("#0e1117")
            ax_b2.set_facecolor("#0e1117")
            bars2 = ax_b2.bar(df_bench["Algoritma AI"], df_bench["Estimasi Waktu (Menit)"], color=warna_bar, width=0.5)
            ax_b2.set_title("Total Waktu Tempuh Rute Terpilih (Menit)", color="white", fontsize=9.5)
            ax_b2.tick_params(colors="#c9d1d9", labelsize=8)
            for b in bars2:
                ax_b2.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.3, f"{b.get_height():.1f}", color="white", ha="center", fontsize=8.5)
            for s in ["top", "right"]:
                ax_b2.spines[s].set_visible(False)
            for s in ["bottom", "left"]:
                ax_b2.spines[s].set_color("#30363d")
            st.pyplot(fig_b2, use_container_width=True)

with tab_log:
    col_l1, col_l2 = st.columns([1.2, 1])
    with col_l1:
        st.subheader(f"📋 Jejak Evaluasi Priority Queue ({algoritma_pilihan})")
        st.dataframe(log_aktif, use_container_width=True, hide_index=True)
    with col_l2:
        st.subheader("🛣️ Status Infrastruktur Jalan Kota")
        df_jalan = pd.DataFrame(
            [
                {
                    "Ruas Jalan": f"{u} ↔ {v}",
                    "Tipe": j.upper(),
                    "Jarak": f"{jrk} km",
                    "Bobot Aktif": "-" if stt.startswith("blocked") else f"{bbt} {satuan}",
                    "Kondisi": "Banjir" if stt == "blocked_flood" else ("Ditutup" if stt == "blocked_manual" else stt.capitalize()),
                }
                for u, v, jrk, bbt, j, stt in detail_ruas_kota
            ]
        )
        st.dataframe(df_jalan, use_container_width=True, hide_index=True)