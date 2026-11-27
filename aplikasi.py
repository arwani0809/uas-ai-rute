import streamlit as st
import heapq
import math
import time
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

# ==========================================
# KONFIGURASI HALAMAN & CUSTOM CSS
# ==========================================
st.set_page_config(
    page_title="AI Smart Route Optimizer | Dijkstra & A*",
    page_icon="🧭",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .block-container { padding-top: 1.5rem; padding-bottom: 2rem; }
    div[data-testid="stMetric"] {
        background-color: #161b22;
        border: 1px solid #30363d;
        padding: 12px 16px;
        border-radius: 10px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# ==========================================
# DATASET GRAF & KOORDINAT SPASIAL
# ==========================================
PRESET_PETA = {
    "Jaringan Logistik Metropolitan (10 Titik)": {
        "koordinat": {
            "Hub Utama": (0.5, 3.0),
            "Gerbang Barat": (2.2, 5.2),
            "Zona Industri": (2.5, 2.8),
            "Terminal Selatan": (2.3, 0.6),
            "Simpang Pusat": (4.8, 3.2),
            "Kawasan Bisnis": (5.0, 5.4),
            "Stasiun Timur": (5.2, 0.8),
            "Distrik Utara": (7.5, 4.8),
            "Pelabuhan": (7.6, 1.5),
            "Gudang Akhir": (9.5, 3.0),
        },
        "edges": [
            ("Hub Utama", "Gerbang Barat", 4.5),
            ("Hub Utama", "Zona Industri", 3.2),
            ("Hub Utama", "Terminal Selatan", 4.0),
            ("Gerbang Barat", "Kawasan Bisnis", 4.2),
            ("Gerbang Barat", "Simpang Pusat", 3.8),
            ("Zona Industri", "Simpang Pusat", 2.9),
            ("Zona Industri", "Terminal Selatan", 2.6),
            ("Terminal Selatan", "Stasiun Timur", 3.7),
            ("Simpang Pusat", "Kawasan Bisnis", 2.5),
            ("Simpang Pusat", "Stasiun Timur", 3.1),
            ("Simpang Pusat", "Distrik Utara", 4.1),
            ("Simpang Pusat", "Pelabuhan", 4.4),
            ("Kawasan Bisnis", "Distrik Utara", 3.3),
            ("Stasiun Timur", "Pelabuhan", 2.8),
            ("Distrik Utara", "Gudang Akhir", 3.0),
            ("Pelabuhan", "Gudang Akhir", 3.4),
        ],
    },
    "Koridor Kampus & Kota Tangsel (8 Titik)": {
        "koordinat": {
            "Ciputat": (1.0, 4.5),
            "Pamulang": (1.2, 1.5),
            "Pondok Cabe": (3.8, 5.0),
            "Serpong": (3.5, 2.8),
            "BSD City": (6.2, 4.6),
            "Bintaro": (6.0, 1.2),
            "Alam Sutera": (8.5, 3.8),
            "Bandara Soetta": (9.2, 1.5),
        },
        "edges": [
            ("Ciputat", "Pondok Cabe", 4.0),
            ("Ciputat", "Serpong", 5.5),
            ("Ciputat", "Pamulang", 4.2),
            ("Pamulang", "Serpong", 4.8),
            ("Pamulang", "Bintaro", 6.5),
            ("Pondok Cabe", "BSD City", 5.2),
            ("Serpong", "BSD City", 3.6),
            ("Serpong", "Bintaro", 4.1),
            ("BSD City", "Alam Sutera", 3.2),
            ("Bintaro", "Alam Sutera", 5.8),
            ("Bintaro", "Bandara Soetta", 7.4),
            ("Alam Sutera", "Bandara Soetta", 4.5),
        ],
    },
}

# ==========================================
# FUNGSI ALGORITMA AI (DIJKSTRA & A*)
# ==========================================
def hitung_heuristik(node_a, node_b, koordinat):
    """Jarak Euclidean sebagai fungsi heuristik h(n) untuk algoritma A*."""
    x1, y1 = koordinat[node_a]
    x2, y2 = koordinat[node_b]
    return round(math.hypot(x2 - x1, y2 - y1) * 1.1, 2)


def jalankan_pencarian_ai(graf, koordinat, awal, tujuan, metode="Dijkstra"):
    """
    Menjalankan Uniform Cost Search (Dijkstra) atau A* Search.
    Mengembalikan jalur optimal, total biaya, jumlah node dieksplorasi,
    urutan eksplorasi, dan log langkah demi langkah.
    """
    waktu_mulai = time.perf_counter()

    g_score = {node: float("inf") for node in graf}
    g_score[awal] = 0.0

    f_score = {node: float("inf") for node in graf}
    f_score[awal] = hitung_heuristik(awal, tujuan, koordinat) if metode == "A* (A-Star)" else 0.0

    sebelumnya = {node: None for node in graf}
    open_set = [(f_score[awal], 0.0, awal)]
    visited = set()
    urutan_eksplorasi = []
    log_langkah = []
    step = 0

    while open_set:
        f_curr, g_curr, node_curr = heapq.heappop(open_set)

        if node_curr in visited:
            continue

        visited.add(node_curr)
        urutan_eksplorasi.append(node_curr)
        step += 1

        h_curr = hitung_heuristik(node_curr, tujuan, koordinat) if metode == "A* (A-Star)" else 0.0
        log_langkah.append(
            {
                "Step": step,
                "Node Dievaluasi": node_curr,
                "g(n) Jarak Tempuh": round(g_curr, 2),
                "h(n) Heuristik": round(h_curr, 2),
                "f(n) Total Skor": round(f_curr, 2),
                "Kandidat Antrean": len(open_set),
            }
        )

        if node_curr == tujuan:
            break

        for tetangga, bobot in graf[node_curr].items():
            if tetangga in visited:
                continue

            tentative_g = g_curr + bobot
            if tentative_g < g_score[tetangga]:
                sebelumnya[tetangga] = node_curr
                g_score[tetangga] = tentative_g
                h_val = hitung_heuristik(tetangga, tujuan, koordinat) if metode == "A* (A-Star)" else 0.0
                f_val = tentative_g + h_val
                f_score[tetangga] = f_val
                heapq.heappush(open_set, (f_val, tentative_g, tetangga))

    waktu_eksekusi_ms = (time.perf_counter() - waktu_mulai) * 1000

    # Rekonstruksi jalur
    jalur = []
    curr = tujuan
    while curr is not None:
        jalur.insert(0, curr)
        curr = sebelumnya[curr]

    if not jalur or jalur[0] != awal:
        return None, float("inf"), urutan_eksplorasi, waktu_eksekusi_ms, pd.DataFrame(log_langkah)

    return jalur, round(g_score[tujuan], 2), urutan_eksplorasi, waktu_eksekusi_ms, pd.DataFrame(log_langkah)


def cari_rute_dengan_waypoint(graf, koordinat, awal, tujuan, waypoint, metode):
    """Menangani pencarian langsung maupun dengan 1 titik singgah."""
    if waypoint == "Tanpa Singgah" or waypoint == awal or waypoint == tujuan:
        return jalankan_pencarian_ai(graf, koordinat, awal, tujuan, metode)

    jalur1, jarak1, exp1, t1, log1 = jalankan_pencarian_ai(graf, koordinat, awal, waypoint, metode)
    jalur2, jarak2, exp2, t2, log2 = jalankan_pencarian_ai(graf, koordinat, waypoint, tujuan, metode)

    if jalur1 is None or jalur2 is None:
        return None, float("inf"), exp1 + exp2, t1 + t2, log1

    jalur_gabung = jalur1 + jalur2[1:]
    log1["Segmen"] = f"1 ({awal} → {waypoint})"
    log2["Segmen"] = f"2 ({waypoint} → {tujuan})"
    log_gabung = pd.concat([log1, log2], ignore_index=True)
    log_gabung["Step"] = range(1, len(log_gabung) + 1)

    return jalur_gabung, round(jarak1 + jarak2, 2), exp1 + exp2, t1 + t2, log_gabung


# ==========================================
# HEADER UTAMA
# ==========================================
st.title("🧭 AI Smart Route Optimizer")
st.caption(
    "Implementasi State-Space Search dalam Kecerdasan Buatan: "
    "Perbandingan **Uniform Cost Search (Dijkstra)** vs **Heuristic Search (A*)** dengan Simulasi Rintangan Dinamis."
)

# ==========================================
# SIDEBAR KONTROL INTERAKTIF
# ==========================================
with st.sidebar:
    st.header("🎛️ Konfigurasi Agen AI")

    nama_peta = st.selectbox("Pilih Lingkungan Peta:", list(PRESET_PETA.keys()))
    data_peta = PRESET_PETA[nama_peta]
    koordinat = data_peta["koordinat"]
    daftar_node = list(koordinat.keys())

    mode_algoritma = st.radio(
        "Strategi Pencarian AI:",
        ["Dijkstra (Uniform Cost)", "A* (A-Star)", "Bandingkan Keduanya"],
        index=2,
    )

    st.divider()
    st.subheader("📍 Penentuan Titik Rute")
    titik_awal = st.selectbox("Titik Awal (Initial State):", daftar_node, index=0)
    titik_tujuan = st.selectbox("Titik Tujuan (Goal State):", daftar_node, index=len(daftar_node) - 1)
    titik_singgah = st.selectbox(
        "Titik Singgah (Opsional):", ["Tanpa Singgah"] + daftar_node, index=0
    )

    st.divider()
    st.subheader("🚧 Simulasi Gangguan Lalu Lintas")
    daftar_ruas = [f"{u} ↔ {v}" for u, v, _ in data_peta["edges"]]

    ruas_diblokir = st.multiselect(
        "Tutup Jalan (Roadblock):",
        daftar_ruas,
        help="Simulasi jalan putus/banjir sehingga AI wajib mencari jalur memutar.",
    )

    ruas_macet = st.multiselect(
        "Simulasi Macet Parah (Biaya 2.5x):",
        [r for r in daftar_ruas if r not in ruas_diblokir],
        help="Bobot jarak/waktu tempuh pada ruas terpilih dikalikan 2.5.",
    )

# ==========================================
# BANGUN GRAF DINAMIS BERDASARKAN RINTANGAN
# ==========================================
graf_aktif = {node: {} for node in daftar_node}
info_edges = []

for u, v, bobot_asli in data_peta["edges"]:
    label_ruas = f"{u} ↔ {v}"
    if label_ruas in ruas_diblokir:
        info_edges.append((u, v, bobot_asli, "blocked"))
        continue

    if label_ruas in ruas_macet:
        bobot_final = round(bobot_asli * 2.5, 1)
        status = "macet"
    else:
        bobot_final = bobot_asli
        status = "normal"

    graf_aktif[u][v] = bobot_final
    graf_aktif[v][u] = bobot_final
    info_edges.append((u, v, bobot_final, status))

# ==========================================
# EKSEKUSI PENCARIAN
# ==========================================
if titik_awal == titik_tujuan:
    st.warning("⚠️ Titik Awal dan Titik Tujuan tidak boleh sama. Silakan pilih titik tujuan yang berbeda di sidebar.")
    st.stop()

hasil_dijkstra = cari_rute_dengan_waypoint(
    graf_aktif, koordinat, titik_awal, titik_tujuan, titik_singgah, "Dijkstra (Uniform Cost)"
)
hasil_astar = cari_rute_dengan_waypoint(
    graf_aktif, koordinat, titik_awal, titik_tujuan, titik_singgah, "A* (A-Star)"
)

if mode_algoritma == "A* (A-Star)":
    jalur_utama, jarak_utama, explored_utama, waktu_utama, log_utama = hasil_astar
    label_utama = "A* (A-Star)"
else:
    jalur_utama, jarak_utama, explored_utama, waktu_utama, log_utama = hasil_dijkstra
    label_utama = "Dijkstra (Uniform Cost)"

# ==========================================
# KARTU METRIK RINGKASAN
# ==========================================
m1, m2, m3, m4 = st.columns(4)
with m1:
    st.metric(
        "Total Jarak / Biaya",
        f"{jarak_utama} km" if jalur_utama else "Terputus",
        delta=f"{len(jalur_utama)-1} Segmen" if jalur_utama else "No Path",
    )
with m2:
    st.metric(
        "Node Dieksplorasi AI",
        f"{len(explored_utama)} Node",
        delta=f"dari {len(daftar_node)} total titik",
        delta_color="off",
    )
with m3:
    if mode_algoritma == "Bandingkan Keduanya" and hasil_astar[0]:
        efisiensi = len(hasil_dijkstra[2]) - len(hasil_astar[2])
        st.metric(
            "Efisiensi A* vs Dijkstra",
            f"{len(hasil_astar[2])} vs {len(hasil_dijkstra[2])} Node",
            delta=f"A* hemat {efisiensi} eksplorasi" if efisiensi > 0 else "Setara",
        )
    else:
        st.metric("Waktu Komputasi", f"{waktu_utama:.3f} ms", delta=label_utama)
with m4:
    status_rintangan = len(ruas_diblokir) + len(ruas_macet)
    st.metric(
        "Status Jaringan",
        "Dinamis" if status_rintangan > 0 else "Normal",
        delta=f"{len(ruas_diblokir)} tutup, {len(ruas_macet)} macet" if status_rintangan > 0 else "Semua jalur lancar",
        delta_color="inverse" if status_rintangan > 0 else "normal",
    )

if jalur_utama:
    st.success(f"**Rute Optimal ({label_utama}):**  {'  ➔  '.join(jalur_utama)}")
else:
    st.error("❌ **Rute Tidak Ditemukan!** Semua akses menuju titik tujuan terputus akibat penutupan jalan.")

# ==========================================
# VISUALISASI GRAF INTERAKTIF (DARK THEME)
# ==========================================
tab_peta, tab_analisis, tab_teori = st.tabs(
    ["🗺️ Visualisasi Spasial & Jejak AI", "📊 Log Step-by-Step & Komparasi", "🧠 Dokumentasi Konsep AI"]
)

with tab_peta:
    fig, ax = plt.subplots(figsize=(11, 5.6))
    fig.patch.set_facecolor("#0d1117")
    ax.set_facecolor("#0d1117")

    # Grid halus latar belakang
    ax.grid(True, linestyle=":", linewidth=0.6, color="#21262d", zorder=0)

    # Kumpulkan pasangan edge rute optimal
    edge_optimal = set()
    if jalur_utama and len(jalur_utama) > 1:
        for i in range(len(jalur_utama) - 1):
            u, v = jalur_utama[i], jalur_utama[i + 1]
            edge_optimal.add((u, v))
            edge_optimal.add((v, u))

    # Gambar semua jalur (edges)
    for u, v, bobot, status in info_edges:
        x1, y1 = koordinat[u]
        x2, y2 = koordinat[v]
        mid_x, mid_y = (x1 + x2) / 2, (y1 + y2) / 2

        if status == "blocked":
            ax.plot([x1, x2], [y1, y2], color="#f85149", linestyle="--", linewidth=1.6, alpha=0.65, zorder=1)
            ax.text(
                mid_x, mid_y, "✖ TUTUP", fontsize=8, fontweight="bold", color="#f85149",
                ha="center", va="center",
                bbox=dict(boxstyle="round,pad=0.2", facecolor="#161b22", edgecolor="#f85149", lw=0.8),
            )
            continue

        is_best = (u, v) in edge_optimal
        if is_best:
            # Efek glow pada rute terpilih
            ax.plot([x1, x2], [y1, y2], color="#00f5d4", linewidth=8, alpha=0.22, zorder=2)
            ax.plot([x1, x2], [y1, y2], color="#00f5d4", linewidth=3.2, zorder=3)
            warna_teks, warna_border = "#00f5d4", "#00f5d4"
        elif status == "macet":
            ax.plot([x1, x2], [y1, y2], color="#d29922", linestyle="-.", linewidth=2.0, alpha=0.85, zorder=1)
            warna_teks, warna_border = "#e3b341", "#d29922"
        else:
            ax.plot([x1, x2], [y1, y2], color="#30363d", linewidth=1.8, zorder=1)
            warna_teks, warna_border = "#8b949e", "#30363d"

        label_bobot = f"{bobot} km (Macet)" if status == "macet" else f"{bobot} km"
        ax.text(
            mid_x,
            mid_y,
            label_bobot,
            fontsize=8.5,
            fontweight="bold" if is_best else "normal",
            color=warna_teks,
            ha="center",
            va="center",
            zorder=4,
            bbox=dict(boxstyle="round,pad=0.22", facecolor="#0d1117", edgecolor=warna_border, lw=0.9),
        )

    # Gambar titik (nodes)
    explored_set = set(explored_utama)
    for node, (x, y) in koordinat.items():
        if node == titik_awal:
            warna_node, edge_col, ukuran = "#2ea043", "#ffffff", 620
        elif node == titik_tujuan:
            warna_node, edge_col, ukuran = "#f85149", "#ffffff", 620
        elif node == titik_singgah:
            warna_node, edge_col, ukuran = "#a371f7", "#ffffff", 560
        elif jalur_utama and node in jalur_utama:
            warna_node, edge_col, ukuran = "#00bbf9", "#ffffff", 520
        elif node in explored_set:
            warna_node, edge_col, ukuran = "#d29922", "#8b949e", 420
        else:
            warna_node, edge_col, ukuran = "#21262d", "#484f58", 380

        ax.scatter(x, y, s=ukuran, color=warna_node, edgecolors=edge_col, linewidth=2, zorder=5)
        ax.text(
            x,
            y - 0.48,
            node,
            fontsize=9.5,
            fontweight="bold",
            color="#f0f6fc",
            ha="center",
            zorder=6,
            bbox=dict(boxstyle="round,pad=0.18", facecolor="#161b22", edgecolor="none", alpha=0.85),
        )

    # Legenda manual di bagian bawah kanvas
    from matplotlib.lines import Line2D
    elemen_legenda = [
        Line2D([0], [0], marker="o", color="w", label="Titik Awal", markerfacecolor="#2ea043", markersize=10, lw=0),
        Line2D([0], [0], marker="o", color="w", label="Titik Tujuan", markerfacecolor="#f85149", markersize=10, lw=0),
        Line2D([0], [0], marker="o", color="w", label="Jalur Optimal", markerfacecolor="#00bbf9", markersize=10, lw=0),
        Line2D([0], [0], marker="o", color="w", label="Dieksplorasi AI", markerfacecolor="#d29922", markersize=10, lw=0),
        Line2D([0], [0], color="#00f5d4", lw=3, label="Rute Terpilih"),
        Line2D([0], [0], color="#f85149", lw=1.5, ls="--", label="Jalan Ditutup"),
    ]
    ax.legend(
        handles=elemen_legenda,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.07),
        ncol=6,
        frameon=False,
        labelcolor="#c9d1d9",
        fontsize=8.5,
    )

    ax.set_xlim(-0.5, 10.5)
    ax.set_ylim(-0.3, 6.2)
    ax.tick_params(colors="#484f58", labelsize=8)
    for spine in ax.spines.values():
        spine.set_color("#21262d")

    st.pyplot(fig, use_container_width=True)

# ==========================================
# TAB 2: LOG STEP-BY-STEP & KOMPARASI
# ==========================================
with tab_analisis:
    if mode_algoritma == "Bandingkan Keduanya":
        st.subheader("⚔️ Perbandingan Performa: Dijkstra vs A* (A-Star)")
        col_d, col_a = st.columns(2)

        with col_d:
            st.markdown("#### 1. Algoritma Dijkstra (*Uniform Cost Search*)")
            st.write(f"- **Total Jarak:** `{hasil_dijkstra[1]} km`")
            st.write(f"- **Jumlah Node Dieksplorasi:** `{len(hasil_dijkstra[2])} node`")
            st.write(f"- **Urutan Eksplorasi:** `{' → '.join(hasil_dijkstra[2])}`")
            st.dataframe(hasil_dijkstra[4], use_container_width=True, hide_index=True)

        with col_a:
            st.markdown("#### 2. Algoritma A* (*Heuristic Search*)")
            st.write(f"- **Total Jarak:** `{hasil_astar[1]} km`")
            st.write(f"- **Jumlah Node Dieksplorasi:** `{len(hasil_astar[2])} node`")
            st.write(f"- **Urutan Eksplorasi:** `{' → '.join(hasil_astar[2])}`")
            st.dataframe(hasil_astar[4], use_container_width=True, hide_index=True)
    else:
        st.subheader(f"📋 Jejak Eksekusi Priority Queue — {label_utama}")
        st.write(f"**Urutan Node yang Dievaluasi Agen:** `{' → '.join(explored_utama)}`")
        st.dataframe(log_utama, use_container_width=True, hide_index=True)

# ==========================================
# TAB 3: PENJELASAN KONSEP KECERDASAN BUATAN
# ==========================================
with tab_teori:
    st.subheader("🧠 Arsitektur Kecerdasan Buatan di Balik Aplikasi")
    st.markdown(
        """
        Aplikasi ini memodelkan permasalahan navigasi sebagai **Goal-Based Intelligent Agent** menggunakan pendekatan **State-Space Search**:

        1. **Formulasi Ruang Keadaan (*State Space*):**
           - **State ($S$):** Titik lokasi/persimpangan pada peta.
           - **Initial State:** Titik keberangkatan yang dipilih pengguna.
           - **Goal Test:** Mengecek apakah *state* saat ini sudah mencapai titik tujuan akhir.
           - **Path Cost $g(n)$:** Akumulasi bobot jarak/waktu tempuh dari titik awal hingga *node* $n$.

        2. **Perbedaan Strategi Pencarian:**
           - **Dijkstra (*Uniform Cost Search*):** Melakukan ekspansi ke segala arah berdasarkan biaya riil terkecil $f(n) = g(n)$. Dijamin optimal, namun mengeksplorasi lebih banyak *node* yang menjauhi tujuan.
           - **A\* (*A-Star Search*):** Menggunakan fungsi evaluasi $f(n) = g(n) + h(n)$, di mana $h(n)$ adalah estimasi jarak lurus (*Euclidean Distance*) menuju tujuan. Dengan panduan heuristik ini, agen AI memprioritaskan arah yang mendekati target sehingga memangkas jumlah *node* yang harus diperiksa.
        """
    )