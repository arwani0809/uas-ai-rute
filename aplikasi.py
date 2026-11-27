import streamlit as st
import heapq
import math
import time
import pandas as pd
import pydeck as pdk

# ==========================================
# KONFIGURASI HALAMAN & GAYA TAMPILAN
# ==========================================
st.set_page_config(
    page_title="Courier AI Route Jakarta | Jalan Tikus vs Map Standar",
    page_icon="🛵",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .block-container { padding-top: 1.2rem; padding-bottom: 2rem; }
    div[data-testid="stMetric"] {
        background: linear-gradient(135deg, #161b22 0%, #1e2533 100%);
        border: 1px solid #30363d;
        padding: 12px 15px;
        border-radius: 12px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# ==========================================
# DATA KOORDINAT GPS ASLI SEBAGIAN JAKARTA
# ==========================================
JAKARTA_NODES = {
    "Hub SPX Cengkareng": {"lat": -6.1538, "lon": 106.7365, "kategori": "Hub Sortir", "wilayah": "Jakbar"},
    "Puri Indah": {"lat": -6.1878, "lon": 106.7345, "kategori": "Area Antar", "wilayah": "Jakbar"},
    "Meruya / Mercu Buana": {"lat": -6.2095, "lon": 106.7385, "kategori": "Area Antar", "wilayah": "Jakbar"},
    "Ciledug / Kreo": {"lat": -6.2365, "lon": 106.7455, "kategori": "Area Antar", "wilayah": "Perbatasan"},
    "Kebon Jeruk": {"lat": -6.1912, "lon": 106.7685, "kategori": "Area Antar", "wilayah": "Jakbar"},
    "Tanjung Duren / CP": {"lat": -6.1774, "lon": 106.7907, "kategori": "Area Antar", "wilayah": "Jakbar"},
    "Grogol": {"lat": -6.1674, "lon": 106.7905, "kategori": "Transit", "wilayah": "Jakbar"},
    "Slipi": {"lat": -6.1915, "lon": 106.7978, "kategori": "Transit", "wilayah": "Jakbar"},
    "Palmerah": {"lat": -6.2073, "lon": 106.7975, "kategori": "Area Antar", "wilayah": "Jakbar"},
    "Permata Hijau": {"lat": -6.2215, "lon": 106.7835, "kategori": "Area Antar", "wilayah": "Jaksel"},
    "Tanah Abang": {"lat": -6.1865, "lon": 106.8142, "kategori": "Area Antar", "wilayah": "Jakpus"},
    "Sudirman / Dukuh Atas": {"lat": -6.2025, "lon": 106.8230, "kategori": "Area Antar", "wilayah": "Jakpus"},
    "Senayan": {"lat": -6.2245, "lon": 106.8035, "kategori": "Area Antar", "wilayah": "Jaksel"},
    "Blok M": {"lat": -6.2442, "lon": 106.7985, "kategori": "Area Antar", "wilayah": "Jaksel"},
}

# Format Ruas: (titik_a, titik_b, jarak_km, jenis_jalan, rawan_banjir, sensitif_macet)
JAKARTA_EDGES = [
    ("Hub SPX Cengkareng", "Puri Indah", 4.2, "protokol", True, True),
    ("Hub SPX Cengkareng", "Grogol", 6.8, "protokol", True, True),
    ("Hub SPX Cengkareng", "Tanjung Duren / CP", 5.9, "tikus", False, False),
    ("Puri Indah", "Meruya / Mercu Buana", 2.7, "protokol", False, True),
    ("Puri Indah", "Kebon Jeruk", 4.1, "protokol", False, True),
    ("Puri Indah", "Tanjung Duren / CP", 5.6, "tol", False, False),
    ("Meruya / Mercu Buana", "Ciledug / Kreo", 3.5, "protokol", False, True),
    ("Meruya / Mercu Buana", "Kebon Jeruk", 3.6, "tikus", False, False),
    ("Meruya / Mercu Buana", "Permata Hijau", 5.2, "tikus", False, False),
    ("Ciledug / Kreo", "Permata Hijau", 5.4, "protokol", True, True),
    ("Ciledug / Kreo", "Blok M", 6.8, "protokol", False, True),
    ("Kebon Jeruk", "Tanjung Duren / CP", 2.9, "protokol", False, True),
    ("Kebon Jeruk", "Slipi", 3.5, "protokol", False, True),
    ("Kebon Jeruk", "Palmerah", 3.3, "tikus", False, False),
    ("Tanjung Duren / CP", "Grogol", 1.8, "protokol", True, True),
    ("Tanjung Duren / CP", "Slipi", 2.2, "tikus", False, False),
    ("Grogol", "Slipi", 2.9, "protokol", False, True),
    ("Grogol", "Tanah Abang", 4.3, "protokol", True, True),
    ("Slipi", "Palmerah", 2.0, "protokol", False, True),
    ("Slipi", "Tanah Abang", 2.8, "protokol", False, True),
    ("Slipi", "Sudirman / Dukuh Atas", 3.6, "protokol", False, True),
    ("Palmerah", "Permata Hijau", 2.4, "protokol", False, True),
    ("Palmerah", "Senayan", 2.7, "tikus", False, False),
    ("Palmerah", "Tanah Abang", 3.1, "tikus", False, False),
    ("Permata Hijau", "Senayan", 2.8, "protokol", False, True),
    ("Permata Hijau", "Blok M", 3.4, "tikus", False, False),
    ("Tanah Abang", "Sudirman / Dukuh Atas", 2.4, "protokol", False, True),
    ("Sudirman / Dukuh Atas", "Senayan", 3.2, "protokol", False, True),
    ("Senayan", "Blok M", 2.5, "protokol", False, True),
]

# ==========================================
# LOGIKA LALU LINTAS & ALGORITMA AI
# ==========================================
def status_jam_jakarta(jam):
    if 7 <= jam <= 9:
        return 2.1, "Macet Berangkat Kerja"
    elif 16 <= jam <= 20:
        return 2.4, "Macet Parah Pulang Kerja"
    elif 11 <= jam <= 13:
        return 1.4, "Ramai Jam Makan Siang"
    elif jam >= 22 or jam <= 5:
        return 0.85, "Lengang / Dini Hari"
    return 1.05, "Normal Lancar"


def bangun_graf_jakarta(jam, cuaca, akses_jalan_tikus, ruas_tutup_manual):
    """Membangun graf jalan Jakarta sesuai kondisi cuaca, jam sibuk, dan pengetahuan jalan tikus."""
    graf = {n: {} for n in JAKARTA_NODES}
    list_ruas_visual = []
    faktor_jam, _ = status_jam_jakarta(jam)

    for u, v, jarak, jenis, rawan_banjir, sensitif_macet in JAKARTA_EDGES:
        label = f"{u} ↔ {v}"

        if jenis == "tol":
            list_ruas_visual.append((u, v, jarak, 0, jenis, "tol_skip"))
            continue

        if jenis == "tikus" and not akses_jalan_tikus:
            list_ruas_visual.append((u, v, jarak, 0, jenis, "tikus_hidden"))
            continue

        if label in ruas_tutup_manual:
            list_ruas_visual.append((u, v, jarak, 0, jenis, "blocked"))
            continue
        if cuaca == "Hujan Deras (Banjir)" and rawan_banjir:
            list_ruas_visual.append((u, v, jarak, 0, jenis, "flood"))
            continue

        kec_dasar = 34.0 if jenis == "tikus" else 42.0

        hambatan = 1.0
        if sensitif_macet and faktor_jam > 1.0:
            hambatan *= faktor_jam
        if cuaca == "Hujan Ringan":
            hambatan *= 1.18
        elif cuaca == "Hujan Deras (Banjir)":
            hambatan *= 1.35

        kec_aktual = max(10.0, kec_dasar / hambatan)
        waktu_menit = (jarak / kec_aktual) * 60.0

        kondisi = "macet" if hambatan >= 1.8 else ("padat" if hambatan >= 1.3 else "lancar")
        graf[u][v] = {"waktu": round(waktu_menit, 1), "jarak": jarak, "jenis": jenis}
        graf[v][u] = {"waktu": round(waktu_menit, 1), "jarak": jarak, "jenis": jenis}
        list_ruas_visual.append((u, v, jarak, round(waktu_menit, 1), jenis, kondisi))

    return graf, list_ruas_visual


def hitung_heuristik_gps(a, b):
    """Menghitung jarak garis lurus GPS dikonversi ke estimasi menit."""
    lat1, lon1 = JAKARTA_NODES[a]["lat"], JAKARTA_NODES[a]["lon"]
    lat2, lon2 = JAKARTA_NODES[b]["lat"], JAKARTA_NODES[b]["lon"]
    dlat = (lat2 - lat1) * 111.0
    dlon = (lon2 - lon1) * 110.3
    jarak_lurus_km = math.hypot(dlat, dlon)
    return round((jarak_lurus_km / 45.0) * 60.0, 2)


def cari_rute_ai(graf, awal, tujuan, algoritma="A* (A-Star)"):
    """Menjalankan A*, Dijkstra (UCS), atau Greedy Best-First Search berdasarkan waktu tempuh tercepat."""
    t0 = time.perf_counter()
    g_score = {n: float("inf") for n in graf}
    g_score[awal] = 0.0
    sebelumnya = {n: None for n in graf}

    h0 = hitung_heuristik_gps(awal, tujuan)
    f0 = 0.0 if algoritma == "Dijkstra (UCS)" else h0
    open_set = [(f0, 0.0, awal)]
    visited = set()
    explored_order = []
    log_data = []

    while open_set:
        f_curr, g_curr, curr = heapq.heappop(open_set)
        if curr in visited:
            continue

        visited.add(curr)
        explored_order.append(curr)
        log_data.append(
            {
                "Step": len(explored_order),
                "Titik Dilewati AI": curr,
                "Wilayah": JAKARTA_NODES[curr]["wilayah"],
                "g(n) Waktu Riil (mnt)": round(g_curr, 1),
                "h(n) Sisa Estimasi (mnt)": round(hitung_heuristik_gps(curr, tujuan), 1),
                "f(n) Skor": round(f_curr, 1),
            }
        )

        if curr == tujuan:
            break

        for tetangga, info in graf[curr].items():
            if tetangga in visited:
                continue
            g_baru = g_curr + info["waktu"]
            if g_baru < g_score[tetangga]:
                g_score[tetangga] = g_baru
                sebelumnya[tetangga] = curr
                h_next = hitung_heuristik_gps(tetangga, tujuan)
                if algoritma == "Dijkstra (UCS)":
                    f_next = g_baru
                elif algoritma == "A* (A-Star)":
                    f_next = g_baru + h_next
                else:
                    f_next = h_next
                heapq.heappush(open_set, (f_next, g_baru, tetangga))

    durasi_ms = (time.perf_counter() - t0) * 1000

    jalur = []
    curr_node = tujuan
    while curr_node is not None:
        jalur.insert(0, curr_node)
        curr_node = sebelumnya[curr_node]

    if not jalur or jalur[0] != awal:
        return None, 0.0, 0.0, explored_order, durasi_ms, pd.DataFrame(log_data)

    total_waktu = sum(graf[jalur[i]][jalur[i + 1]]["waktu"] for i in range(len(jalur) - 1))
    total_jarak = sum(graf[jalur[i]][jalur[i + 1]]["jarak"] for i in range(len(jalur) - 1))

    return jalur, round(total_waktu, 1), round(total_jarak, 2), explored_order, durasi_ms, pd.DataFrame(log_data)


def cari_rute_multi_paket(graf, awal, tujuan, daftar_drop, algoritma):
    """Menyusun urutan antar paket (Multi-Drop) dari titik terdekat lalu menghitung total rute."""
    sisa = [d for d in daftar_drop if d not in (awal, tujuan)]
    urutan = [awal]
    pos = awal
    while sisa:
        next_drop = min(sisa, key=lambda x: hitung_heuristik_gps(pos, x))
        urutan.append(next_drop)
        sisa.remove(next_drop)
        pos = next_drop
    urutan.append(tujuan)

    rute_full = []
    tot_w, tot_j, tot_ms = 0.0, 0.0, 0.0
    all_exp, all_logs = [], []

    for i in range(len(urutan) - 1):
        jlr, wkt, jrk, exp, ms, df_l = cari_rute_ai(graf, urutan[i], urutan[i + 1], algoritma)
        if jlr is None:
            return None, 0.0, 0.0, all_exp, tot_ms, pd.DataFrame()
        rute_full.extend(jlr if i == 0 else jlr[1:])
        tot_w += wkt
        tot_j += jrk
        tot_ms += ms
        all_exp.extend(exp)
        df_l["Paket Ke-"] = f"Drop #{i + 1}"
        all_logs.append(df_l)

    df_final = pd.concat(all_logs, ignore_index=True)
    df_final["Step"] = range(1, len(df_final) + 1)
    return rute_full, round(tot_w, 1), round(tot_j, 2), all_exp, tot_ms, df_final


# ==========================================
# HEADER & SIDEBAR KONTROL KURIR
# ==========================================
st.title("🛵 AI Courier Route Jakarta — Jalan Tikus vs Map Standar")
st.caption(
    "Optimasi Rute Pengantaran Paket Menggunakan **A***, **Dijkstra (UCS)**, dan **Greedy Search** "
    "dengan Pengetahuan Jalur Alternatif Motor di Jakarta."
)

with st.sidebar:
    st.header("📦 Panel Orderan Kurir")

    mode_kurir = st.radio(
        "Gaya Navigasi:",
        [
            "Kurir Lokal (Hafal Jalan Tikus)",
            "Map Standar (Hanya Jalan Utama)",
        ],
        index=0,
        help="Bandingkan kecepatan kurir yang hafal tembusan motor vs yang cuma ikut jalan utama.",
    )
    pakai_jalan_tikus = mode_kurir.startswith("Kurir Lokal")

    algoritma_ai = st.selectbox(
        "Algoritma AI Pencari Rute:",
        ["A* (A-Star)", "Dijkstra (UCS)", "Greedy Best-First Search"],
        index=0,
    )

    st.divider()
    st.subheader("📍 Titik Pickup & Drop Paket")
    daftar_lokasi = list(JAKARTA_NODES.keys())
    titik_awal = st.selectbox("Titik Awal (Hub / Resto):", daftar_lokasi, index=0)
    titik_tujuan = st.selectbox("Tujuan Akhir Customer:", daftar_lokasi, index=11)
    titik_singgah = st.multiselect(
        "Paket Searah (Multi-Drop Opsional):",
        [loc for loc in daftar_lokasi if loc not in (titik_awal, titik_tujuan)],
    )

    st.divider()
    st.subheader("🚦 Kondisi Jalan Jakarta")
    jam_berangkat = st.slider("Jam Narik:", min_value=0, max_value=23, value=17, format="%02d:00")
    _, info_macet = status_jam_jakarta(jam_berangkat)
    st.caption(f"Situasi Lalu Lintas: **{info_macet}**")

    menit_berangkat = st.selectbox("Menit Berangkat:", [0, 15, 30, 45], index=0, format_func=lambda m: f":{m:02d}")

    cuaca = st.selectbox("Kondisi Cuaca:", ["Cerah", "Hujan Ringan", "Hujan Deras (Banjir)"], index=0)

    semua_ruas = [f"{u} ↔ {v}" for u, v, _, jns, _, _ in JAKARTA_EDGES if jns != "tol"]
    ruas_ditutup = st.multiselect("Tutup Jalan / Portal Komplek:", semua_ruas)

if titik_awal == titik_tujuan:
    st.warning("⚠️ Titik Awal dan Tujuan Akhir tidak boleh sama.")
    st.stop()

# Hitung rute aktif & rute pembanding (Map Standar)
graf_aktif, visual_ruas = bangun_graf_jakarta(jam_berangkat, cuaca, pakai_jalan_tikus, ruas_ditutup)
rute_aktif, waktu_aktif, jarak_aktif, exp_aktif, ms_aktif, log_aktif = cari_rute_multi_paket(
    graf_aktif, titik_awal, titik_tujuan, titik_singgah, algoritma_ai
)

graf_standar, _ = bangun_graf_jakarta(jam_berangkat, cuaca, False, ruas_ditutup)
rute_std, waktu_std, jarak_std, _, _, _ = cari_rute_multi_paket(
    graf_standar, titik_awal, titik_tujuan, titik_singgah, algoritma_ai
)

# ==========================================
# KARTU METRIK LAPANGAN KURIR
# ==========================================
m1, m2, m3, m4, m5 = st.columns(5)

if rute_aktif:
    total_menit_hari = jam_berangkat * 60 + menit_berangkat + int(round(waktu_aktif))
    jam_tiba = (total_menit_hari // 60) % 24
    menit_tiba = total_menit_hari % 60
    estimasi_bensin_rp = int(round((jarak_aktif / 45.0) * 10000))

    selisih_waktu = round(waktu_std - waktu_aktif, 1) if rute_std else 0.0
    delta_teks = (
        f"Hemat {selisih_waktu} mnt vs Map Standar"
        if (pakai_jalan_tikus and selisih_waktu > 0)
        else ("Sama dgn Map Standar" if pakai_jalan_tikus else "Tanpa Jalan Tikus")
    )

    m1.metric("Waktu Tempuh", f"{waktu_aktif} Menit", delta_teks)
    m2.metric("Estimasi Tiba (ETA)", f"{jam_tiba:02d}:{menit_tiba:02d} WIB", f"Berangkat {jam_berangkat:02d}:{menit_berangkat:02d}")
    m3.metric("Jarak & Bensin Motor", f"{jarak_aktif} km", f"± Rp {estimasi_bensin_rp:,} Pertalite")
    m4.metric("Node Dievaluasi AI", f"{len(exp_aktif)} Titik", algoritma_ai)
    m5.metric("Kecepatan Proses AI", f"{ms_aktif:.3f} ms", cuaca.split(" ")[0])

    jalur_tikus_dipakai = []
    for i in range(len(rute_aktif) - 1):
        u, v = rute_aktif[i], rute_aktif[i + 1]
        if graf_aktif[u][v]["jenis"] == "tikus":
            jalur_tikus_dipakai.append(f"{u} ↔ {v}")

    st.success(f"**Rute Terbaik ({mode_kurir}):**  {'  ➔  '.join(rute_aktif)}")
    if jalur_tikus_dipakai:
        st.info(f"⚡ **Jalur Tembusan / Jalan Tikus yang Dipakai:** {', '.join(jalur_tikus_dipakai)}")
else:
    st.error("❌ **Rute Terputus!** Akses menuju lokasi customer tertutup banjir atau portal jalan.")

# ==========================================
# TABS: PETA INTERAKTIF JAKARTA & ANALISIS AI
# ==========================================
tab_peta, tab_komparasi, tab_log = st.tabs(
    ["🗺️ Peta Interaktif Jakarta", "⚔️ Benchmark 3 Algoritma AI", "📋 Log Priority Queue & Info Ruas"]
)

with tab_peta:
    edge_terpilih = set()
    if rute_aktif and len(rute_aktif) > 1:
        for i in range(len(rute_aktif) - 1):
            u, v = rute_aktif[i], rute_aktif[i + 1]
            edge_terpilih.add((u, v))
            edge_terpilih.add((v, u))

    data_garis_biasa = []
    data_garis_terpilih = []

    for u, v, jarak, waktu, jenis, kondisi in visual_ruas:
        if kondisi == "tol_skip":
            continue
        p1 = [JAKARTA_NODES[u]["lon"], JAKARTA_NODES[u]["lat"]]
        p2 = [JAKARTA_NODES[v]["lon"], JAKARTA_NODES[v]["lat"]]
        is_best = (u, v) in edge_terpilih

        if is_best:
            data_garis_terpilih.append(
                {
                    "nama_ruas": f"{u} ↔ {v}",
                    "keterangan": f"RUTE TERPILIH ({waktu} mnt | {jarak} km)",
                    "path": [p1, p2],
                }
            )
            continue

        if kondisi in ("blocked", "flood"):
            warna = [248, 81, 73, 210]
            lebar = 55
            ket = "BANJIR / DITUTUP"
        elif jenis == "tikus":
            warna = [46, 204, 113, 190] if kondisi != "tikus_hidden" else [120, 130, 145, 55]
            lebar = 50
            ket = f"Jalan Tikus Motor ({waktu} mnt | {jarak} km)"
        elif kondisi == "macet":
            warna = [235, 87, 87, 195]
            lebar = 65
            ket = f"Jalan Protokol MACET ({waktu} mnt | {jarak} km)"
        else:
            warna = [148, 163, 184, 150]
            lebar = 50
            ket = f"Jalan Protokol ({waktu} mnt | {jarak} km)"

        data_garis_biasa.append(
            {
                "nama_ruas": f"{u} ↔ {v}",
                "keterangan": ket,
                "path": [p1, p2],
                "color": warna,
                "width": lebar,
            }
        )

    data_titik = []
    exp_set = set(exp_aktif)
    for nama, meta in JAKARTA_NODES.items():
        if nama == titik_awal:
            col, rad, peran = [46, 160, 67, 255], 360, "TITIK AWAL (PICKUP)"
        elif nama == titik_tujuan:
            col, rad, peran = [248, 81, 73, 255], 360, "TUJUAN AKHIR (DROP)"
        elif nama in titik_singgah:
            col, rad, peran = [163, 113, 247, 255], 320, "PAKET SEARAH (MULTI-DROP)"
        elif rute_aktif and nama in rute_aktif:
            col, rad, peran = [0, 187, 249, 255], 270, "DILEWATI KURIR"
        elif nama in exp_set:
            col, rad, peran = [210, 153, 34, 230], 210, "DIEKSPLORASI AI"
        else:
            col, rad, peran = [148, 163, 184, 210], 180, "TITIK AREA JAKARTA"

        data_titik.append(
            {
                "nama": nama,
                "wilayah": f"{meta['wilayah']} ({peran})",
                "lat": meta["lat"],
                "lon": meta["lon"],
                "color": col,
                "radius": rad,
            }
        )

    # Layer 1: Garis jaringan jalan latar belakang
    layer_jalan_biasa = pdk.Layer(
        "PathLayer",
        data=data_garis_biasa,
        get_path="path",
        get_color="color",
        get_width="width",
        width_min_pixels=2.5,
        pickable=True,
    )

    # Layer 2: Efek glow & garis utama rute terpilih (paling atas agar super tajam)
    layer_rute_glow = pdk.Layer(
        "PathLayer",
        data=data_garis_terpilih,
        get_path="path",
        get_color=[0, 245, 212, 75],
        get_width=240,
        width_min_pixels=10,
        pickable=False,
    )

    layer_rute_utama = pdk.Layer(
        "PathLayer",
        data=data_garis_terpilih,
        get_path="path",
        get_color=[0, 245, 212, 255],
        get_width=110,
        width_min_pixels=4.5,
        pickable=True,
    )

    # Layer 3: Titik lokasi
    layer_titik = pdk.Layer(
        "ScatterplotLayer",
        data=data_titik,
        get_position="[lon, lat]",
        get_fill_color="color",
        get_line_color=[255, 255, 255, 240],
        line_width_min_pixels=2,
        get_radius="radius",
        pickable=True,
    )

    # Layer 4: Label nama titik dengan kotak gelap di belakang teks agar kontras tinggi
    layer_label = pdk.Layer(
        "TextLayer",
        data=data_titik,
        get_position="[lon, lat]",
        get_text="nama",
        get_size=13,
        get_color=[255, 255, 255, 255],
        background=True,
        get_background_color=[11, 15, 23, 215],
        background_padding=[5, 2],
        get_alignment_baseline="'top'",
        get_pixel_offset=[0, 13],
    )

    view_state = pdk.ViewState(latitude=-6.198, longitude=106.778, zoom=11.7, pitch=15)

    deck = pdk.Deck(
        layers=[layer_jalan_biasa, layer_rute_glow, layer_rute_utama, layer_titik, layer_label],
        initial_view_state=view_state,
        map_style="https://basemaps.cartocdn.com/gl/dark-matter-nolabels-gl-style/style.json",
        tooltip={"text": "{nama}{nama_ruas}\n{wilayah}{keterangan}"},
    )

    st.pydeck_chart(deck, use_container_width=True)
    st.caption(
        "Keterangan Warna Peta: 🟢 **Hijau:** Titik Awal | 🔴 **Merah:** Tujuan Customer | 🟣 **Ungu:** Paket Searah | "
        "🩵 **Garis Cyan Terang:** Rute Terpilih | 🟩 **Garis Hijau:** Jalan Tikus Motor | 🟥 **Garis Merah:** Jalan Macet / Banjir. "
        "*(Arahkan kursor ke garis atau titik untuk melihat detail waktu & jarak)*."
    )

with tab_komparasi:
    st.subheader("⚔️ Perbandingan 3 Algoritma AI (A* vs Dijkstra vs Greedy)")
    rows_comp = []
    for algo_name in ["A* (A-Star)", "Dijkstra (UCS)", "Greedy Best-First Search"]:
        jlr, wkt, jrk, exp, ms, _ = cari_rute_multi_paket(
            graf_aktif, titik_awal, titik_tujuan, titik_singgah, algo_name
        )
        rows_comp.append(
            {
                "Algoritma AI": algo_name,
                "Status": "Optimal" if jlr else "Terputus",
                "Waktu Tempuh (Menit)": wkt if jlr else None,
                "Jarak Total (km)": jrk if jlr else None,
                "Titik Dieksplorasi AI": len(exp),
                "Waktu Hitung (ms)": round(ms, 3),
                "Rute Pilihan": " → ".join(jlr) if jlr else "-",
            }
        )
    st.dataframe(pd.DataFrame(rows_comp), use_container_width=True, hide_index=True)

with tab_log:
    col1, col2 = st.columns([1.2, 1])
    with col1:
        st.subheader(f"📋 Langkah Evaluasi AI ({algoritma_ai})")
        st.dataframe(log_aktif, use_container_width=True, hide_index=True)
    with col2:
        st.subheader("🛣️ Daftar Ruas Jalan Jakarta")
        df_ruas_tbl = pd.DataFrame(
            [
                {
                    "Ruas": f"{u} ↔ {v}",
                    "Tipe": "Jalan Tikus Motor" if jns == "tikus" else ("Jalan Tol (No Motor)" if jns == "tol" else "Protokol"),
                    "Jarak": f"{jrk} km",
                    "Waktu Aktif": "-" if wkt == 0 else f"{wkt} mnt",
                    "Status": stt.upper(),
                }
                for u, v, jrk, wkt, jns, stt in visual_ruas
            ]
        )
        st.dataframe(df_ruas_tbl, use_container_width=True, hide_index=True)