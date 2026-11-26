import streamlit as st
import heapq
import pandas as pd
import matplotlib.pyplot as plt

# Konfigurasi Halaman
st.set_page_config(page_title="Dijkstra Route Finder", page_icon="🗺️", layout="wide")

st.title("🗺️ Pencarian Rute Terpendek — Algoritma Dijkstra")
st.write("Simulasi penentuan jalur paling efisien antar titik lokasi berdasarkan bobot jarak (km).")

# 1. Data Graf (Adjacency List) & Koordinat Titik untuk Visualisasi
graf_kota = {
    "Gudang Pusat": {"Pos A": 4, "Pos B": 2},
    "Pos A": {"Gudang Pusat": 4, "Pos C": 5, "Pos D": 10},
    "Pos B": {"Gudang Pusat": 2, "Pos A": 1, "Pos D": 8, "Pos E": 7},
    "Pos C": {"Pos A": 5, "Pos D": 2, "Titik Tujuan": 6},
    "Pos D": {"Pos A": 10, "Pos B": 8, "Pos C": 2, "Pos E": 3, "Titik Tujuan": 4},
    "Pos E": {"Pos B": 7, "Pos D": 3, "Titik Tujuan": 5},
    "Titik Tujuan": {"Pos C": 6, "Pos D": 4, "Pos E": 5},
}

koordinat = {
    "Gudang Pusat": (0, 2),
    "Pos A": (2, 4),
    "Pos B": (2, 0),
    "Pos C": (5, 4),
    "Pos D": (5, 2),
    "Pos E": (5, 0),
    "Titik Tujuan": (8, 2),
}

# 2. Fungsi Utama Algoritma Dijkstra
def dijkstra(graf, awal, tujuan):
    jarak = {node: float("inf") for node in graf}
    jarak[awal] = 0
    sebelumnya = {node: None for node in graf}
    priority_queue = [(0, awal)]
    visited = set()

    while priority_queue:
        jarak_sekarang, node_sekarang = heapq.heappop(priority_queue)

        if node_sekarang in visited:
            continue
        visited.add(node_sekarang)

        if node_sekarang == tujuan:
            break

        for tetangga, bobot in graf[node_sekarang].items():
            jarak_baru = jarak_sekarang + bobot
            if jarak_baru < jarak[tetangga]:
                jarak[tetangga] = jarak_baru
                sebelumnya[tetangga] = node_sekarang
                heapq.heappush(priority_queue, (jarak_baru, tetangga))

    # Rekonstruksi jalur terpendek dari tujuan ke awal
    jalur = []
    curr = tujuan
    while curr is not None:
        jalur.insert(0, curr)
        curr = sebelumnya[curr]

    if jalur[0] != awal:
        return None, float("inf"), jarak, sebelumnya

    return jalur, jarak[tujuan], jarak, sebelumnya

# 3. Sidebar Input Pengguna
st.sidebar.header("⚙️ Pengaturan Rute")
daftar_titik = list(graf_kota.keys())
titik_awal = st.sidebar.selectbox("Pilih Titik Awal:", daftar_titik, index=0)
titik_tujuan = st.sidebar.selectbox("Pilih Titik Tujuan:", daftar_titik, index=len(daftar_titik) - 1)

# Jalankan perhitungan
jalur_terpendek, total_jarak, semua_jarak, node_sebelumnya = dijkstra(graf_kota, titik_awal, titik_tujuan)

# 4. Tampilan Hasil & Visualisasi
col1, col2 = st.columns([1.4, 1])

with col1:
    st.subheader("Visualisasi Jaringan Rute")
    fig, ax = plt.subplots(figsize=(8, 5))

    # Pasangan edge pada jalur terpendek untuk diwarnai merah
    edge_terpilih = set()
    if jalur_terpendek and len(jalur_terpendek) > 1:
        for i in range(len(jalur_terpendek) - 1):
            u, v = jalur_terpendek[i], jalur_terpendek[i + 1]
            edge_terpilih.add((u, v))
            edge_terpilih.add((v, u))

    # Gambar semua garis (edge) & label bobot jarak
    sudah_digambar = set()
    for u, tetangga_dict in graf_kota.items():
        for v, bobot in tetangga_dict.items():
            if (v, u) in sudah_digambar:
                continue
            sudah_digambar.add((u, v))

            x1, y1 = koordinat[u]
            x2, y2 = koordinat[v]

            is_shortest = (u, v) in edge_terpilih
            warna_garis = "#e63946" if is_shortest else "#adb5bd"
            tebal_garis = 3.5 if is_shortest else 1.5

            ax.plot([x1, x2], [y1, y2], color=warna_garis, linewidth=tebal_garis, zorder=1)

            # Label angka jarak di tengah garis
            mid_x, mid_y = (x1 + x2) / 2, (y1 + y2) / 2
            ax.text(
                mid_x,
                mid_y + 0.15,
                f"{bobot} km",
                fontsize=9,
                fontweight="bold" if is_shortest else "normal",
                color="#d62828" if is_shortest else "#495057",
                ha="center",
                bbox=dict(boxstyle="round,pad=0.2", facecolor="white", edgecolor="none", alpha=0.85),
            )

    # Gambar titik lokasi (node)
    for node, (x, y) in koordinat.items():
        if node == titik_awal:
            warna_node = "#2a9d8f"  # Hijau untuk start
        elif node == titik_tujuan:
            warna_node = "#e76f51"  # Oranye-merah untuk tujuan
        elif jalur_terpendek and node in jalur_terpendek:
            warna_node = "#f4a261"  # Kuning-oranye untuk jalur dilewati
        else:
            warna_node = "#457b9d"  # Biru untuk node lain

        ax.scatter(x, y, s=550, color=warna_node, edgecolors="black", linewidth=1.5, zorder=2)
        ax.text(x, y - 0.42, node, fontsize=9.5, fontweight="bold", ha="center", zorder=3)

    ax.set_xlim(-1, 9)
    ax.set_ylim(-1, 5)
    ax.axis("off")
    st.pyplot(fig)

with col2:
    st.subheader("Hasil Perhitungan")
    if jalur_terpendek:
        st.success(f"**Rute Optimal:** {' ➔ '.join(jalur_terpendek)}")
        st.metric(label="Total Jarak Terpendek", value=f"{total_jarak} km")
    else:
        st.error("Rute tidak ditemukan.")

    st.markdown("**Tabel Jarak Minimum dari Titik Awal:**")
    df_hasil = pd.DataFrame(
        {
            "Titik Lokasi": list(semua_jarak.keys()),
            "Jarak (km)": [
                "∞ (Belum tercapai)" if d == float("inf") else f"{d} km"
                for d in semua_jarak.values()
            ],
            "Titik Sebelumnya": [
                node_sebelumnya[n] if node_sebelumnya[n] else "-" for n in semua_jarak.keys()
            ],
        }
    )
    st.dataframe(df_hasil, use_container_width=True, hide_index=True)