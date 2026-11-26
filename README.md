# Sistem Simulasi Pencarian Rute Pengantaran Paket Cerdas (A*, Dijkstra, dan BFS)

Proyek Ujian Akhir Semester (UAS) Mata Kuliah **Kecerdasan Buatan** — Fakultas Ilmu Komputer, Universitas Pamulang.

- **Nama:** Mochamad Arwani Mahfud
- **NIM:** 241011402040
- **Program Studi:** S1 Teknik Informatika
- **Kategori Proyek:** B. Intelligent Search

## Deskripsi Singkat
Aplikasi berbasis web menggunakan Python dan Streamlit yang membandingkan kinerja tiga algoritma pencarian jalur pada lingkungan grid dua dimensi ($\ge 10 \times 10$) dengan rintangan blokade jalan dan bobot zona kemacetan:
1. **A* (A-Star Search):** Pencarian heuristik menggunakan fungsi evaluasi $f(n) = g(n) + h(n)$ dengan jarak Manhattan.
2. **Dijkstra:** Pencarian biaya seragam (*uniform cost*) berdasarkan akumulasi bobot jalur $g(n)$.
3. **Breadth-First Search (BFS):** Pencarian melebar tanpa memperhitungkan bobot kemacetan.

## Cara Menjalankan di Lokal
```bash
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py

#### 4. `app.py` (Kode Utama Aplikasi AI)
```python
import time
import heapq
from collections import deque
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import streamlit as st

# ==========================================
# KONFIGURASI HALAMAN
# ==========================================
st.set_page_config(
    page_title="UAS AI - Pencarian Rute Cerdas",
    page_icon="🚚",
    layout="wide"
)

# ==========================================
# MODUL INTI AI: ALGORITMA PENCARIAN
# ==========================================
def heuristic_manhattan(a, b):
    """Menghitung jarak heuristik Manhattan h(n) antara titik a dan b."""
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


def get_neighbors(grid, node):
    """Mengambil tetangga 4 arah (Atas, Bawah, Kiri, Kanan) yang valid dan bukan blokade."""
    rows, cols = grid.shape
    r, c = node
    directions = [(-1, 0), (1, 0), (0, -1), (0, 1)]
    neighbors = []
    for dr, dc in directions:
        nr, nc = r + dr, c + dc
        if 0 <= nr < rows and 0 <= nc < cols and grid[nr, nc] != 1:
            # Biaya masuk sel: 1 untuk jalan normal (0), 5 untuk zona macet (2)
            step_cost = 5 if grid[nr, nc] == 2 else 1
            neighbors.append(((nr, nc), step_cost))
    return neighbors


def reconstruct_path(came_from, current):
    """Menyusun ulang jalur dari Goal kembali ke Start."""
    path = [current]
    while current in came_from:
        current = came_from[current]
        path.append(current)
    path.reverse()
    return path


def astar_search(grid, start, goal):
    """Algoritma A* Search: f(n) = g(n) + h(n)."""
    start_time = time.perf_counter()
    open_set = []
    heapq.heappush(open_set, (0, start))
    came_from = {}
    g_score = {start: 0}
    explored_order = []
    visited = set()

    while open_set:
        _, current = heapq.heappop(open_set)
        if current in visited:
            continue
        visited.add(current)
        explored_order.append(current)

        if current == goal:
            elapsed_ms = (time.perf_counter() - start_time) * 1000
            path = reconstruct_path(came_from, current)
            return {
                "found": True,
                "path": path,
                "cost": g_score[goal],
                "steps": len(path) - 1,
                "explored": explored_order,
                "time_ms": elapsed_ms
            }

        for neighbor, step_cost in get_neighbors(grid, current):
            tentative_g = g_score[current] + step_cost
            if tentative_g < g_score.get(neighbor, float("inf")):
                came_from[neighbor] = current
                g_score[neighbor] = tentative_g
                f_score = tentative_g + heuristic_manhattan(neighbor, goal)
                heapq.heappush(open_set, (f_score, neighbor))

    elapsed_ms = (time.perf_counter() - start_time) * 1000
    return {
        "found": False,
        "path": [],
        "cost": None,
        "steps": 0,
        "explored": explored_order,
        "time_ms": elapsed_ms
    }


def dijkstra_search(grid, start, goal):
    """Algoritma Dijkstra: Pencarian biaya minimum g(n) tanpa heuristik."""
    start_time = time.perf_counter()
    open_set = []
    heapq.heappush(open_set, (0, start))
    came_from = {}
    g_score = {start: 0}
    explored_order = []
    visited = set()

    while open_set:
        current_cost, current = heapq.heappop(open_set)
        if current in visited:
            continue
        visited.add(current)
        explored_order.append(current)

        if current == goal:
            elapsed_ms = (time.perf_counter() - start_time) * 1000
            path = reconstruct_path(came_from, current)
            return {
                "found": True,
                "path": path,
                "cost": g_score[goal],
                "steps": len(path) - 1,
                "explored": explored_order,
                "time_ms": elapsed_ms
            }

        for neighbor, step_cost in get_neighbors(grid, current):
            tentative_g = current_cost + step_cost
            if tentative_g < g_score.get(neighbor, float("inf")):
                came_from[neighbor] = current
                g_score[neighbor] = tentative_g
                heapq.heappush(open_set, (tentative_g, neighbor))

    elapsed_ms = (time.perf_counter() - start_time) * 1000
    return {
        "found": False,
        "path": [],
        "cost": None,
        "steps": 0,
        "explored": explored_order,
        "time_ms": elapsed_ms
    }


def bfs_search(grid, start, goal):
    """Algoritma Breadth-First Search (BFS): Pencarian melebar tanpa mempertimbangkan bobot kemacetan."""
    start_time = time.perf_counter()
    queue = deque([start])
    came_from = {}
    visited = {start}
    explored_order = []

    while queue:
        current = queue.popleft()
        explored_order.append(current)

        if current == goal:
            elapsed_ms = (time.perf_counter() - start_time) * 1000
            path = reconstruct_path(came_from, current)
            # Hitung total biaya aktual sepanjang jalur yang dipilih BFS
            total_cost = sum(5 if grid[r, c] == 2 else 1 for r, c in path[1:])
            return {
                "found": True,
                "path": path,
                "cost": total_cost,
                "steps": len(path) - 1,
                "explored": explored_order,
                "time_ms": elapsed_ms
            }

        for neighbor, _ in get_neighbors(grid, current):
            if neighbor not in visited:
                visited.add(neighbor)
                came_from[neighbor] = current
                queue.append(neighbor)

    elapsed_ms = (time.perf_counter() - start_time) * 1000
    return {
        "found": False,
        "path": [],
        "cost": None,
        "steps": 0,
        "explored": explored_order,
        "time_ms": elapsed_ms
    }


# ==========================================
# GENERATOR PETA & SKENARIO UJI
# ==========================================
def generate_grid(size, obstacle_ratio, traffic_ratio, seed, start, goal, block_goal=False):
    """Membuat lingkungan grid 2D: 0 = Jalan Normal, 1 = Blokade, 2 = Zona Macet."""
    rng = np.random.default_rng(seed)
    grid = np.zeros((size, size), dtype=int)

    for r in range(size):
        for c in range(size):
            if (r, c) in (start, goal):
                continue
            roll = rng.random()
            if roll < obstacle_ratio:
                grid[r, c] = 1
            elif roll < obstacle_ratio + traffic_ratio:
                grid[r, c] = 2

    if block_goal:
        # Mengelilingi titik tujuan dengan blokade untuk menguji kasus jalan buntu
        gr, gc = goal
        for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
            nr, nc = gr + dr, gc + dc
            if 0 <= nr < size and 0 <= nc < size and (nr, nc) != start:
                grid[nr, nc] = 1

    return grid


def plot_single_result(grid, result, start, goal, title):
    """Menggambar visualisasi peta grid, area dieksplorasi, dan rute optimal."""
    size = grid.shape[0]
    # Warna dasar RGB untuk setiap sel
    canvas = np.ones((size, size, 3))

    for r in range(size):
        for c in range(size):
            if grid[r, c] == 1:
                canvas[r, c] = [0.15, 0.15, 0.18]  # Hitam gelap: Blokade
            elif grid[r, c] == 2:
                canvas[r, c] = [1.0, 0.78, 0.45]   # Oranye muda: Zona Macet (cost 5)
            else:
                canvas[r, c] = [0.95, 0.96, 0.98]  # Putih abu: Jalan Normal (cost 1)

    # Tandai sel yang dieksplorasi algoritma (biru langit lembut)
    for (r, c) in result["explored"]:
        if (r, c) not in (start, goal):
            if grid[r, c] == 2:
                canvas[r, c] = [0.85, 0.65, 0.75]  # Campuran macet + dieksplorasi
            else:
                canvas[r, c] = [0.68, 0.85, 0.98]

    # Tandai jalur solusi utama (biru tua / cyan terang)
    for (r, c) in result["path"]:
        if (r, c) not in (start, goal):
            canvas[r, c] = [0.05, 0.45, 0.85]

    # Tandai Start (Hijau) dan Goal (Merah)
    canvas[start] = [0.1, 0.75, 0.3]
    canvas[goal] = [0.9, 0.15, 0.2]

    fig, ax = plt.subplots(figsize=(4.6, 4.6))
    ax.imshow(canvas)

    # Gambar garis penghubung rute agar terlihat jelas seperti navigasi
    if result["found"] and len(result["path"]) > 1:
        ys = [p[0] for p in result["path"]]
        xs = [p[1] for p in result["path"]]
        ax.plot(xs, ys, color="#FFD700", linewidth=2.2, marker="o", markersize=3)

    ax.set_xticks(np.arange(-0.5, size, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, size, 1), minor=True)
    ax.grid(which="minor", color="#CCCCCC", linestyle="-", linewidth=0.5)
    ax.tick_params(which="both", bottom=False, left=False, labelbottom=False, labelleft=False)
    ax.set_title(title, fontsize=11, fontweight="bold", pad=8)
    return fig


# ==========================================
# ANTARMUKA PENGGUNA (STREAMLIT UI)
# ==========================================
st.title("🚚 Simulasi Pencarian Rute Pengantaran Paket Cerdas")
st.caption(
    "UAS Kecerdasan Buatan | Mochamad Arwani Mahfud (241011402040) — "
    "Perbandingan Algoritma A*, Dijkstra, dan BFS"
)

tab_simulasi, tab_teori, tab_skenario = st.tabs([
    "🗺️ Simulasi & Perbandingan Rute",
    "📖 Petunjuk & Konsep AI",
    "🧪 Daftar 5 Skenario Pengujian"
])

# ------------------------------------------
# TAB 1: SIMULASI UTAMA
# ------------------------------------------
with tab_simulasi:
    with st.sidebar:
        st.header("⚙️ Pengaturan Skenario Peta")

        preset = st.selectbox(
            "Pilih Preset Skenario Uji:",
            [
                "Custom (Atur Manual)",
                "Skenario 1: Peta 12x12 Rintangan Ringan",
                "Skenario 2: Peta 12x12 Rintangan Padat",
                "Skenario 3: Peta 14x14 Zona Macet Tinggi",
                "Skenario 4: Jalur Buntu (Tidak Ada Rute)",
                "Skenario 5: Peta Skala Besar 18x18"
            ]
        )

        # Terapkan parameter otomatis jika memilih preset skenario
        if preset == "Skenario 1: Peta 12x12 Rintangan Ringan":
            grid_size, obs_pct, traf_pct, seed_val, block_goal = 12, 15, 10, 42, False
        elif preset == "Skenario 2: Peta 12x12 Rintangan Padat":
            grid_size, obs_pct, traf_pct, seed_val, block_goal = 12, 32, 10, 7, False
        elif preset == "Skenario 3: Peta 14x14 Zona Macet Tinggi":
            grid_size, obs_pct, traf_pct, seed_val, block_goal = 14, 15, 45, 21, False
        elif preset == "Skenario 4: Jalur Buntu (Tidak Ada Rute)":
            grid_size, obs_pct, traf_pct, seed_val, block_goal = 12, 20, 10, 10, True
        elif preset == "Skenario 5: Peta Skala Besar 18x18":
            grid_size, obs_pct, traf_pct, seed_val, block_goal = 18, 22, 25, 99, False
        else:
            grid_size = st.slider("Ukuran Grid (N x N):", min_value=10, max_value=20, value=12)
            obs_pct = st.slider("Kepadatan Blokade Jalan (%):", min_value=0, max_value=45, value=20)
            traf_pct = st.slider("Kepadatan Zona Macet (%):", min_value=0, max_value=60, value=20)
            seed_val = st.number_input("Seed Acak Peta:", min_value=1, max_value=999, value=42)
            block_goal = st.checkbox("Simulasikan Tujuan Terblokir Total", value=False)

        st.divider()
        st.subheader("📍 Koordinat Titik Awal & Tujuan")
        col_s1, col_s2 = st.columns(2)
        start_r = col_s1.number_input("Start Baris (Y):", 0, grid_size - 1, 0)
        start_c = col_s2.number_input("Start Kolom (X):", 0, grid_size - 1, 0)

        col_g1, col_g2 = st.columns(2)
        goal_r = col_g1.number_input("Goal Baris (Y):", 0, grid_size - 1, grid_size - 1)
        goal_c = col_g2.number_input("Goal Kolom (X):", 0, grid_size - 1, grid_size - 1)

        if st.button("🔄 Reset / Acak Ulang Peta", use_container_width=True):
            st.rerun()

    start_pos = (int(start_r), int(start_c))
    goal_pos = (int(goal_r), int(goal_c))

    # Validasi Kesalahan Input
    if start_pos == goal_pos:
        st.error(
            "❌ **Validasi Input Gagal:** Koordinat Titik Awal (Start) dan Titik Tujuan (Goal) "
            "tidak boleh berada pada sel yang sama. Silakan ubah koordinat di sidebar."
        )
    else:
        grid_map = generate_grid(
            size=grid_size,
            obstacle_ratio=obs_pct / 100.0,
            traffic_ratio=traf_pct / 100.0,
            seed=int(seed_val),
            start=start_pos,
            goal=goal_pos,
            block_goal=block_goal
        )

        # Jalankan ketiga algoritma pencarian
        res_astar = astar_search(grid_map, start_pos, goal_pos)
        res_dijkstra = dijkstra_search(grid_map, start_pos, goal_pos)
        res_bfs = bfs_search(grid_map, start_pos, goal_pos)

        # Legenda Warna Peta
        st.markdown(
            "**Legenda Peta:** "
            "🟩 **Start (Gudang)** | "
            "🟥 **Goal (Penerima)** | "
            "⬛ **Blokade Jalan** | "
            "🟧 **Zona Macet (Biaya = 5)** | "
            "🟦 **Area Dieksplorasi AI** | "
            "🟨 **Jalur Terpilih**"
        )

        if not res_astar["found"]:
            st.warning(
                "⚠️ **Rute Tidak Ditemukan (Dead-End):** Seluruh jalur menuju titik tujuan tertutup "
                "oleh blokade jalan. AI telah memeriksa seluruh sel yang dapat dijangkau."
            )

        # Visualisasi 3 Kolom Berdampingan
        c1, c2, c3 = st.columns(3)
        with c1:
            fig1 = plot_single_result(grid_map, res_astar, start_pos, goal_pos, "1. A* Search (Heuristik)")
            st.pyplot(fig1)
        with c2:
            fig2 = plot_single_result(grid_map, res_dijkstra, start_pos, goal_pos, "2. Dijkstra (Uniform Cost)")
            st.pyplot(fig2)
        with c3:
            fig3 = plot_single_result(grid_map, res_bfs, start_pos, goal_pos, "3. BFS (Unweighted)")
            st.pyplot(fig3)

        # Tabel Perbandingan Kinerja
        st.subheader("📊 Tabel Perbandingan Kinerja Algoritma")
        df_hasil = pd.DataFrame([
            {
                "Algoritma": "A* (A-Star Search)",
                "Status Rute": "Ditemukan" if res_astar["found"] else "Buntu",
                "Total Biaya (Cost)": res_astar["cost"] if res_astar["found"] else "-",
                "Jumlah Langkah": res_astar["steps"] if res_astar["found"] else "-",
                "Node Dieksplorasi": len(res_astar["explored"]),
                "Waktu Komputasi (ms)": round(res_astar["time_ms"], 4),
            },
            {
                "Algoritma": "Dijkstra",
                "Status Rute": "Ditemukan" if res_dijkstra["found"] else "Buntu",
                "Total Biaya (Cost)": res_dijkstra["cost"] if res_dijkstra["found"] else "-",
                "Jumlah Langkah": res_dijkstra["steps"] if res_dijkstra["found"] else "-",
                "Node Dieksplorasi": len(res_dijkstra["explored"]),
                "Waktu Komputasi (ms)": round(res_dijkstra["time_ms"], 4),
            },
            {
                "Algoritma": "Breadth-First Search (BFS)",
                "Status Rute": "Ditemukan" if res_bfs["found"] else "Buntu",
                "Total Biaya (Cost)": res_bfs["cost"] if res_bfs["found"] else "-",
                "Jumlah Langkah": res_bfs["steps"] if res_bfs["found"] else "-",
                "Node Dieksplorasi": len(res_bfs["explored"]),
                "Waktu Komputasi (ms)": round(res_bfs["time_ms"], 4),
            },
        ])
        st.dataframe(df_hasil, use_container_width=True, hide_index=True)

        # Analisis Otomatis Hasil Pengujian
        st.subheader("🧠 Analisis Penalaran Sistem")
        if res_astar["found"]:
            efisiensi = len(res_dijkstra["explored"]) - len(res_astar["explored"])
            st.info(
                f"**Ringkasan Hasil:**\n"
                f"- **Efisiensi Eksplorasi:** A* mengeksplorasi **{len(res_astar['explored'])} node**, "
                f"lebih hemat **{max(0, efisiensi)} node** dibandingkan Dijkstra "
                f"(**{len(res_dijkstra['explored'])} node**) karena dipandu heuristik Manhattan menuju titik tujuan.\n"
                f"- **Optimalitas Biaya:** A* dan Dijkstra sama-sama menghasilkan biaya tempuh paling efisien "
                f"(**{res_astar['cost']} poin**), sedangkan BFS menghasilkan biaya **{res_bfs['cost']} poin** "
                f"karena BFS hanya menghitung jumlah langkah terpendek tanpa menghindari zona macet (biaya = 5)."
            )
        else:
            st.info(
                f"**Analisis Kegagalan Jalur:** Ketiga algoritma berhenti setelah mengeksplorasi "
                f"**{len(res_astar['explored'])} sel** yang terhubung dari titik Start tanpa menemukan akses ke Goal."
            )

# ------------------------------------------
# TAB 2: PETUNJUK & KONSEP AI
# ------------------------------------------
with tab_teori:
    st.subheader("Cara Menggunakan Aplikasi")
    st.markdown("""
    1. Buka panel **Pengaturan Skenario Peta** di sebelah kiri (sidebar).
    2. Pilih salah satu **Preset Skenario Uji** (Skenario 1–5) atau pilih **Custom** untuk mengatur ukuran grid ($10\\times10$ hingga $20\\times20$), persentase blokade jalan, zona macet, serta koordinat Start dan Goal secara bebas.
    3. Amati visualisasi eksplorasi warna biru muda pada ketiga peta dan bandingkan metrik **Total Biaya**, **Jumlah Langkah**, serta **Node Dieksplorasi** pada tabel hasil.
    4. Gunakan tombol **Reset / Acak Ulang Peta** untuk menjalankan ulang simulasi.
    """)

    st.subheader("Landasan Metode Kecerdasan Buatan")
    st.markdown("""
    - **A* (A-Star Search):** Menggabungkan biaya tempuh aktual dari titik awal $g(n)$ dan estimasi jarak ke tujuan $h(n)$ menggunakan rumus:
      $$f(n) = g(n) + h(n), \\quad h(n) = |x_n - x_{goal}| + |y_n - y_{goal}|$$
    - **Algoritma Dijkstra:** Kasus khusus pencarian biaya seragam tanpa fungsi heuristik ($h(n) = 0$), sehingga menyebar ke segala arah berdasarkan akumulasi bobot terendah.
    - **Breadth-First Search (BFS):** Pencarian melebar lapis demi lapis (*FIFO queue*) yang menjamin jumlah langkah paling sedikit pada graf tak berbobot, tetapi tidak optimal ketika melewati zona kemacetan berbobot tinggi.
    """)

    st.subheader("Keterbatasan Sistem & Pengungkapan Alat Bantu")
    st.markdown("""
    - **Keterbatasan:** Simulasi menggunakan pergerakan 4 arah mata angin (tanpa gerak diagonal) dan bobot lingkungan statis selama satu siklus pencarian.
    - **Pengungkapan Integritas Akademik:** Perancangan struktur antarmuka Streamlit dan penyusunan dokumentasi kode dibantu oleh AI generatif sebagai alat bantu pemrograman, dengan seluruh logika algoritma, parameter pengujian, dan analisis divalidasi oleh mahasiswa.
    """)

# ------------------------------------------
# TAB 3: RINGKASAN 5 SKENARIO UJI UNTUK LAPORAN
# ------------------------------------------
with tab_skenario:
    st.subheader("Panduan 5 Skenario Pengujian Wajib (BAB IV Laporan)")
    st.write("Pilih preset di sidebar sesuai tabel berikut untuk mengambil tangkapan layar (screenshot) bukti pengujian:")
    st.table(pd.DataFrame([
        {
            "Skenario": "Skenario 1",
            "Konfigurasi Input": "Grid 12x12, Blokade 15%, Macet 10%, Start (0,0) -> Goal (11,11)",
            "Hasil yang Diharapkan": "Rute ditemukan; A* mengeksplorasi lebih sedikit node daripada Dijkstra & BFS."
        },
        {
            "Skenario": "Skenario 2",
            "Konfigurasi Input": "Grid 12x12, Blokade Padat 32%, Macet 10%, Start (0,0) -> Goal (11,11)",
            "Hasil yang Diharapkan": "AI berhasil bermanuver melewati lorong sempit tanpa menabrak blokade."
        },
        {
            "Skenario": "Skenario 3",
            "Konfigurasi Input": "Grid 14x14, Blokade 15%, Zona Macet Tinggi 45%",
            "Hasil yang Diharapkan": "A* & Dijkstra memutar menghindari zona macet (biaya lebih hemat dari BFS)."
        },
        {
            "Skenario": "Skenario 4",
            "Konfigurasi Input": "Grid 12x12 dengan tujuan terblokir penuh (Dead-End)",
            "Hasil yang Diharapkan": "Sistem menampilkan peringatan rute buntu tanpa crash/error program."
        },
        {
            "Skenario": "Skenario 5",
            "Konfigurasi Input": "Grid Skala Besar 18x18, Blokade 22%, Macet 25%, Start (0,0) -> Goal (17,17)",
            "Hasil yang Diharapkan": "Selisih efisiensi eksplorasi node A* terlihat sangat signifikan dibanding Dijkstra."
        }
    ]))