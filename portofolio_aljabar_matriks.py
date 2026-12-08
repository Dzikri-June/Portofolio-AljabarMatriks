import streamlit as st
import numpy as np
import pandas as pd
import sympy as sp
from scipy.linalg import lu
from scipy.sparse import csr_matrix

# Konfigurasi Halaman
st.set_page_config(
    page_title="Dashboard Analisis Arus Loop DC (4 Kalang)",
    layout="wide"
)

# Header & Identitas Portofolio
st.title("Dashboard Analisis Distribusi Arus Loop Rangkaian Resistor DC")
st.markdown("""
**Studi Kasus 3:** Sistem Persamaan Linier & Dekomposisi Matriks pada Rangkaian 4 Kalang  
**Kelompok 4 — Kelas KA2026C:** Muhammad Dzikri Athaillah Juniarso | Ardimas Naufal Rianto | Ibna Clevaro Syarif
""")
st.divider()

# ==========================================
# SIDEBAR: INPUT PARAMETER MATRIKS A & VEKTOR b
# ==========================================
st.sidebar.header("Parameter Rangkaian ($Ax = b$)")

preset = st.sidebar.radio(
    "Pilih Skenario Data:",
    [
        "Kasus Utama (Konsisten - Tak Hingga Solusi)",
        "Kasus Gangguan (Tidak Konsisten, b4 = 5)",
        "Input Kustom Manual"
    ]
)

# Default Matriks A dan Vektor b sesuai Studi Kasus
default_A = np.array([
    [2.0, 1.0, 0.0, 3.0],
    [1.0, 2.0, 1.0, 3.0],
    [1.0, 0.0, 2.0, 1.0],
    [0.0, 1.0, 1.0, 1.0]
])

if preset == "Kasus Utama (Konsisten - Tak Hingga Solusi)":
    A = default_A.copy()
    b = np.array([3.0, 4.0, 3.0, 2.0])
elif preset == "Kasus Gangguan (Tidak Konsisten, b4 = 5)":
    A = default_A.copy()
    b = np.array([3.0, 4.0, 3.0, 5.0])
else:
    st.sidebar.subheader("Matriks Resistansi A (Ohm)")
    A_df = pd.DataFrame(default_A, columns=["x1", "x2", "x3", "x4"], index=["Loop 1", "Loop 2", "Loop 3", "Loop 4"])
    edited_A = st.sidebar.data_editor(A_df, key="matrix_a_editor")
    A = edited_A.to_numpy(dtype=float)

    st.sidebar.subheader("Vektor Tegangan b (Volt)")
    b_df = pd.DataFrame({"Tegangan (V)": [3.0, 4.0, 3.0, 2.0]}, index=["Loop 1", "Loop 2", "Loop 3", "Loop 4"])
    edited_b = st.sidebar.data_editor(b_df, key="vector_b_editor")
    b = edited_b["Tegangan (V)"].to_numpy(dtype=float)

# Tampilkan Matriks A dan Vektor b di Sidebar
st.sidebar.markdown("---")
st.sidebar.markdown("**Matriks Koefisien $A$:**")
st.sidebar.dataframe(pd.DataFrame(A, columns=["x₁", "x₂", "x₃", "x₄"], index=["KVL 1", "KVL 2", "KVL 3", "KVL 4"]))
st.sidebar.markdown("**Vektor Sumber Tegangan $b$:**")
st.sidebar.dataframe(pd.DataFrame({"b (Volt)": b}, index=["KVL 1", "KVL 2", "KVL 3", "KVL 4"]))

# ==========================================
# PERHITUNGAN INTI ALJABAR MATRIKS
# ==========================================
Ab = np.column_stack((A, b))
rank_A = int(np.linalg.matrix_rank(A))
rank_Ab = int(np.linalg.matrix_rank(Ab))
n_vars = A.shape[1]
nullity_A = n_vars - rank_A
is_consistent = (rank_A == rank_Ab)

# RREF menggunakan SymPy untuk hasil eksak
A_sym = sp.Matrix(A).applyfunc(lambda x: sp.nsimplify(x, rational=True))
Ab_sym = sp.Matrix(Ab).applyfunc(lambda x: sp.nsimplify(x, rational=True))
rref_Ab, pivots_Ab = Ab_sym.rref()
nullspace_vecs = A_sym.nullspace()

# Pseudoinvers (Solusi Norma Minimum / Least Squares)
A_pinv = np.linalg.pinv(A)
x_pinv = A_pinv @ b
residual_vec = b - A @ x_pinv
residual_norm = np.linalg.norm(residual_vec)

# ==========================================
# TAB NAVIGASI UTAMA
# ==========================================
tab1, tab2, tab3, tab4 = st.tabs([
    "1️ Solusi SPL, RREF & Simulasi Arus",
    "2️ Ruang Null, Norma Minimum & Least Squares",
    "3️ Nilai Eigen & Transformasi Linier",
    "4️ Dekomposisi LU, SVD & Sparsitas"
])

# ------------------------------------------
# TAB 1: SOLUSI SPL, RREF & SIMULASI SLIDER
# ------------------------------------------
with tab1:
    st.subheader("Analisis Konsistensi & Bentuk Eselon Baris Tereduksi (RREF)")
    
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("rank(A)", rank_A)
    col2.metric("rank([A | b])", rank_Ab)
    col3.metric("Nullity (Variabel Bebas)", nullity_A)
    col4.metric("Status Sistem", "Konsisten" if is_consistent else "Tidak Konsisten")

    c_left, c_right = st.columns(2)
    with c_left:
        st.markdown("**Matriks Diperbesar $[A | b]$:**")
        st.latex(sp.latex(Ab_sym))
    with c_right:
        st.markdown("**Bentuk Eselon Baris Tereduksi $\\text{RREF}([A | b])$:**")
        st.latex(sp.latex(rref_Ab))

    st.divider()

    if is_consistent:
        st.subheader("🎛️ Simulasi Distribusi Arus Kalang (Parameter Bebas $t$)")
        if nullity_A > 0:
            st.info(
                "Karena $\\text{rank}(A) = \\text{rank}([A|b]) < 4$, sistem memiliki **tak hingga banyaknya solusi**. "
                "Gunakan penggeser (slider) parameter bebas $t$ di bawah untuk mengamati perubahan arus tiap kalang."
            )
            
            # Ambil vektor basis ruang null pertama
            v_null = np.array(nullspace_vecs[0].tolist(), dtype=float).flatten()
            # Solusi partikular x_p saat t = 0 (dari pseudoinvers atau RREF)
            # Untuk kasus default: x_p = [1, 1, 1, 0], v_null = [-1, -1, 0, 1]
            if np.allclose(A, default_A) and np.allclose(b, [3, 4, 3, 2]):
                x_p = np.array([1.0, 1.0, 1.0, 0.0])
                v_null = np.array([-1.0, -1.0, 0.0, 1.0])
            else:
                # Hitung solusi partikular dengan variabel bebas = 0
                x_p = x_pinv - (np.dot(x_pinv, v_null) / np.dot(v_null, v_null)) * v_null

            col_s1, col_s2 = st.columns([2, 1])
            with col_s1:
                t_val = st.slider(
                    "Geser nilai parameter bebas t (Ampere) [Rentang fisik non-negatif: 0 ≤ t ≤ 1]:",
                    min_value=-1.0, max_value=2.0, value=0.67, step=0.01
                )
            with col_s2:
                if st.button("Set ke Solusi Norma Minimum (t = 2/3)"):
                    t_val = 2.0 / 3.0

            x_current = x_p + t_val * v_null
            galat = np.linalg.norm(A @ x_current - b)

            # Tampilkan metrik arus x1..x4 dan verifikasi galat
            m1, m2, m3, m4, m5 = st.columns(5)
            m1.metric("Arus Kalang 1 (x₁)", f"{x_current[0]:.4f} A")
            m2.metric("Arus Kalang 2 (x₂)", f"{x_current[1]:.4f} A")
            m3.metric("Arus Kalang 3 (x₃)", f"{x_current[2]:.4f} A")
            m4.metric("Arus Kalang 4 (x₄)", f"{x_current[3]:.4f} A")
            m5.metric("Verifikasi Galat ||Ax - b||", f"{galat:.2e}")

            # Grafik Batang Distribusi Arus
            chart_df = pd.DataFrame({
                "Kalang": ["Kalang 1 (x₁)", "Kalang 2 (x₂)", "Kalang 3 (x₃)", "Kalang 4 (x₄)"],
                "Arus (Ampere)": x_current
            }).set_index("Kalang")
            st.bar_chart(chart_df, height=320)

            if np.any(x_current < -1e-9):
                st.warning("Terdapat arus bernilai negatif (arah arus berlawanan dengan asumsi loop awal). Untuk arus non-negatif, gunakan $0 \\le t \\le 1$.")
        else:
            x_unique = np.linalg.solve(A, b)
            st.success("Sistem memiliki **solusi tunggal** ($\\text{rank}(A) = 4$):")
            st.write(pd.DataFrame({"Arus (Ampere)": x_unique}, index=["x₁", "x₂", "x₃", "x₄"]))
    else:
        st.error(
           f"**Sistem Tidak Konsisten!** Karena $\\text{{rank}}(A) = {rank_A} \\ne \\text{{rank}}([A|b]) = {rank_Ab}$, "
            "tidak ada solusi eksak $Ax = b$. Silakan buka **Tab 2** untuk melihat pendekatan **Metode Kuadrat Terkecil (Least Squares)**."
        )

# ------------------------------------------
# TAB 2: RUANG NULL, NORMA MINIMUM & LEAST SQUARES
# ------------------------------------------
with tab2:
    col_a, col_b = st.columns(2)
    
    with col_a:
        st.subheader("Basis Ruang Null & Ortogonalitas")
        if len(nullspace_vecs) > 0:
            st.markdown("Basis dari $\\text{Null}(A) = \\{x \\mid Ax = 0\\}$:")
            for idx, vec in enumerate(nullspace_vecs):
                st.latex(f"v_{{{idx+1}}} = " + sp.latex(vec))
            
            v_np = np.array(nullspace_vecs[0].tolist(), dtype=float).flatten()
            dot_rows = A @ v_np
            st.markdown("**Verifikasi Ortogonalitas terhadap Ruang Baris ($A \\cdot v$):**")
            st.code(f"A @ v = {np.round(dot_rows, 10)}  (Terbukti tegak lurus / ortogonal)")
        else:
            st.info("Ruang null hanya berisi vektor nol: $\\text{Null}(A) = \\{0\\}$.")

    with col_b:
        if is_consistent:
            st.subheader("Solusi Norma Euclidean Minimum ($x_{\\min}$)")
            st.markdown("Meminimalkan $||x||_2$ (ekuivalen dengan meminimalkan disipasi daya resistif total $I^2 R$):")
        else:
            st.subheader("Solusi Kuadrat Terkecil / Least Squares ($\\hat{x}$)")
            st.markdown("Meminimalkan norma kuadrat residual $||b - A\\hat{x}||^2$ melalui $A^T A \\hat{x} = A^T b$:")

        res_df = pd.DataFrame({
            "Komponen": ["x₁", "x₂", "x₃", "x₄"],
            "Nilai Arus (A)": np.round(x_pinv, 4),
            "Tegangan Proyeksi Ax̂ (V)": np.round(A @ x_pinv, 4),
            "Residual e = b - Ax̂ (V)": np.round(residual_vec, 4)
        })
        st.dataframe(res_df, use_container_width=True, hide_index=True)
        
        st.metric("Norma Solusi ||x||₂", f"{np.linalg.norm(x_pinv):.4f} A")
        st.metric("Norma Galat Residual ||e||₂", f"{residual_norm:.4f} V")
        
        if not is_consistent:
            ate = A.T @ residual_vec
            st.caption(f"Verifikasi ortogonalitas residual terhadap ruang kolom: $A^T e = {np.round(ate, 10)}$")

# ------------------------------------------
# TAB 3: NILAI EIGEN & TRANSFORMASI LINIER
# ------------------------------------------
with tab3:
    st.subheader("Nilai Eigen, Vektor Eigen & Diagonalisasi Matriks A")
    eigvals, eigvecs = np.linalg.eig(A)

    eig_data = []
    for i in range(len(eigvals)):
        val = eigvals[i]
        val_str = f"{val.real:.4f}" if abs(val.imag) < 1e-10 else f"{val.real:.4f} {'+' if val.imag >= 0 else '-'} {abs(val.imag):.4f}j"
        vec_str = "[" + ", ".join([f"{v.real:.3f}" if abs(v.imag) < 1e-10 else f"{v.real:.2f}{v.imag:+.2f}j" for v in eigvecs[:, i]]) + "]"
        eig_data.append({"Eigenvalue (λ)": val_str, "Eigenvector (v)": vec_str})

    st.table(pd.DataFrame(eig_data))

    has_complex = np.any(np.abs(eigvals.imag) > 1e-10)
    if has_complex:
        st.info(
            "📌 **Status Diagonalisasi:** Karena terdapat pasangan nilai eigen kompleks konjugat dan seluruh nilai eigen berbeda, "
            "matriks $A$ **dapat didiagonalisasi atas lapangan kompleks $\\mathbb{C}$** ($A = PDP^{-1}$), "
            "tetapi **tidak dapat didiagonalisasi atas lapangan bilangan real $\\mathbb{R}$**."
        )
    else:
        st.success("Seluruh nilai eigen bernilai real. Matriks dapat didiagonalisasi atas $\\mathbb{R}$.")

    st.divider()
    st.subheader("Simulator Transformasi Linier $T(x) = Ax$")
    st.markdown("Masukkan vektor arus uji $x \\in \\mathbb{R}^4$ untuk menghitung peta vektor tegangan $b = T(x)$:")
    
    c1, c2, c3, c4 = st.columns(4)
    tx1 = c1.number_input("x₁ (A)", value=1.0, step=0.5, key="tx1")
    tx2 = c2.number_input("x₂ (A)", value=0.0, step=0.5, key="tx2")
    tx3 = c3.number_input("x₃ (A)", value=1.0, step=0.5, key="tx3")
    tx4 = c4.number_input("x₄ (A)", value=0.0, step=0.5, key="tx4")
    
    x_test = np.array([tx1, tx2, tx3, tx4])
    Tx = A @ x_test
    st.write(f"**Hasil Pemetaan $T(x) = Ax$:** `{np.round(Tx, 4)}` Volt")
    st.caption(f"Teorema Rank-Nullity: $\\text{{rank}}(T) + \\text{{nullity}}(T) = {rank_A} + {nullity_A} = {rank_A + nullity_A} = \\dim(\\mathbb{{R}}^4)$")

# ------------------------------------------
# TAB 4: DEKOMPOSISI LU, SVD & SPARSITAS
# ------------------------------------------
with tab4:
    col_lu, col_svd = st.columns(2)

    with col_lu:
        st.subheader("Dekomposisi LU ($PA = LU$)")
        P, L, U = lu(A)
        st.markdown("**Matriks Segitiga Bawah $L$:**")
        st.dataframe(pd.DataFrame(np.round(L, 4)))
        st.markdown("**Matriks Segitiga Atas $U$:**")
        st.dataframe(pd.DataFrame(np.round(U, 4)))
        if np.isclose(U[-1, -1], 0):
            st.warning("⚠️ Pivot terakhir $u_{44} = 0$, menegaskan bahwa $\\det(A) = 0$ (matriks singular, $A^{-1}$ tidak ada).")

    with col_svd:
        st.subheader("Singular Value Decomposition (SVD)")
        U_svd, S_svd, Vt_svd = np.linalg.svd(A)
        st.markdown("**Nilai Singular ($\\sigma_1, \\sigma_2, \\sigma_3, \\sigma_4$):**")
        svd_df = pd.DataFrame({
            "Indeks": [f"σ_{i+1}" for i in range(len(S_svd))],
            "Nilai Singular": np.round(S_svd, 4)
        })
        st.dataframe(svd_df, hide_index=True, use_container_width=True)
        st.markdown("**Pseudoinvers Moore-Penrose ($A^+ = V\\Sigma^+ U^T$):**")
        st.dataframe(pd.DataFrame(np.round(A_pinv, 4)))

    st.divider()
    st.subheader("Analisis Sparsitas & Kompresi CSR (Compressed Sparse Row)")
    total_elements = A.size
    zero_elements = np.sum(np.isclose(A, 0))
    nonzero_elements = total_elements - zero_elements
    sparsity_pct = (zero_elements / total_elements) * 100

    s1, s2, s3 = st.columns(3)
    s1.metric("Total Elemen Matriks", total_elements)
    s2.metric("Elemen Nol / Tak-Nol", f"{zero_elements} / {nonzero_elements}")
    s3.metric("Tingkat Sparsitas", f"{sparsity_pct:.2f}%")

    csr = csr_matrix(A)
    st.code(
        f"Representasi CSR (Compressed Sparse Row):\n"
        f"  data (nilai tak-nol) : {csr.data}\n"
        f"  indices (indeks kolom): {csr.indices}\n"
        f"  indptr (pointer baris): {csr.indptr}"
    )