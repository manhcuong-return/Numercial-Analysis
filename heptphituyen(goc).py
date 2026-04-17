import numpy as np
import itertools
import sympy as sp
from itertools import product as iprod


# ==========================================
# HÀM LẶP ĐIỂM CỐ ĐỊNH
# ==========================================
def fixed_point_iteration(G, x0, mode, q=None, tol=1e-6, num_iters=10):
    """
    mode=1: lặp đúng num_iters vòng
    mode=2: lặp đến khi ||x_new - x||_inf < tol
    q     : hằng số co (nếu có, hiển thị thêm cột sai số tuyệt đối và tương đối hậu nghiệm)
    """
    x = np.array(x0, dtype=float)
    n = len(x)
    col_x_width = n * 20 + 4
    has_q = (q is not None and 0 < q < 1)

    if has_q:
        header = (f"{'Vong lap':<10} | {'Gia tri X':<{col_x_width}} "
                  f"| {'||Dx||inf':>14} | {'SS tuyet doi HN':>18} | {'SS tuong doi HN':>18}")
    else:
        header = (f"{'Vong lap':<10} | {'Gia tri X':<{col_x_width}} "
                  f"| {'||Dx||inf':>14}")

    print(f"\n{header}")
    print("-" * len(header))
    print(f"{0:<10} | {_fmt_vec(x):<{col_x_width}} | {'---':>14}"
          + (f" | {'---':>18} | {'---':>18}" if has_q else ""))

    for k in range(1, num_iters + 1):
        x_new = G(x)

        if not np.all(np.isfinite(x_new)):
            print("-" * len(header))
            print(f"[!] PHAN KY o vong lap {k}. Thu diem xuat phat hoac G(X) khac.")
            return x_new, k

        delta = np.linalg.norm(x_new - x, ord=np.inf)

        if has_q:
            # Sai số tuyệt đối hậu nghiệm
            post_abs = (q / (1 - q)) * delta

            # Sai số tương đối hậu nghiệm: (q/(1-q)) * ||Dx|| / ||x_new||_inf
            norm_x_new = np.linalg.norm(x_new, ord=np.inf)
            if norm_x_new > 1e-15:
                post_rel = post_abs / norm_x_new
            else:
                post_rel = float('inf')

            print(f"{k:<10} | {_fmt_vec(x_new):<{col_x_width}} "
                  f"| {delta:>14.2e} | {post_abs:>18.2e} | {post_rel:>17.4f}%")
        else:
            print(f"{k:<10} | {_fmt_vec(x_new):<{col_x_width}} | {delta:>14.2e}")

        if mode == 2 and delta < tol:
            print("-" * len(header))
            msg = f"[*] HOI TU sau {k} vong lap (||Dx|| = {delta:.2e} < eps = {tol:.2e})."
            if has_q:
                msg += f"\n    SS tuyet doi HN <= {post_abs:.2e}  |  SS tuong doi HN <= {post_rel:.4f}%"
            print(msg)
            return x_new, k

        x = x_new

    print("-" * len(header))
    if mode == 1:
        print(f"[*] Da hoan thanh dung {num_iters} vong lap.")
    else:
        print(f"[!] Da dat gioi han {num_iters} vong lap ma chua du nho.")
    return x, num_iters


def _fmt_vec(v):
    return "[" + ",  ".join(f"{val:>18.12f}" for val in v) + "]"


# ==========================================
# KIỂM TRA PHI(D) ⊆ D
# ==========================================
def check_phi_maps_domain(expressions, var_names, domain, n_sample=15):
    """
    Kiểm tra xem với mỗi thành phần G_i, ta có:
        min_{x in D} G_i(x) >= a_i   và   max_{x in D} G_i(x) <= b_i
    hay không.

    Chiến lược tìm min/max: kết hợp
      1. Các đỉnh (corners) của D
      2. Điểm cực trị: giải dG_i/dx_k = 0 trong D
      3. Lưới đều n_sample^n điểm
    """
    n = len(var_names)
    syms = [sp.Symbol(v) for v in var_names]
    sym_map = {v: s for v, s in zip(var_names, syms)}

    SP_ENV = {
        'sin': sp.sin, 'cos': sp.cos, 'tan': sp.tan,
        'asin': sp.asin, 'acos': sp.acos, 'atan': sp.atan,
        'exp': sp.exp, 'log': sp.log, 'sqrt': sp.sqrt, 'abs': sp.Abs,
        'pi': sp.pi, 'e': sp.E,
        **sym_map,
    }

    G_sym = [sp.sympify(expr, locals=SP_ENV) for expr in expressions]

    sep = "=" * 65
    sep2 = "-" * 65
    print(f"\n{sep}")
    print("  KIEM TRA PHI(D) ⊆ D")
    print(sep)

    corners = list(iprod(*[(a, b) for (a, b) in domain]))
    grids   = [np.linspace(a, b, n_sample) for (a, b) in domain]
    grid_pts = list(iprod(*grids))

    all_ok = True

    for i in range(n):
        ai, bi = domain[i]
        gi_sym = G_sym[i]

        try:
            gi_func = sp.lambdify(syms, gi_sym, modules=['numpy'])
        except Exception:
            gi_func = None

        # Thu thập ứng viên
        candidates = list(corners)

        # Điểm cực trị
        for k, sk in enumerate(syms):
            try:
                dg = sp.diff(gi_sym, sk)
                if dg == 0:
                    continue
                sols = sp.solve(dg, sk)
                for sol in sols:
                    try:
                        sol_c = complex(sol.evalf())
                        if abs(sol_c.imag) > 1e-8:
                            continue
                        sol_r = float(sol_c.real)
                        ak, bk = domain[k]
                        if not (ak <= sol_r <= bk):
                            continue
                        other_grids = [
                            np.linspace(domain[m][0], domain[m][1], 5)
                            for m in range(n) if m != k
                        ]
                        for other_vals in iprod(*other_grids):
                            pt = []
                            oi = 0
                            for m in range(n):
                                if m == k:
                                    pt.append(sol_r)
                                else:
                                    pt.append(float(other_vals[oi])); oi += 1
                            candidates.append(tuple(pt))
                    except Exception:
                        pass
            except Exception:
                pass

        candidates += grid_pts  # lưới đều

        # Tính min/max
        min_val =  float('inf')
        max_val = -float('inf')
        min_pt = max_pt = None

        for pt in candidates:
            try:
                pt_f = [float(v) for v in pt]
                if not all(domain[m][0] <= pt_f[m] <= domain[m][1] for m in range(n)):
                    continue
                if gi_func is not None:
                    val = float(gi_func(*pt_f))
                else:
                    val = float(gi_sym.subs(zip(syms, pt_f)).evalf())
                if not np.isfinite(val):
                    continue
                if val < min_val:
                    min_val = val; min_pt = pt_f
                if val > max_val:
                    max_val = val; max_pt = pt_f
            except Exception:
                pass

        # Kết luận cho thành phần i
        ok_lo = (min_val >= ai - 1e-12)
        ok_hi = (max_val <= bi + 1e-12)
        ok    = ok_lo and ok_hi

        if not ok:
            all_ok = False

        status = "[OK]" if ok else "[!!]"
        print(f"\n  Thanh phan G{i+1}  (can: [{ai}, {bi}]):")
        print(f"    min G{i+1} ~ {min_val:.8f}  tai {_fmt_pt(min_pt)}  "
              f"{'(>= a_i OK)' if ok_lo else f'(< a_i = {ai} => VI PHAM!)'}")
        print(f"    max G{i+1} ~ {max_val:.8f}  tai {_fmt_pt(max_pt)}  "
              f"{'(<= b_i OK)' if ok_hi else f'(> b_i = {bi} => VI PHAM!)'}")
        print(f"    {status} G{i+1}(D) {'⊆' if ok else '⊄'} [{ai}, {bi}]")

    print(f"\n{sep2}")
    if all_ok:
        print("  [OK] PHI(D) ⊆ D  =>  Ham G bao toan mien D.")
    else:
        print("  [!!] PHI(D) ⊄ D  =>  Ham G KHONG bao toan mien D!")
        print("       Dinh ly diem co dinh co the KHONG ap dung duoc.")
        print("       Goi y: thu thu hep mien D hoac dung diem xuat phat gan nghiem.")
    print(sep)

    return all_ok


def _fmt_pt(pt):
    if pt is None:
        return "?"
    return "[" + ", ".join(f"{v:.4f}" for v in pt) + "]"


# ==========================================
# TÌM MIỀN D* BẤT BIẾN: PHI(D*) ⊆ D*
# ==========================================
def _range_of_G_on_D(G_sym, syms, domain, n_sample=12):
    """
    Trả về (lo, hi) mỗi thành phần: lo[i] = min G_i trên D, hi[i] = max G_i trên D.
    Dùng: đỉnh corners + điểm cực trị (giải dG_i/dx_k=0) + lưới đều.
    """
    n = len(syms)
    corners  = list(iprod(*[(a, b) for (a, b) in domain]))
    grids    = [np.linspace(a, b, n_sample) for (a, b) in domain]
    grid_pts = list(iprod(*grids))

    lo = np.full(n,  np.inf)
    hi = np.full(n, -np.inf)

    for i, gi_sym in enumerate(G_sym):
        try:
            gi_func = sp.lambdify(syms, gi_sym, modules=['numpy'])
        except Exception:
            gi_func = None

        candidates = list(corners)

        # Điểm cực trị: giải dG_i/dx_k = 0
        for k, sk in enumerate(syms):
            try:
                dg = sp.diff(gi_sym, sk)
                if dg == 0:
                    continue
                sols = sp.solve(dg, sk)
                for sol in sols:
                    try:
                        sol_c = complex(sol.evalf())
                        if abs(sol_c.imag) > 1e-8:
                            continue
                        sol_r = float(sol_c.real)
                        ak, bk = domain[k]
                        if not (ak <= sol_r <= bk):
                            continue
                        other_grids = [
                            np.linspace(domain[m][0], domain[m][1], 4)
                            for m in range(n) if m != k
                        ]
                        for other_vals in iprod(*other_grids):
                            pt = []
                            oi = 0
                            for m in range(n):
                                if m == k:
                                    pt.append(sol_r)
                                else:
                                    pt.append(float(other_vals[oi])); oi += 1
                            candidates.append(tuple(pt))
                    except Exception:
                        pass
            except Exception:
                pass

        candidates += grid_pts

        for pt in candidates:
            try:
                pt_f = [float(v) for v in pt]
                if not all(domain[m][0] <= pt_f[m] <= domain[m][1] for m in range(n)):
                    continue
                val = (float(gi_func(*pt_f)) if gi_func is not None
                       else float(gi_sym.subs(zip(syms, pt_f)).evalf()))
                if not np.isfinite(val):
                    continue
                lo[i] = min(lo[i], val)
                hi[i] = max(hi[i], val)
            except Exception:
                pass

    return lo, hi


def find_invariant_domain(expressions, var_names, search_domain,
                          n_sample=12, max_iter=60, tol=1e-8, min_width=1e-5):
    """
    Tìm miền D* ⊆ search_domain sao cho Phi(D*) ⊆ D*.

    Thuật toán lặp co miền:
        D_0 = search_domain
        D_{k+1} = range(G, D_k) ∩ search_domain
    Dừng khi:
      - ||D_{k+1} - D_k||_inf < tol  (hội tụ hình học), HOẶC
      - width(D_k) < min_width        (co về điểm bất động — bình thường với q nhỏ)
      - D suy biến hoàn toàn (rỗng)

    Lý do giao với search_domain: giữ cho D không vượt ra ngoài
    vùng người dùng quan tâm, và ngăn miền phình ra khi G không co.
    min_width: độ rộng tối thiểu mỗi chiều — nếu nhỏ hơn, dùng
               miền cuối cùng còn hợp lệ (tránh trả về điểm đơn).
    """
    n   = len(var_names)
    syms = [sp.Symbol(v) for v in var_names]
    sym_map = {v: s for v, s in zip(var_names, syms)}
    SP_ENV = {
        'sin': sp.sin, 'cos': sp.cos, 'tan': sp.tan,
        'asin': sp.asin, 'acos': sp.acos, 'atan': sp.atan,
        'exp': sp.exp, 'log': sp.log, 'sqrt': sp.sqrt, 'abs': sp.Abs,
        'pi': sp.pi, 'e': sp.E, **sym_map,
    }
    G_sym = [sp.sympify(expr, locals=SP_ENV) for expr in expressions]

    sep  = "=" * 68
    sep2 = "-" * 68
    print(f"\n{sep}")
    print("  TIM MIEN D* BAT BIEN  (PHI(D*) ⊆ D*)")
    print(f"  Thuat toan: D_{{k+1}} = range(G, D_k) ∩ D_search,  tol = {tol:.0e}")
    print(sep)

    # Chuyển search_domain về mảng NumPy để tiện xử lý
    lo_s = np.array([a for a, _ in search_domain], dtype=float)
    hi_s = np.array([b for _, b in search_domain], dtype=float)

    # Kiểm tra search_domain hợp lệ
    if np.any(lo_s >= hi_s):
        print("  [Loi] Mien tim kiem khong hop le (a >= b).")
        return None

    lo_cur = lo_s.copy()
    hi_cur = hi_s.copy()

    print(f"\n  {'Iter':<6} | {'Mien hien tai D_k':^{n*22}} | {'Bien doi max':>14} | {'Width min':>12}")
    print(f"  {sep2}")

    def _domain_str(lo, hi):
        parts = [f"[{lo[i]:.6f}, {hi[i]:.6f}]" for i in range(n)]
        return "  x  ".join(parts)

    widths_0 = hi_cur - lo_cur
    print(f"  {'0':<6} | {_domain_str(lo_cur, hi_cur)} | {'---':>14} | {np.min(widths_0):>12.2e}")

    history    = []          # lưu để phát hiện dao động
    last_valid = (lo_cur.copy(), hi_cur.copy())   # miền hợp lệ cuối cùng

    converge_reason = "max_iter"

    for k in range(1, max_iter + 1):
        domain_cur = list(zip(lo_cur.tolist(), hi_cur.tolist()))

        # Tính range của G trên D_k
        lo_img, hi_img = _range_of_G_on_D(G_sym, syms, domain_cur, n_sample=n_sample)

        if np.any(~np.isfinite(lo_img)) or np.any(~np.isfinite(hi_img)):
            print(f"\n  [!!] G vo han tren D_{k-1}. Dung lai.")
            converge_reason = "inf"; break

        # Giao với search_domain
        lo_new = np.maximum(lo_img, lo_s)
        hi_new = np.minimum(hi_img, hi_s)
        widths = hi_new - lo_new

        change = max(np.max(np.abs(lo_new - lo_cur)),
                     np.max(np.abs(hi_new - hi_cur)))

        # Kiểm tra suy biến hoàn toàn (miền rỗng)
        if np.any(widths < 0):
            print(f"\n  [!!] Mien rong (lo > hi) tai iter {k}. Dung, dung mien cuoi hop le.")
            converge_reason = "empty"; break

        print(f"  {k:<6} | {_domain_str(lo_new, hi_new)} | {change:>14.2e} | {np.min(widths):>12.2e}")

        # Miền co về điểm bất động (min width quá nhỏ) — bình thường khi q nhỏ
        if np.any(widths < min_width):
            print(f"\n  [*] Mien co ve diem bat dong (min width < {min_width:.0e}).")
            print(f"      Dung tai iter {k}, dung mien cuoi co width hop le.")
            converge_reason = "fixed_point"; break

        last_valid = (lo_new.copy(), hi_new.copy())

        # Phát hiện dao động chu kỳ 2
        if len(history) >= 2:
            prev_lo, prev_hi = history[-2]
            osc = max(np.max(np.abs(lo_new - prev_lo)),
                      np.max(np.abs(hi_new - prev_hi)))
            if osc < tol:
                print(f"\n  [!] Dao dong chu ky 2 tai iter {k}. Lay trung binh.")
                lo_new = (lo_new + lo_cur) / 2
                hi_new = (hi_new + hi_cur) / 2
                last_valid = (lo_new.copy(), hi_new.copy())
                converge_reason = "oscillation"; break

        history.append((lo_cur.copy(), hi_cur.copy()))
        lo_cur, hi_cur = lo_new, hi_new

        if change < tol:
            print(f"\n  [OK] HOI TU sau {k} vong lap (bien doi = {change:.2e} < tol = {tol:.0e}).")
            converge_reason = "tol"; break
    else:
        print(f"\n  [!] Chua hoi tu sau {max_iter} vong lap. Su dung mien cuoi cung.")

    lo_cur, hi_cur = last_valid

    # ---- Tổng kết ----
    found_domain = list(zip(lo_cur.tolist(), hi_cur.tolist()))

    print(f"\n{sep2}")
    print("  KET QUA:")
    for i in range(n):
        orig = f"[{search_domain[i][0]}, {search_domain[i][1]}]"
        found = f"[{lo_cur[i]:.8f}, {hi_cur[i]:.8f}]"
        shrink = ((search_domain[i][1] - search_domain[i][0]) -
                  (hi_cur[i] - lo_cur[i]))
        print(f"    {var_names[i]}: {orig}  =>  {found}  (thu hep {shrink:.4f})")

    # Xác minh lại Phi(D*) ⊆ D* với n_sample lớn hơn
    lo_verify, hi_verify = _range_of_G_on_D(G_sym, syms, found_domain,
                                             n_sample=max(n_sample, 20))
    all_ok = (np.all(lo_verify >= lo_cur - 1e-10) and
              np.all(hi_verify <= hi_cur + 1e-10))

    print(f"\n  Xac minh Phi(D*) ⊆ D* (n_sample={max(n_sample,20)}):")
    for i in range(n):
        ok_lo = lo_verify[i] >= lo_cur[i] - 1e-10
        ok_hi = hi_verify[i] <= hi_cur[i] + 1e-10
        ok_i  = ok_lo and ok_hi
        mark  = "[OK]" if ok_i else "[!!]"
        print(f"    {mark} G{i+1}(D*) ⊆ [{lo_cur[i]:.6f}, {hi_cur[i]:.6f}]  "
              f"(thuc te [{lo_verify[i]:.6f}, {hi_verify[i]:.6f}])")

    print(f"\n  => Phi(D*) {'⊆' if all_ok else '⊄'} D*  :  "
          f"{'DAT!' if all_ok else 'CHUA DAT - thu tang n_sample hoac mo rong mien.'}")
    print(sep)

    return found_domain if all_ok else None


# ==========================================
# PHUONG PHAP 1: TINH q BANG DAO HAM RIENG (SYMPY)
# ==========================================
def compute_q_symbolic(expressions, var_names, domain, n_sample=12):
    """
    Tinh q = max_i sum_j M_ij, voi M_ij = max_{x in D} |dG_i/dx_j|
    """
    n = len(var_names)
    syms = [sp.Symbol(v) for v in var_names]
    sym_map = {v: s for v, s in zip(var_names, syms)}

    SP_ENV = {
        'sin': sp.sin, 'cos': sp.cos, 'tan': sp.tan,
        'asin': sp.asin, 'acos': sp.acos, 'atan': sp.atan,
        'exp': sp.exp, 'log': sp.log, 'log10': sp.log,
        'sqrt': sp.sqrt, 'abs': sp.Abs,
        'pi': sp.pi, 'e': sp.E,
        **sym_map,
    }

    G_sym = [sp.sympify(expr, locals=SP_ENV) for expr in expressions]

    sep = "-" * 60
    print(f"\n{sep}")
    print("  Ma tran Jacobian J_G (dao ham rieng ky hieu):")
    print(sep)
    J_sym = []
    for i in range(n):
        row = []
        for j in range(n):
            dij = sp.simplify(sp.diff(G_sym[i], syms[j]))
            row.append(dij)
            print(f"  dG{i+1}/d{var_names[j]} = {dij}")
        J_sym.append(row)

    print(f"\n{sep}")
    print("  Tim max |dG_i/dx_j| tren D:")
    print(sep)
    M     = np.zeros((n, n))
    M_pts = [[None] * n for _ in range(n)]

    corners = list(iprod(*[(a, b) for (a, b) in domain]))

    for i in range(n):
        for j in range(n):
            dij_sym = J_sym[i][j]

            try:
                dij_func = sp.lambdify(syms, dij_sym, modules=['numpy'])
            except Exception:
                dij_func = None

            candidates = list(corners)

            for k, sk in enumerate(syms):
                try:
                    d2 = sp.diff(dij_sym, sk)
                    if d2 == 0:
                        continue
                    sols = sp.solve(d2, sk)
                    for sol in sols:
                        try:
                            sol_c = complex(sol.evalf())
                            if abs(sol_c.imag) > 1e-8:
                                continue
                            sol_r = float(sol_c.real)
                            ak, bk = domain[k]
                            if not (ak <= sol_r <= bk):
                                continue
                            other_grids = [
                                np.linspace(domain[m][0], domain[m][1], 5)
                                for m in range(n) if m != k
                            ]
                            for other_vals in iprod(*other_grids):
                                pt = []
                                oi = 0
                                for m in range(n):
                                    if m == k:
                                        pt.append(sol_r)
                                    else:
                                        pt.append(float(other_vals[oi])); oi += 1
                                candidates.append(tuple(pt))
                        except Exception:
                            pass
                except Exception:
                    pass

            grids = [np.linspace(a, b, n_sample) for (a, b) in domain]
            for pt in iprod(*grids):
                candidates.append(pt)

            max_val = 0.0
            max_pt  = None
            for pt in candidates:
                try:
                    pt_f = [float(v) for v in pt]
                    if not all(domain[m][0] <= pt_f[m] <= domain[m][1] for m in range(n)):
                        continue
                    if dij_func is not None:
                        val = abs(float(dij_func(*pt_f)))
                    else:
                        val = abs(float(dij_sym.subs(zip(syms, pt_f)).evalf()))
                    if np.isfinite(val) and val > max_val:
                        max_val = val
                        max_pt  = pt_f
                except Exception:
                    pass

            M[i][j]     = max_val
            M_pts[i][j] = max_pt
            pt_str = "[" + ", ".join(f"{v:.4f}" for v in max_pt) + "]" if max_pt else "?"
            print(f"  max|dG{i+1}/d{var_names[j]}| = {max_val:.8f}  tai {pt_str}")

    print(f"\n{sep}")
    print("  Tong hang cua M  (q = max tong hang):")
    print(sep)
    row_sums = np.sum(M, axis=1)
    for i in range(n):
        parts = " + ".join(f"{M[i][j]:.6f}" for j in range(n))
        print(f"  Hang {i+1}: {parts} = {row_sums[i]:.8f}")
    best_row = int(np.argmax(row_sums))
    q = float(row_sums[best_row])
    print(f"\n  => q = {q:.8f}  (hang {best_row+1})")
    print(sep)

    return q, J_sym, M


# ==========================================
# PHUONG PHAP 2: TINH q BANG JACOBIAN SO HOC
# ==========================================
def compute_q_numerical(G, domain, n_vars, n_samples=20):
    h = 1e-7
    grids = [np.linspace(a, b, n_samples) for (a, b) in domain]
    q_max = 0.0
    x_argmax = None

    for pt in itertools.product(*grids):
        x = np.array(pt, dtype=float)
        try:
            Gx = G(x)
            if not np.all(np.isfinite(Gx)):
                continue
            J = np.zeros((n_vars, n_vars))
            for j in range(n_vars):
                xh = x.copy(); xh[j] += h
                Gxh = G(xh)
                if not np.all(np.isfinite(Gxh)):
                    J[:, j] = np.inf; break
                J[:, j] = (Gxh - Gx) / h
            norm_J = np.max(np.sum(np.abs(J), axis=1))
            if norm_J > q_max:
                q_max = norm_J; x_argmax = x.copy()
        except Exception:
            continue

    return q_max, x_argmax


# ==========================================
# MOI TRUONG TOAN HOC CHO eval()
# ==========================================
MATH_ENV = {
    "sin": np.sin, "cos": np.cos, "tan": np.tan,
    "asin": np.arcsin, "acos": np.arccos, "atan": np.arctan, "atan2": np.arctan2,
    "exp": np.exp, "log": np.log, "log10": np.log10, "log2": np.log2,
    "sqrt": np.sqrt, "abs": np.abs, "sign": np.sign,
    "ceil": np.ceil, "floor": np.floor, "round": np.round,
    "pi": np.pi, "e": np.e,
}


# ==========================================
# CHUONG TRINH CHINH
# ==========================================
if __name__ == "__main__":
    np.set_printoptions(precision=12, floatmode='fixed')

    print("=" * 55)
    print("     PHUONG PHAP LAP DIEM CO DINH  X = G(X)")
    print("=" * 55)

    # ---- Bước 1: Khai báo hệ ----
    print("\n--- BUOC 1: THIET LAP HE PHUONG TRINH ---")
    num_vars  = int(input("So luong an (VD: 3): "))
    var_names = input("Ten cac an, cach nhau khoang trang (VD: x1 x2 x3): ").split()
    if len(var_names) != num_vars:
        print("Loi: so ten an khong khop!"); exit()

    print("\nNhap G(X) sao cho X = G(X). Cu phap Python: sin, cos, exp, sqrt, x**2 ...")
    expressions = []
    for var in var_names:
        expressions.append(input(f"  {var} = "))

    def G_dynamic(vals):
        local_env = {name: val for name, val in zip(var_names, vals)}
        env = {**MATH_ENV, **local_env, "__builtins__": None}
        return np.array([eval(expr, env) for expr in expressions], dtype=float)

    # ---- Bước 2: Điểm xuất phát ----
    print("\n--- BUOC 2: DIEM XUAT PHAT ---")
    x0 = [float(input(f"  {v}0 = ")) for v in var_names]

    # ---- Bước 3: Tính q và kiểm tra Phi(D) ⊆ D ----
    print("\n--- BUOC 3: TINH HANG SO LIPSCHITZ q ---")
    print("  1. Dao ham rieng ky hieu (SymPy) + tim max tung phan tu tren D  <- chinh xac")
    print("  2. Jacobian so hoc (sai phan huu han tren luoi)                 <- nhanh hon")
    print("  3. Bo qua")
    chon_q = input("Lua chon (1/2/3): ").strip()

    q = None
    domain = None

    if chon_q in ('1', '2'):
        n_samp = int(input("So diem luoi moi chieu (VD: 12): ") or "12")

        # ---- Hỏi: nhập D thủ công hay tìm tự động ----
        print("\n  Chon cach xac dinh mien D:")
        print("    1. Nhap D thu cong")
        print("    2. Tu dong tim D* bat bien (PHI(D*) ⊆ D*) tu mien tim kiem rong")
        chon_D = input("  Lua chon (1/2): ").strip()

        if chon_D == '2':
            print("\nNhap mien TIM KIEM rong D_search = [a1,b1] x ... (co the lon):")
            search_domain = []
            for v in var_names:
                a = float(input(f"  {v}: a = "))
                b = float(input(f"  {v}: b = "))
                search_domain.append((a, b))

            tol_D     = float(input("  Nguong hoi tu tol (VD: 1e-8): ") or "1e-8")
            min_width = float(input("  Do rong toi thieu moi chieu (VD: 1e-4): ") or "1e-4")
            max_it    = int(input("  So vong lap toi da (VD: 60): ") or "60")

            print("\nDang tim mien D* bat bien ...")
            domain = find_invariant_domain(
                expressions, var_names, search_domain,
                n_sample=n_samp, max_iter=max_it, tol=tol_D, min_width=min_width)

            if domain is None:
                print("\n  Khong tim duoc D* hop le.")
                tiep = input("  Nhap D thu cong va tiep tuc? (y/n): ").strip().lower()
                if tiep != 'y':
                    exit()
                chon_D = '1'   # fallback về nhập tay

        if chon_D != '2' or domain is None:
            print("\nNhap mien D = [a1,b1] x ... x [an,bn]:")
            domain = []
            for v in var_names:
                a = float(input(f"  {v}: a = "))
                b = float(input(f"  {v}: b = "))
                domain.append((a, b))

            # Kiểm tra Phi(D) ⊆ D
            print("\nDang kiem tra PHI(D) ⊆ D ...")
            phi_ok = check_phi_maps_domain(expressions, var_names, domain, n_sample=n_samp)
            if not phi_ok:
                # Gợi ý tìm tự động
                print("\n  Ham G khong bao toan D.")
                auto = input("  Thu tu dong tim D* bat bien tu D nay? (y/n): ").strip().lower()
                if auto == 'y':
                    domain_found = find_invariant_domain(
                        expressions, var_names, domain,
                        n_sample=n_samp, max_iter=60, tol=1e-8, min_width=1e-5)
                    if domain_found is not None:
                        domain = domain_found
                        print(f"\n  Dung D* = {domain}")
                    else:
                        tiep = input("  Van tiep tuc voi D cu? (y/n): ").strip().lower()
                        if tiep != 'y':
                            exit()
                else:
                    tiep = input("  Van tiep tuc? (y/n): ").strip().lower()
                    if tiep != 'y':
                        exit()

        if chon_q == '1':
            print("\nDang tinh dao ham rieng va tim max tren D ...")
            q, _, _ = compute_q_symbolic(expressions, var_names, domain, n_sample=n_samp)
        else:
            total = n_samp ** num_vars
            print(f"Dang lay mau {n_samp}^{num_vars} = {total} diem ...")
            q, x_q = compute_q_numerical(G_dynamic, domain, num_vars, n_samples=n_samp)
            print(f"  q ~ {q:.8f}  (tai x ~ {x_q})")

        print()
        if q < 1:
            print(f"  [OK] q = {q:.8f} < 1  =>  G co, phuong phap LAP HOI TU tren D.")
            print(f"       He so sai so hau nghiem: q/(1-q) = {q/(1-q):.6f}")
        else:
            print(f"  [!!] q = {q:.8f} >= 1  =>  Khong dam bao hoi tu tren mien nay.")
            if input("  Tiep tuc lap? (y/n): ").strip().lower() != 'y':
                exit()
            q = None

    # ---- Bước 4: Chọn chế độ lặp ----
    print("\n--- BUOC 4: CHON CHE DO LAP ---")
    print("  1. Lap dung N vong")
    print("  2. Lap den khi ||Dx||inf < eps")
    lua_chon = int(input("Lua chon: "))

    if lua_chon == 1:
        n_vong = int(input("So vong lap N: "))
        nghiem, _ = fixed_point_iteration(
            G_dynamic, x0=x0, mode=1, q=q, num_iters=n_vong)
    elif lua_chon == 2:
        epsilon = float(input("Sai so eps (VD: 0.0001): "))
        max_n   = int(input("So vong toi da (VD: 100): "))
        nghiem, _ = fixed_point_iteration(
            G_dynamic, x0=x0, mode=2, q=q, tol=epsilon, num_iters=max_n)
    else:
        print("Lua chon khong hop le."); exit()

    print("\n========== KET QUA CUOI CUNG ==========")
    for name, val in zip(var_names, nghiem):
        print(f"  {name} ~ {val:.12f}")
