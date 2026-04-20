# ============================================================
#  Phương pháp Gauss – Jordan  –  Giải hệ AX = B
#  
#
#  PHIÊN BẢN SỬA LỖI THỨ TỰ THUẬT TOÁN:
#   Bản cũ: khử trước → chuẩn hoá sau (SAI thứ tự)
#   Bản này: swap → chuẩn hoá → khử (ĐÚNG chuẩn)
#
#  Thứ tự 3 bước chuẩn cho MỖI cột pivot pc:
#   [1] Partial pivoting: tìm hàng pr = argmax|A[i,pc]|  (i ≥ pivot_row)
#   [2] Row swap: đưa hàng pr lên đúng vị trí pivot_row
#   [3] Normalize: AB[pivot_row,:] /= AB[pivot_row, pc]  → pivot = 1
#   [4] Eliminate: khử tất cả hàng khác (cả trên lẫn dưới)
#
#  Các tính năng giữ nguyên từ bản cũ:
#   - sympy.Rational: tính toán chính xác, không sai số float
#   - Cảnh báo condition number nếu A gần suy biến
#   - Hiển thị phân số đẹp (1/3, 7/12, ...)
#   - Phát hiện vô nghiệm / vô số nghiệm, in nghiệm dạng công thức
# ============================================================

from sympy import Matrix, Rational, zeros, eye
from sympy import nsimplify
import numpy as np
import os


# ──────────────────────────────────────────────────────────────
# CHUYỂN ĐỔI — float → Rational chính xác
# ──────────────────────────────────────────────────────────────

def _to_rational(M):
    """
    Chuyển mọi phần tử sang sympy.Rational.
    nsimplify tự nhận dạng: 0.5 → 1/2, 0.333... → 1/3, v.v.
    """
    return Matrix(M).applyfunc(lambda x: nsimplify(x, rational=True))


# ──────────────────────────────────────────────────────────────
# TIỆN ÍCH IN
# ──────────────────────────────────────────────────────────────

def _fmt_cell(x, use_frac=True):
    """In phân số hoặc số thập phân tuỳ cài đặt."""
    if x == 0:
        return " 0"
    if use_frac:
        s = str(x)
        return ("+" if x > 0 else "") + s
    else:
        v = float(x)
        return f"{v:+.6f}"


def print_matrix(mat, colA=None, title="", use_frac=True):
    """In ma trận [A|B] có đường phân cách và tiêu đề."""
    rows, cols = mat.shape
    cells = [[_fmt_cell(mat[r, c], use_frac) for c in range(cols)]
             for r in range(rows)]
    widths = [max(len(cells[r][c]) for r in range(rows)) for c in range(cols)]
    if title:
        print(f"\n┌─── {title}")
    for r in range(rows):
        line = "  │ "
        for c in range(cols):
            if colA is not None and c == colA:
                line += "  │  "
            line += cells[r][c].rjust(widths[c]) + "  "
        print(line + "│")
    print()


# ──────────────────────────────────────────────────────────────
# CẢNH BÁO CONDITION NUMBER
# ──────────────────────────────────────────────────────────────

def _warn_condition(A):
    """Tính và cảnh báo nếu condition number quá lớn."""
    try:
        Af = np.array(A.tolist(), dtype=float)
        if Af.shape[0] == Af.shape[1]:
            cond = np.linalg.cond(Af)
            if cond > 1e10:
                print(f"  ⚠  CẢNH BÁO: condition number = {cond:.2e}")
                print(f"     Ma trận gần suy biến — nghiệm float sẽ kém chính xác.")
                print(f"     Code này dùng Rational nên vẫn chính xác.\n")
    except Exception:
        pass


# ──────────────────────────────────────────────────────────────
# TIỆN ÍCH: chỉ số pivot đầu tiên của mỗi hàng
# ──────────────────────────────────────────────────────────────

def _leading_indices(AB, colA):
    """
    Trả về list: với mỗi hàng, chỉ số cột khác 0 đầu tiên
    trong phần A (cột 0..colA-1).
    Nếu hàng toàn 0 trong A → trả về chỉ số cột đầu tiên ≠ 0 trong B,
    nếu hàng toàn 0 cả [A|B] → trả về AB.shape[1].
    """
    rowAB, colAB = AB.shape
    indices = []
    for r in range(rowAB):
        found = False
        for c in range(colAB):
            if AB[r, c] != 0:
                indices.append(c)
                found = True
                break
        if not found:
            indices.append(colAB)
    return indices


# ──────────────────────────────────────────────────────────────
# HÀM CỐT LÕI: GAUSS–JORDAN ĐÚNG THỨ TỰ
# ──────────────────────────────────────────────────────────────

def gauss_jordan(A, B, verbose=True, use_frac=True):
    """
    Khử Gauss–Jordan trên [A|B] với số hữu tỉ chính xác.

    Thứ tự chuẩn cho từng cột pivot pc (trái → phải):
      1. Partial pivoting: tìm hàng pr = argmax |AB[i, pc]|  (i >= pivot_row)
      2. Row swap: AB.row_swap(pr, pivot_row) nếu pr != pivot_row
      3. NORMALIZE ngay: AB[pivot_row,:] /= AB[pivot_row, pc]  → pivot = 1
      4. Eliminate: khử tất cả hàng i != pivot_row

    Trả về: (AB đã rút gọn, colused, rowused)
    """
    A_rat = _to_rational(A)
    B_rat = _to_rational(B)
    rowA, colA = A_rat.shape

    _warn_condition(A_rat)

    AB = A_rat.row_join(B_rat)

    if verbose:
        print_matrix(AB, colA=colA,
                     title="Ma trận mở rộng [A|B] ban đầu", use_frac=use_frac)

    colused  = []   # các cột pivot đã dùng (theo thứ tự xử lý)
    rowused  = []   # hàng tương ứng (sau swap)
    pivot_row = 0   # hàng sẽ chứa pivot tiếp theo
    step = 0

    for pc in range(colA):                          # duyệt từng cột, trái → phải
        if pivot_row >= rowA:
            break

        # ── BƯỚC 1: Partial pivoting ──────────────────────────
        # Tìm hàng có |AB[i, pc]| lớn nhất trong các hàng từ pivot_row trở xuống
        best_row = pivot_row
        best_val = abs(AB[pivot_row, pc])
        for i in range(pivot_row + 1, rowA):
            if abs(AB[i, pc]) > best_val:
                best_val = abs(AB[i, pc])
                best_row = i

        if AB[best_row, pc] == 0:
            continue                                # cột tự do — bỏ qua

        # ── BƯỚC 2: Row swap ──────────────────────────────────
        if best_row != pivot_row:
            AB.row_swap(best_row, pivot_row)
            if verbose:
                step += 1
                print_matrix(
                    AB, colA=colA,
                    title=f"Bước {step}: hoán vị hàng {best_row+1} ↔ hàng {pivot_row+1}",
                    use_frac=use_frac
                )

        pr = pivot_row                              # hàng pivot chính thức

        # ── BƯỚC 3: NORMALIZE ─────────────────────────────────
        # Chia hàng pivot cho chính pivot → pivot = 1 NGAY
        pivot_val = AB[pr, pc]
        AB[pr, :] = AB[pr, :] / pivot_val

        # ── BƯỚC 4: Eliminate ─────────────────────────────────
        # Dùng hàng đã chuẩn hoá (pivot = 1) để triệt tiêu tất cả hàng còn lại
        for i in range(rowA):
            if i == pr:
                continue
            if AB[i, pc] == 0:
                continue
            AB[i, :] = AB[i, :] - AB[i, pc] * AB[pr, :]

        if verbose:
            step += 1
            print_matrix(
                AB, colA=colA,
                title=(f"Bước {step}: pivot ({pr+1},{pc+1}) = {pivot_val}"
                       f"  →  chuẩn hoá + khử cột {pc+1}"),
                use_frac=use_frac
            )

        colused.append(pc)
        rowused.append(pr)
        pivot_row += 1                              # tiến hàng pivot

    if verbose:
        print_matrix(AB, colA=colA,
                     title="✓ Dạng bậc thang rút gọn (RREF) hoàn chỉnh",
                     use_frac=use_frac)

    return AB, colused, rowused


# ──────────────────────────────────────────────────────────────
# GIẢI VÀ HIỂN THỊ NGHIỆM
# ──────────────────────────────────────────────────────────────

def gauss_jordan_solve(A, B, verbose=True, use_frac=True):
    """
    Giải AX = B bằng Gauss–Jordan chính xác.
    In kết quả dạng công thức (nghiệm duy nhất / vô số / vô nghiệm).
    """
    A_rat = _to_rational(A)
    B_rat = _to_rational(B)
    colA = A_rat.shape[1]
    colB = B_rat.shape[1]

    AB, colused, rowused = gauss_jordan(A_rat, B_rat,
                                        verbose=verbose, use_frac=use_frac)

    # ── Kiểm tra vô nghiệm ────────────────────────────────────
    # Nếu có hàng dạng [0 0 ... 0 | b] với b ≠ 0 → vô nghiệm
    for idx in _leading_indices(AB, colA):
        if colA <= idx < AB.shape[1]:
            print("═" * 52)
            print("  ✗  HỆ VÔ NGHIỆM  (rank A < rank [A|B])")
            print("═" * 52)
            return

    # ── Biến tự do ────────────────────────────────────────────
    miss        = sorted(set(range(colA)) - set(colused))   # cột không có pivot
    k           = len(miss)
    free_labels = [f"X{i+1}" for i in miss]
    params      = [f"t{j+1}" if k > 1 else "t" for j in range(k)]
    pc_to_pr    = dict(zip(colused, rowused))

    print("═" * 52)
    if k == 0:
        print("  ✓  NGHIỆM DUY NHẤT")
    else:
        print(f"  ✓  VÔ SỐ NGHIỆM  –  biến tự do: {free_labels}")
    print("═" * 52)

    for col in range(colB):
        if colB > 1:
            print(f"\n  [ Vế phải B cột {col+1} ]")

        for var in range(colA):
            if var in miss:
                p = params[miss.index(var)]
                print(f"    X{var+1:<2d} = {p}  (biến tự do, ∀{p}∈ℝ)")
            else:
                pr  = pc_to_pr[var]
                val = AB[pr, colA + col]         # hằng số (Rational)

                if use_frac:
                    terms = ("+" if val >= 0 else "") + str(val)
                else:
                    terms = f"{float(val):+.8f}"

                for j, fi in enumerate(miss):
                    c = -AB[pr, fi]              # hệ số trước biến tự do
                    if c != 0:
                        if use_frac:
                            sign = "+" if c > 0 else "-"
                            terms += f"  {sign}  {abs(c)}·{params[j]}"
                        else:
                            sign = "+" if float(c) >= 0 else "-"
                            terms += f"  {sign}  {abs(float(c)):.6f}·{params[j]}"

                print(f"    X{var+1:<2d} = {terms}")
    print()


# ══════════════════════════════════════════════════════════════
#  CHẠY
# ══════════════════════════════════════════════════════════════
if __name__ == "__main__":
    A_file = r"D:\2025.2\Giải tích số\FaMI304x-Numerical-Analysis-main\FaMI304x-Numerical-Analysis-main\Week4-Linear-System\Part1_ExactSolution\pp2_GaussJordan\gj1.txt"
    B_file = r"D:\2025.2\Giải tích số\FaMI304x-Numerical-Analysis-main\FaMI304x-Numerical-Analysis-main\Week4-Linear-System\Part1_ExactSolution\pp2_GaussJordan\gj2.txt"

    if not (os.path.exists(A_file) and os.path.exists(B_file)):
        print(f"[LỖI] Không tìm thấy '{A_file}' hoặc '{B_file}'.")
    else:
        A_np = np.loadtxt(A_file)
        B_np = np.loadtxt(B_file)
        A = Matrix(A_np.tolist())
        B = Matrix(B_np.tolist())

        print("\n" + "═" * 52)
        print("  PHƯƠNG PHÁP GAUSS–JORDAN  –  Giải AX = B")
        print("═" * 52)
        print_matrix(_to_rational(A),
                     title=f"Ma trận A  ({A.shape[0]}×{A.shape[1]})")
        print_matrix(_to_rational(B),
                     title=f"Ma trận B  ({B.shape[0]}×{B.shape[1]})")

        # use_frac=True  → hiển thị phân số (1/3, 7/12, ...)
        # use_frac=False → hiển thị số thập phân
        gauss_jordan_solve(A, B, verbose=True, use_frac=True)
