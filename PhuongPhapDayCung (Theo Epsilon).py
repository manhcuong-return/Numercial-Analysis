import sympy as sp

# ==========================================
# HÀM PHỤ TRỢ: TÌM M VÀ m
# ==========================================
def tim_M_m(func_str, a, b, num_points=1000):
    x = sp.Symbol('x')
    f = sp.sympify(func_str)
    df = sp.diff(f, x)
    df_num = sp.lambdify(x, df, 'math')
    
    start, end = min(a, b), max(a, b)
    step = (end - start) / num_points
    df_vals = [abs(df_num(start + i * step)) for i in range(num_points + 1)]
        
    return max(df_vals), min(df_vals)

# ==========================================
# PHƯƠNG PHÁP DÂY CUNG VỚI ĐIỀU KIỆN DỪNG Δn
# ==========================================
def day_cung_dieu_kien_sai_so(func_str, a, b, tol, max_iter=100):
    x = sp.Symbol('x')
    
    try:
        f = sp.sympify(func_str)
    except sp.SympifyError:
        print("Lỗi: Hàm số nhập vào không hợp lệ.")
        return None

    f_num = sp.lambdify(x, f, 'math')

    # BƯỚC QUAN TRỌNG: Tìm M, m trước khi chạy vòng lặp
    M, m = tim_M_m(func_str, a, b)
    
    if m == 0:
        print("Lỗi: Giá trị m = 0, mẫu số không hợp lệ. Không thể đánh giá sai số.")
        return None
        
    he_so_sai_so = (M - m) / m

    print("\n" + "="*105)
    print(" PHƯƠNG PHÁP DÂY CUNG (DỪNG THEO CÔNG THỨC SAI SỐ CHUẨN)")
    print(f" Hàm số f(x) = {f}")
    print(f" Điểm chạy a = {a}, Cố định b = {b}")
    print(f" [Tìm trước] M = {M:.6f}, m = {m:.6f}  =>  Hệ số (M-m)/m = {he_so_sai_so:.6f}")
    print("="*105)
    
    # In tiêu đề bảng (thêm cột khoảng cách Epsilon và Sai số Δn)
    print(f"| {'Lần lặp':<8} | {'x_n':<16} | {'f(x_n)':<16} | {'|x_n - x_n-1|':<16} | {'Sai số Δn':<18} |")
    print("-" * 105)

    xn = a
    try:
        fxn = f_num(xn)
        fb = f_num(b)
    except Exception as e:
        print(f"Lỗi tính toán tại các giá trị ban đầu: {e}")
        return None

    # In Lần lặp 0
    print(f"| {0:<8} | {xn:<16.9f} | {fxn:<16.9f} | {'---':<16} | {'---':<18} |")

    # Vòng lặp
    for i in range(1, max_iter + 1):
        if abs(fxn - fb) == 0:
            print(f"Lỗi: f(x_n) = f(b) = {fb}, mẫu số bằng 0.")
            return None
            
        # Áp dụng công thức
        x_next = xn - fxn * (xn - b) / (fxn - fb)
        fx_next = f_num(x_next)

        # Tính khoảng cách Epsilon
        kc_epsilon = abs(x_next - xn)
        
        # TÍNH SAI SỐ Δn THEO CÔNG THỨC TRONG ẢNH
        delta_n = he_so_sai_so * kc_epsilon
        
        # In kết quả (hiển thị Δn dưới dạng khoa học e-0x cho gọn)
        print(f"| {i:<8} | {x_next:<16.9f} | {fx_next:<16.9f} | {kc_epsilon:<16.9f} | {delta_n:<18.9e} |")

        # Điều kiện dừng
        if delta_n <= tol:
            print("-" * 105)
            print(f"-> Đạt điều kiện dừng sau {i} lần lặp (Δn = {delta_n:.3e} <= {tol}).")
            return x_next

        # Cập nhật điểm chạy
        xn = x_next
        fxn = fx_next

    print("-" * 105)
    print(f"-> Vượt quá số lần lặp tối đa ({max_iter} lần).")
    return xn

if __name__ == "__main__":
    ham_so = input("Nhập hàm số f(x) = ")
    try:
        a = float(input("Nhập đầu mút a (điểm di chuyển): "))
        b = float(input("Nhập đầu mút b (điểm cố định): "))
        sai_so_nhap = float(input("Nhập sai số yêu cầu Δn (VD: 1e-4 hoặc 0.0001): "))
    except ValueError:
        print("Lỗi: Vui lòng nhập số hợp lệ.")
        exit()

    nghiem = day_cung_dieu_kien_sai_so(ham_so, a, b, tol=sai_so_nhap)

    if nghiem is not None:
        print(f"\n=> KẾT LUẬN: Nghiệm gần đúng x ≈ {nghiem:.8f}")
