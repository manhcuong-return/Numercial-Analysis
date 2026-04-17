import sympy as sp

def tim_M_m_newton(f, df, x, a, b, num_points=1000):
    """
    Hàm quét trên khoảng [a, b] để tìm M (của f'') và m (của f')
    """
    d2f = sp.diff(df, x)
    
    df_num = sp.lambdify(x, df, 'math')
    d2f_num = sp.lambdify(x, d2f, 'math')
    
    start = min(a, b)
    end = max(a, b)
    step = (end - start) / num_points
    
    df_vals = []
    d2f_vals = []
    
    for i in range(num_points + 1):
        x_val = start + i * step
        df_vals.append(abs(df_num(x_val)))
        d2f_vals.append(abs(d2f_num(x_val)))
        
    M = max(d2f_vals) # M = max |f''(x)|
    m = min(df_vals)  # m = min |f'(x)|
    
    return M, m, d2f

def newton_raphson_so_vong(func_str, a, b, max_iter):
    x = sp.Symbol('x')
    
    try:
        f = sp.sympify(func_str)
        df = sp.diff(f, x)
    except sp.SympifyError:
        print("Lỗi: Hàm số nhập vào không hợp lệ.")
        return None

    # Tìm M, m và lấy biểu thức đạo hàm bậc 2
    M, m, d2f = tim_M_m_newton(f, df, x, a, b)
    
    if m == 0:
        print("Lỗi: m = 0 (tức là đạo hàm bậc 1 có nghiệm trong khoảng [a, b]). Không thể chia cho m.")
        return None

    f_num = sp.lambdify(x, f, 'math')
    df_num = sp.lambdify(x, df, 'math')
    d2f_num = sp.lambdify(x, d2f, 'math')

    # ==========================================
    # TỰ ĐỘNG CHỌN x0 DỰA TRÊN ĐIỀU KIỆN FOURIER
    # ==========================================
    fa = f_num(a)
    d2fa = d2f_num(a)
    fb = f_num(b)
    d2fb = d2f_num(b)

    if fa * d2fa > 0:
        x0 = a
        ly_do = f"f({a}) * f''({a}) > 0"
    elif fb * d2fb > 0:
        x0 = b
        ly_do = f"f({b}) * f''({b}) > 0"
    else:
        x0 = a
        ly_do = f"Không mút nào thỏa mãn Fourier, mặc định chọn a = {a}"

    xn = x0
    x_prev = None  
    
    print("\n" + "="*130)
    print(" PHƯƠNG PHÁP TIẾP TUYẾN (DỪNG THEO SỐ VÒNG LẶP)")
    print(f" Hàm số f(x)        = {f}")
    print(f" Đạo hàm f'(x)      = {df}")
    print(f" Đạo hàm f''(x)     = {d2f}")
    print(f" Điểm bắt đầu x0    = {x0} (Tự động chọn vì {ly_do})")
    print(f" Trên khoảng [{a}, {b}]: M = {M:.6f}, m = {m:.6f}")
    print("="*130)
    
    # In tiêu đề bảng (thêm cột f(x_n)/x_n)
    print(f"| {'Lần lặp':<8} | {'x_n':<16} | {'f(x_n)':<16} | {'df(x_n)':<16} | {'f(x_n)/x_n':<16} | {'|x_n - x_n-1|':<16} | {'Sai số Δn':<18} |")
    print("-" * 130)
    
    for i in range(max_iter + 1): 
        try:
            fxn = f_num(xn)
            dfxn = df_num(xn)
        except Exception as e:
            print(f"Lỗi tính toán: {e}")
            return None

        # Tính tỷ số f(x_n) / x_n
        if xn != 0:
            fxn_chia_xn_str = f"{(fxn / xn):<16.20f}"
        else:
            fxn_chia_xn_str = "Lỗi chia 0      "

        if x_prev is not None:
            # Tính khoảng cách Epsilon
            kc_epsilon = abs(xn - x_prev)
            
            # Tính sai số Δn theo công thức: (M / 2m) * |x_n - x_{n-1}|^2
            delta_n = (M / (2 * m)) * (kc_epsilon**2)
            
            kc_str = f"{kc_epsilon:.9f}"
            sai_so_str = f"{delta_n:.9e}"
        else:
            kc_str = "---"
            sai_so_str = "---"

        # In dữ liệu với cột f(x_n)/x_n
        print(f"| {i:<8} | {xn:<16.20f} | {fxn:<16.20f} | {dfxn:<16.20f} | {fxn_chia_xn_str:<16} | {kc_str:<16} | {sai_so_str:<18} |")

        if dfxn == 0:
            print("Lỗi: Đạo hàm bằng 0, không thể tiếp tục.")
            return None
            
        x_prev = xn
        xn = xn - fxn / dfxn

    print("-" * 130)
    print(f"-> Đã hoàn thành {max_iter} lần lặp (tính đến x_{max_iter}).")
    return x_prev

if __name__ == "__main__":
    ham_so = input("Nhập hàm số f(x) = ")
    try:
        a = float(input("Nhập đầu mút a của khoảng phân ly: "))
        b = float(input("Nhập đầu mút b của khoảng phân ly: "))
        so_vong_lap = int(input("Nhập số vòng lặp (VD: 3, 5): "))
    except ValueError:
        print("Lỗi: Vui lòng nhập số hợp lệ.")
        exit()

    nghiem = newton_raphson_so_vong(ham_so, a, b, max_iter=so_vong_lap)

    if nghiem is not None:
        print(f"\n=> KẾT LUẬN: Sau {so_vong_lap} lần lặp, nghiệm x ≈ {nghiem:.8f}")