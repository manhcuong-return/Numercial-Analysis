import math

def bisection_method():
    print("========= PHƯƠNG PHÁP CHIA ĐÔI =========")
    print("Hướng dẫn: Nhập hàm f(x). Ví dụ: x**3 - x - 1 hoặc log(x) - 1")
    print("-" * 95)
    
    expr_str = input("Nhập hàm f(x) = ").replace('^', '**')

    def f(x):
        allowed_names = {name: getattr(math, name) for name in dir(math) if not name.startswith("__")}
        allowed_names['x'] = x
        try:
            return eval(expr_str, {"__builtins__": {}}, allowed_names)
        except:
            return None

    # --- NHẬP THAM SỐ ---
    try:
        a_0 = float(input("Nhập đầu mút a_0 = "))
        b_0 = float(input("Nhập đầu mút b_0 = "))
        tol = float(input("Nhập sai số cho phép epsilon = "))
    except ValueError:
        print("\n[LỖI] Dữ liệu phải là số thực.")
        return

    a, b = a_0, b_0
    fa = f(a)
    if fa is None or f(b) is None or fa * f(b) >= 0:
        print("\n[LỖI] Khoảng [a, b] không hợp lệ.")
        return

    # --- ĐỊNH DẠNG TIÊU ĐỀ BẢNG ---
    # Thêm cột SS Tương đối (delta)
    header = f"{'k':<4} | {'a_k':<10} | {'b_k':<10} | {'x_{k+1}':<12} | {'f(x_{k+1})':<12} | {'Dấu':<5} | {'SS Tuyệt đối':<13} | {'SS Tương đối':<13}"
    print("-" * len(header))
    print(header)
    print("-" * len(header))

    # --- VÒNG LẶP CHÍNH ---
    k = 0
    while (b - a) / 2.0 > tol:
        x_next = a + (b - a) / 2.0
        f_x_next = f(x_next)
        
        # 1. Sai số tuyệt đối (Delta x_n)
        err_abs = (b - a) / 2.0
        
        # 2. Sai số tương đối (delta x_n)
        # Kiểm tra nếu x_next = 0 để tránh lỗi chia cho 0
        err_rel = err_abs / abs(x_next) if x_next != 0 else float('inf')
        
        sign_str = "(+)" if f_x_next > 0 else "(-)" if f_x_next < 0 else "(0)"
        
        print(f"{k:<4} | {a:<10.7f} | {b:<10.7f} | {x_next:<12.7f} | {f_x_next:<12.7f} | {sign_str:<5} | {err_abs:<13.7f} | {err_rel:<13.7%}")
        
        if f_x_next == 0:
            break
        
        if math.copysign(1, fa) != math.copysign(1, f_x_next):
            b = x_next
        else:
            a = x_next
            fa = f_x_next
        k += 1

    # --- DÒNG KẾT QUẢ CUỐI CÙNG ---
    x_final = a + (b - a) / 2.0
    err_abs_final = (b - a) / 2.0
    err_rel_final = err_abs_final / abs(x_final) if x_final != 0 else float('inf')
    
    print(f"{'KQ':<4} | {a:<10.7f} | {b:<10.7f} | {x_final:<12.7f} | {f(x_final):<12.7f} | {'*':<5} | {err_abs_final:<13.7f} | {err_rel_final:<13.7%}")
    
    print("-" * len(header))
    print(f">> NGHIỆM XẤP XỈ: x ≈ {x_final:.9f}")
    print(f">> SAI SỐ TƯƠNG ĐỐI: {err_rel_final:.7%}")
    print(f">> TỔNG SỐ LẦN CHIA ĐÔI: {k}\n")

if __name__ == '__main__':
    bisection_method()