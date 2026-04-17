import numpy as np

def numerical_jacobian(F, x, h=1e-5):
    """
    Tính ma trận Jacobian tại một điểm x. 
    Trong Newton cải tiến, ma trận này chỉ được tính 1 lần duy nhất tại X0.
    """
    n = len(x)
    J = np.zeros((n, n))
    f_x = F(x)
    
    for j in range(n):
        x_step = np.copy(x)
        x_step[j] += h
        f_x_step = F(x_step)
        J[:, j] = (f_x_step - f_x) / h
        
    return J

def modified_newton_raphson_system(F, x0, mode, tol=1e-6, num_iters=10):
    x = np.array(x0, dtype=float)
    
    print(f"\n{'Vòng lặp':<10} | {'Giá trị X (Newton Cải Tiến)'}")
    print("-" * 65)
    print(f"{0:<10} | {x}")

    # --- LOGIC NEWTON CẢI TIẾN ---
    # 1. Tính Jacobian DUY NHẤT một lần tại X0 ban đầu
    try:
        J_fixed = numerical_jacobian(F, x)
        if np.abs(np.linalg.det(J_fixed)) < 1e-15:
            print("-" * 65)
            print("[!] Cảnh báo: Ma trận Jacobian tại X0 gần suy biến.")
    except Exception as e:
        print(f"[!] Lỗi khi tính Jacobian: {e}")
        return x, 0

    for k in range(1, num_iters + 1):
        # 2. Tính giá trị hàm F tại điểm x hiện tại
        f_current = F(x)
        
        try:
            # 3. Giải hệ phương trình tuyến tính dùng J_fixed không đổi
            delta_x = np.linalg.solve(J_fixed, -f_current)
        except np.linalg.LinAlgError:
            print("-" * 65)
            print("[!] Lỗi: Ma trận Jacobian không thể giải được hệ phương trình.")
            return x, k

        # Cập nhật nghiệm mới
        x_new = x + delta_x
        print(f"{k:<10} | {x_new}")

        # Kiểm tra điều kiện dừng nếu chọn chế độ 2
        if mode == 2:
            sai_so = np.linalg.norm(delta_x, np.inf)
            if sai_so < tol:
                print("-" * 65)
                print(f"[*] Hội tụ Newton Cải Tiến thành công sau {k} vòng lặp.")
                return x_new, k

        x = x_new

    print("-" * 65)
    if mode == 1:
        print(f"[*] Đã hoàn thành {num_iters} vòng lặp.")
    return x, num_iters

# ==========================================
# CHƯƠNG TRÌNH CHÍNH
# ==========================================
if __name__ == "__main__":
    np.set_printoptions(precision=12, floatmode='fixed')
    print("--- NEWTON CẢI TIẾN: GIẢI HỆ PHƯƠNG TRÌNH PHI TUYẾN ---")
    
    try:
        # Bước 1: Khai báo hệ phương trình
        num_vars = int(input("Nhập số lượng ẩn: "))
        var_names = input("Nhập tên các ẩn (cách nhau bằng dấu cách, VD: x1 x2 x3): ").split()
        
        if len(var_names) != num_vars:
            raise ValueError("Số lượng tên ẩn không khớp với số lượng ẩn đã nhập.")
            
        print("\nNhập các hàm F(X) = 0:")
        expressions = [input(f"F{i+1} = ") for i in range(num_vars)]
            
        # Thư viện toán học cho hàm eval
        math_env = {
            "sin": np.sin, "cos": np.cos, "tan": np.tan, "exp": np.exp,
            "log": np.log, "log10": np.log10, "sqrt": np.sqrt, "pi": np.pi, "e": np.e
        }
        
        # Hàm tính giá trị F động (Đã sửa lỗi thụt lề)
        def F_dynamic(vars_values):
            local_env = {name: val for name, val in zip(var_names, vars_values)}
            # Kết hợp math_env và giá trị biến hiện tại
            return np.array([eval(expr, math_env, local_env) for expr in expressions], dtype=float)

        # Bước 2: Nhập giá trị khởi tạo
        x_ban_dau = [float(input(f"Nhập X0 cho {var}: ")) for var in var_names]

        # Bước 3: Cấu hình vòng lặp
        print("\n--- CHẾ ĐỘ CHẠY ---")
        print("1. Lặp theo số vòng cố định (Ví dụ tính X3, X5)")
        print("2. Lặp theo sai số epsilon")
        lua_chon = int(input("Lựa chọn (1 hoặc 2): "))
        
        if lua_chon == 1:
            n_vong = int(input("Nhập số vòng lặp (Ví dụ: 5): "))
            nghiem, _ = modified_newton_raphson_system(F_dynamic, x_ban_dau, mode=1, num_iters=n_vong)
        else:
            eps = float(input("Nhập sai số epsilon: "))
            nghiem, _ = modified_newton_raphson_system(F_dynamic, x_ban_dau, mode=2, tol=eps, num_iters=100)
            
        # Bước 4: Xuất kết quả
        print("\nKẾT QUẢ CUỐI CÙNG:")
        for name, val in zip(var_names, nghiem):
            print(f"{name} ≈ {val:.12f}")
            
    except Exception as e:
        print(f"\nĐã xảy ra lỗi trong quá trình thực hiện: {e}")