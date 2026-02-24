import time
from src.solver import LyapunovSolver
from utils.yolo_profile import load_profile


print("Building YOLO11n profile...")
flops, sizes = load_profile()
print("Profile ready.\n")


def measure(scale_factor):

    # scale_factor dùng giống cách SI thay đổi kích thước bài toán
    f_local = 5e9 * scale_factor
    f_edge = 50e9 * scale_factor
    bandwidth = 10.0

    solver = LyapunovSolver(
        flops,
        sizes,
        f_local,
        f_edge,
        bandwidth
    )

    return solver.solve()


# warm-up
for _ in range(3):
    measure(1)

for num in [1,2,4,6,8,10,12,14,16,18]:

    runs = 10
    times = []

    for _ in range(runs):
        start = time.perf_counter_ns()
        measure(num)
        end = time.perf_counter_ns()
        times.append(end - start)

    print(f"{num} : {sum(times)/len(times)}")