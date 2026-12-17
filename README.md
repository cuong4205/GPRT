# GPRT cho định tuyến xe tải–drone động

Dự án dùng Genetic Programming và Transformer huấn luyện bằng REINFORCE để tìm biểu thức ưu tiên cho
các phương án chèn đơn khả thi. Bộ mô phỏng DVRPSim công bố đơn theo thời gian trong CSV và thực thi
chuyến đã chốt đến khi xe về kho. GP thuần là đối chứng dùng cùng evaluator và ngân sách chấm train.

## Bắt đầu

Chạy từ thư mục gốc bằng PowerShell.

```powershell
python -m venv .venv
.venv/Scripts/python.exe -m pip install -r requirements-dev.txt
.venv/Scripts/python.exe run_dvrpsim_drone.py inspect --fleet 10 --fold 0
.venv/Scripts/python.exe -m pytest -q
```

Bộ CSV xe tải–drone đi kèm repo. Huấn luyện và kiểm thử theo bốn fold ở quy mô 100 khách. Bộ 200 và
400 khách dùng để đánh giá chuyển giao với biểu thức đã chọn trên validation.

Chọn preset theo tên, ví dụ `--config gp_best_pilot`. Các preset thí nghiệm khai báo phần ghi đè
trên cấu hình cơ sở. [Danh mục preset](configs/drone_experiments.json)

## Tài liệu

- [Huấn luyện, kiểm thử và tiếp tục từ checkpoint](docs/RUN_GPRT_VRPTW.md)
- [Dữ liệu, mô phỏng và điều phối xe tải–drone](docs/DVRPSIM_DRONE_VI.md)
- [GP, Transformer và cấu hình huấn luyện](docs/MODEL.md)

Mã huấn luyện nằm trong `gprt_vrptw/`, mô phỏng nằm trong `dvrpsim_drone/` và CLI là
`run_dvrpsim_drone.py`. Các script đối chứng RL nằm trong `scripts/` và dùng chung đặc tả
benchmark với CLI. Kết quả chạy cục bộ nằm trong `outputs/`.
