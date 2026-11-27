# GPRT cho định tuyến xe có cửa sổ thời gian

Dự án nghiên cứu cách tự động tìm **biểu thức heuristic** để ra quyết định định tuyến. Transformer sinh biểu thức theo grammar, Genetic Programming (GP) tiến hóa quần thể, còn REINFORCE và học bắt chước elite cải thiện cách Transformer sinh mẫu. Khi điều phối, bộ dựng tuyến kiểm tra ràng buộc rồi dùng biểu thức đã chọn để xếp hạng các quyết định khả thi.

| Luồng | Huấn luyện | Đánh giá |
|---|---|---|
| **DVRPTW xe tải–drone** | Chấm mỗi biểu thức qua các episode có đơn xuất hiện theo thời gian trong DVRPSim | Phát lại heuristic đã khóa trên nhóm tọa độ giữ riêng và trên bộ 200/400 khách |
| Solomon VRPTW tĩnh | Dựng tuyến tĩnh trên 32 instance Solomon | Chọn bằng 12 instance validation, đánh giá trên 12 instance test |
| Solomon động | Dùng biểu thức đã chọn trên validation tĩnh | Đánh giá zero-shot khi đơn xuất hiện dần và có yêu cầu hủy |

Xe tải–drone là luồng train/test trực tiếp trong môi trường động. Hai luồng Solomon cung cấp phép đối chiếu giữa học trên bài toán tĩnh và áp dụng heuristic đó vào mô phỏng động.

## Bắt đầu

Chạy từ thư mục gốc bằng PowerShell.

```powershell
python -m venv .venv
.venv/Scripts/python.exe -m pip install -r requirements-dev.txt
.venv/Scripts/python.exe run_dvrpsim_drone.py inspect --fleet 10 --fold 0
.venv/Scripts/python.exe -m pytest tests/test_dvrpsim_drone.py -q
```

Dữ liệu CSV xe tải–drone có trong repo. Để chạy Solomon và toàn bộ bộ kiểm thử, đặt 56 tệp `.txt` Solomon 100 khách vào `data/data/Solomon/`. [Solomon 100 khách tại SINTEF](https://www.sintef.no/projectweb/top/vrptw/100-customers/)

## Tài liệu

- [Mô hình GPRT và cấu hình](docs/MODEL.md) giải thích biểu thức, GP, Transformer, reward, loss và cách chọn heuristic.
- [Xe tải–drone động](docs/DVRPSIM_DRONE_VI.md) mô tả dataset, ràng buộc, tích hợp DVRPSim và giao thức train/test.
- [Hướng dẫn chạy](docs/RUN_GPRT_VRPTW.md) gồm lệnh smoke test, huấn luyện động, đánh giá Solomon và vị trí output.

Mô hình dùng chung nằm trong `gprt_vrptw/`. `dvrpsim_drone/` triển khai điều phối xe tải–drone. `vrptw_baselines/` đọc dữ liệu và dựng tuyến Solomon, còn `dvrpsim_dynamic/` tạo kịch bản và điều phối Solomon động. Các preset nằm trong `configs/`, kết quả sinh từ mỗi lần chạy nằm trong `outputs/` và được Git bỏ qua.
