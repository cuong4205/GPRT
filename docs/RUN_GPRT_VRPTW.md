# Chạy và kiểm tra dự án

Các lệnh PowerShell chạy từ thư mục gốc sau khi cài môi trường ở [README](../README.md). Dùng thư mục mới dưới `outputs/` cho mỗi thí nghiệm.

```powershell
$projectPython = '.venv/Scripts/python.exe'
```

## Huấn luyện và test xe tải với drone

Dữ liệu CSV đi kèm repo. Lệnh `inspect` kiểm tra loader và in số instance mỗi split.

```powershell
& $projectPython run_dvrpsim_drone.py inspect --fleet 10 --fold 0
```

Chạy nhanh một seed và một cycle để kiểm tra đường đi từ train qua validation đến test. Preset smoke giảm ngân sách và chỉ cần bao phủ một phần train.

```powershell
& $projectPython run_dvrpsim_drone.py train --fleet 10 --fold 0 --config configs/dvrpsim_drone_smoke.json --output outputs/drone_smoke
& $projectPython run_dvrpsim_drone.py test --fleet 10 --fold 0 --output outputs/drone_smoke
```

Chạy preset chính với GP và GPRT. Ví dụ dùng ba seed cho fold 0, bật tìm thêm vị trí chèn khi cần và sàng lọc luật khởi tạo trên train.

```powershell
$droneRun = @('--fleet', '10', '--fold', '0', '--seeds', '62', '63', '64',
              '--retry-earlier-gaps', '--screen-initial-rules', '--output', 'outputs/drone_fold0')
& $projectPython run_dvrpsim_drone.py train @droneRun
& $projectPython run_dvrpsim_drone.py test @droneRun
& $projectPython run_dvrpsim_drone.py test @droneRun --transfer
```

Dùng cùng fleet, fold, tùy chọn điều phối và sàng lọc khi train và test. `--seeds` và `--methods` trong test chọn các policy đã được huấn luyện trong thư mục đó. Khi đổi fold hoặc protocol, đổi cả thư mục output. Để tiếp tục từ `last.pt` của một GPRT chưa hoàn thành, dùng `train ... --methods gprt --resume`, chỉ định các seed chưa hoàn thành và dùng đúng cấu hình train. [Bài toán, split và tham số điều phối](DVRPSIM_DRONE_VI.md)

## Kết quả và kiểm tra

- `benchmark.json` ghi cấu hình điều phối, danh sách bài toán và nhóm dữ liệu.
- Mỗi cặp phương pháp–seed xuất `policy.json` và `final_heuristic.txt`. GPRT lưu thêm checkpoint và log từng cycle.
- `test_results.json` chứa kết quả 100 khách. `transfer_results.json` chứa kết quả 200 và 400 khách.

Để kiểm tra mô phỏng và cơ chế tiếp tục huấn luyện, chạy `& $projectPython -m pytest -q`.
