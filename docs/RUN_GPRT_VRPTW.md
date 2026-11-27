# Chạy và kiểm tra dự án

Các lệnh PowerShell chạy từ thư mục gốc sau khi cài môi trường ở [README](../README.md). Dùng thư mục mới dưới `outputs/` cho mỗi thí nghiệm. Có thể cài thêm `requirements-fast.txt` để dùng backend Numba cho Solomon.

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

Chạy preset chính với GP và GPRT. Ví dụ dùng năm seed, bật tìm thêm vị trí chèn khi cần và sàng lọc luật khởi tạo trên train.

```powershell
$droneRun = @('--fleet', '10', '--fold', '0', '--seeds', '42', '43', '44', '45', '46',
              '--retry-earlier-gaps', '--screen-initial-rules', '--output', 'outputs/drone_fold0')
& $projectPython run_dvrpsim_drone.py train @droneRun
& $projectPython run_dvrpsim_drone.py test @droneRun
& $projectPython run_dvrpsim_drone.py test @droneRun --transfer
```

Dùng cùng fleet, fold, tùy chọn điều phối và sàng lọc khi train và test. `--seeds` và `--methods` trong test chọn các policy đã được huấn luyện trong thư mục đó. Khi đổi fold hoặc protocol, đổi cả thư mục output. Để tiếp tục từ `last.pt` của một GPRT chưa hoàn thành, dùng `train ... --methods gprt --resume`, chỉ định các seed chưa hoàn thành và dùng đúng cấu hình train. [Bài toán, split và tham số điều phối](DVRPSIM_DRONE_VI.md)

## Chạy Solomon

Lấy ZIP trong mục **Instance definitions (text)** và đặt đủ 56 tệp văn bản 100 khách dưới `data/data/Solomon/`. Chạy từ bản sao mới cần đặt dữ liệu trước khi chạy Solomon, kể cả dry-run. Dùng tên tệp chữ thường như `c101.txt` để bộ kiểm thử tìm đúng trên hệ thống phân biệt hoa thường. Runner tìm tệp `.txt` theo thư mục con, vì vậy thư mục dữ liệu chỉ nên chứa instance. [Tải Solomon 100 khách từ SINTEF](https://www.sintef.no/projectweb/top/vrptw/100-customers/)

### Pipeline tĩnh và động

```powershell
& $projectPython run_end_to_end.py --dry-run
& $projectPython run_end_to_end.py --output-dir outputs/solomon_full
```

Dry-run kiểm tra đủ dữ liệu và in kế hoạch. Pipeline chính dùng 32 cycle, năm seed cho mỗi phương pháp, rồi lần lượt train trên Solomon tĩnh → khóa biểu thức theo validation tĩnh → kiểm tra trên validation động → test tĩnh → test trong simulator → tạo báo cáo. Kết quả validation động là cổng kiểm tra tính đúng của mô phỏng. Việc chọn heuristic xảy ra trước bước này. `--resume` dùng lại thư mục output với cùng tham số, mã nguồn, dữ liệu và môi trường. Các stage đã hoàn thành được kiểm tra hash, còn stage dang dở chạy lại từ đầu. Truyền `--data-dir` nếu dùng vị trí Solomon khác. [Pipeline](../run_end_to_end.py)

### Chạy từng phần

```powershell
& $projectPython run_gprt_experiment.py --config configs/gprt_main.json --methods gp gprt
& $projectPython validate_gprt_results.py --results-dir outputs/gprt_vrptw/main
& $projectPython run_dvrpsim_dynamic.py --phase smoke
& $projectPython run_dvrpsim_dynamic.py --phase all
& $projectPython validate_dvrpsim_results.py --results-dir outputs/dvrpsim_dynamic/final
```

Lệnh đầu huấn luyện GP và GPRT vào cùng gốc policy của cấu hình động mặc định. Có thể chạy một phương pháp bằng preset GP hoặc GPRT. `gprt_solomon_additive.json` cấu hình đối chiếu GP và GPRT dùng luật khởi tạo và sinh theo `additive_feature`. Với một hoặc hai seed để sàng lọc Solomon, dùng `--screening-run --skip-test`. `--route-backend auto` dùng Numba khi có, còn `python` và `numba` chọn backend rõ ràng. [Các preset](../configs/) · [Cấu hình mô hình](MODEL.md#cấu-hình-từng-thành-phần)

Các phase của runner động là `smoke`, `pilot` (tập con validation), `final` (test) và `all` (pilot rồi final). Dùng `--phase smoke --scenario-file` để replay một kịch bản đã lưu. Nếu dữ liệu hoặc file policy nằm ngoài vị trí mặc định, chỉnh `solomon_root`, `split_manifest` và `policy_root` trong bản sao config. `--policy-root` ghi đè gốc policy chung. `policy_roots` trong JSON có thể khai báo gốc riêng cho từng phương pháp. `training_seeds` chọn policy đã học, còn `pilot_scenario_seeds` và `test_scenario_seeds` tạo lịch xuất hiện/hủy. [Cấu hình Solomon động](../configs/dvrpsim_dynamic.json)

## Output và kiểm tra

| Luồng | Tệp chính |
|---|---|
| Train động | `benchmark.json` nhận diện dữ liệu và điều phối. Mỗi cặp phương pháp–seed có `policy.json` và `final_heuristic.txt`. GPRT có checkpoint và số liệu huấn luyện |
| Test động | `test_results.json` cho nhóm tọa độ giữ riêng, `transfer_results.json` cho 200/400 khách |
| Train/test Solomon tĩnh | `results.json`, `split_manifest.json`, bảng CSV và heuristic theo phương pháp–seed |
| Replay Solomon động | Manifest, kịch bản, sự kiện, kết quả episode và báo cáo audit theo phase |
| Pipeline Solomon | `pipeline_manifest.json`, `pipeline_summary.json` và `end_to_end_report.md` |

Khi báo cáo, giữ tham số, seed và split cố định trong một phép so sánh. Đọc tỷ lệ phục vụ cùng quãng đường và tách chi phí học offline khỏi độ trễ điều phối. `outputs/` được tạo khi chạy và được Git bỏ qua.

Khi có Solomon, chạy toàn bộ suite để kiểm tra grammar, huấn luyện, hai simulator, audit và pipeline.

```powershell
& $projectPython -m pytest tests -q
```
