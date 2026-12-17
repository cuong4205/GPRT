# Chạy và kiểm tra dự án

Các lệnh PowerShell chạy từ thư mục gốc sau khi cài môi trường ở [README](../README.md). Dùng thư mục mới dưới `outputs/` cho mỗi thí nghiệm.

```powershell
$projectPython = '.venv/Scripts/python.exe'
```

## Huấn luyện và test xe tải với drone

`--config` nhận tên preset như `additive`, `smoke`, `parent_pilot` hoặc đường dẫn tới JSON cấu hình riêng. Các preset thí nghiệm chỉ khai báo phần ghi đè lên preset gốc. [Danh mục preset](../configs/drone_experiments.json)

Dữ liệu CSV đi kèm repo. Lệnh `inspect` kiểm tra loader và in số instance mỗi split.

```powershell
& $projectPython run_dvrpsim_drone.py inspect --fleet 10 --fold 0
```

Chạy nhanh một seed và một cycle để kiểm tra đường đi từ train qua validation đến test. Preset smoke giảm ngân sách và chỉ cần bao phủ một phần train.

```powershell
& $projectPython run_dvrpsim_drone.py train --fleet 10 --fold 0 --config smoke --output outputs/drone_smoke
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

Để thử mở rộng tập ứng viên chèn tuyến, thêm `--insertion-gaps 8` vào `$droneRun` và chọn thư mục output riêng trước khi chạy train và test.

Để khảo sát số lượt tinh chỉnh chuyến trên cấu hình 5 vị trí chèn, thêm `--insertion-gaps 5` vào `$droneRun` trước khi train. Sau khi train, dùng ba lệnh dưới đây để tạo các tệp validation riêng. Dùng cùng cờ về số lượt tinh chỉnh ở `test` và `test --transfer` sau khi khóa lựa chọn.

```powershell
& $projectPython run_dvrpsim_drone.py validation @droneRun
& $projectPython run_dvrpsim_drone.py validation @droneRun --trip-refinement-passes 1
& $projectPython run_dvrpsim_drone.py validation @droneRun --trip-refinement-passes 2
```

## Thử nghiệm sửa cây GP

[Kết quả thử nghiệm trên 4 fold và 3 seed](THU_NGHIEM_SUA_CAY_GP.md)

Lệnh dưới đây chạy một fold với preset thử nghiệm rút gọn, 12 cây và 10 chu kỳ. Dùng cùng điều kiện điều phối với các đối chứng 5 vị trí chèn. Trong preset này `gp` dùng phép sửa ngẫu nhiên còn `gprt` dùng Transformer để chọn đặc trưng. Để đối chiếu GP thuần và GPRT cũ ở cùng quy mô, dùng `dvrpsim_drone_additive.json` với `population_size=12` và `cycles=10` trong một tệp riêng, giữ nguyên các tùy chọn CLI và đổi thư mục output.

```powershell
$editRun = @('--fleet', '10', '--fold', '0', '--seeds', '62', '63', '64',
             '--insertion-gaps', '5', '--retry-earlier-gaps', '--screen-initial-rules',
             '--methods', 'gp', 'gprt', '--output', 'outputs/parent_pilot_fold0')
& $projectPython run_dvrpsim_drone.py train @editRun --config parent_pilot
& $projectPython run_dvrpsim_drone.py test @editRun
```

Dùng `parent` cho 32 cây và 32 chu kỳ. Đổi thư mục output cho từng fold và preset. Cấu hình này đặt `elite_fraction=0.0625` để chọn 2/4 vị trí. Với quần thể 12, tỷ lệ 0.10 đã cho 2 cây. Xem [mô tả phần thưởng, trọng số và ngân sách](MODEL.md#thử-nghiệm-transformer-sửa-cây-gp).

Trong `learning_curves.csv` của GPRT, cột `edits` ghi từng cặp mẹ và con cùng fitness, phần thưởng và cờ vượt cây GP tốt nhất. Ba cột `screened_elites`, `elite_trees` và `elite_weights` cho biết cây nào được dùng để học, với trọng số bao nhiêu. Log JSON trên stdout của GP có các phép sửa ngẫu nhiên tương ứng.

## Tách đóng góp của RL

[Kết quả thử nghiệm bộ chọn mới và đóng góp của REINFORCE](THU_NGHIEM_CHON_CAY_RL.md)

Chạy hai nhánh từ đầu với cùng fold và seed. Lưu vào hai thư mục riêng để tránh nhầm checkpoint. Ví dụ cho fold 0, dùng các fold 1, 2, 3 tương tự.

```powershell
$fold = 0
$options = @('--fleet', '10', '--fold', "$fold", '--seeds', '62', '63', '64',
             '--insertion-gaps', '5', '--retry-earlier-gaps', '--screen-initial-rules',
             '--methods', 'gprt')
foreach ($variant in @('online_no_rl', 'online')) {
    $preset = "${variant}_pilot"
    $out = "outputs/${variant}_fold$fold"
    & $projectPython run_dvrpsim_drone.py train @options --config $preset --output $out
    if ($LASTEXITCODE -ne 0) { throw "Train failed for $variant" }
    & $projectPython run_dvrpsim_drone.py test @options --output $out
    if ($LASTEXITCODE -ne 0) { throw "Replay failed for $variant" }
}
```

Để đo riêng tác động của chọn cây, thêm `'selector'` vào danh sách `$variant` ở vòng lặp trên. Preset chỉ đổi bộ chọn `selector_pilot` giữ nguyên cách học của `parent_pilot`. Để chạy đối chứng sửa ngẫu nhiên với bộ chọn mới, dùng `online_pilot` và `--methods gp`. Xem [cơ chế chọn cây và cập nhật từng phép sửa](MODEL.md#chọn-cây-và-cập-nhật-ngay-sau-từng-phép-sửa).

## Học chọn cây mẹ và vị trí sửa

[Dữ liệu và kết quả của 12 cặp](THU_NGHIEM_VI_TRI_SUA_RL.md) · [Cách tính xác suất của ba quyết định](MODEL.md#học-chọn-cây-mẹ-và-vị-trí-sửa)

Dùng khối lệnh ngay trên, thay danh sách ở dòng `foreach` bằng `@('location_no_rl', 'location')`. Đặt `$fold` lần lượt bằng 0, 1, 2, 3. Giữ cả hai preset ở 12 cây, 10 chu kỳ và 6 mẫu mỗi chu kỳ. Mỗi nhánh có thư mục riêng. Hai preset này chỉ khác `use_reinforce`.

Để kiểm tra riêng tác dụng của gradient chọn cây và nút, chạy thêm khối dưới đây sau khi đặt `$options` cho từng fold như trên. Dùng lại preset bật RL và ngắt gradient tại điểm của cây và nút trước khi tính xác suất. Vẫn lấy mẫu cả ba quyết định. Trọng số dùng chung vẫn thay đổi theo đặc trưng và học bắt chước. Chỉ dùng khối này cho đối chứng phụ, ghi riêng thư mục vì cấu hình lưu trong checkpoint giống bản bật RL.

```powershell
$featureOnly = @'
from unittest.mock import patch
from gprt_vrptw.transformer import CausalTransformer
from run_dvrpsim_drone import main
scores = CausalTransformer.edit_scores
def detached(model, op, tokens):
    return scores(model, op, tokens).detach()
with patch.object(CausalTransformer, 'edit_scores', detached):
    main()
'@
$out = "outputs/location_feature_only_fold$fold"
& $projectPython -c $featureOnly train @options --config location_pilot --output $out
if ($LASTEXITCODE -ne 0) { throw "Train failed" }
& $projectPython run_dvrpsim_drone.py test @options --output $out
```

## So sánh hàm thưởng

Giữ mô hình học chọn mẹ, nút và đặc trưng. Chạy tắt RL `gp_best_no_rl_pilot`, thưởng theo mẹ `location_pilot` và thưởng theo GP tốt nhất `gp_best_pilot` trong các thư mục mới. Hai bản bật RL chỉ khác `edit_reward`. Bản tắt RL vẫn học bắt chước. Chọn xong các cây bằng validation rồi phát lại trên test.

```powershell
foreach ($stage in @('train', 'test')) {
    foreach ($fold in 0..3) {
        $options = @('--fleet', '10', '--fold', "$fold", '--seeds', '62', '63', '64',
                     '--insertion-gaps', '5', '--retry-earlier-gaps', '--screen-initial-rules',
                     '--methods', 'gprt')
        foreach ($variant in @('gp_best_no_rl', 'location', 'gp_best')) {
            $preset = "${variant}_pilot"
            $out = "outputs/reward_comparison/fold_$fold/$variant"
            & $projectPython run_dvrpsim_drone.py $stage @options --config $preset --output $out
            if ($LASTEXITCODE -ne 0) { throw "Failed $stage $variant fold $fold" }
        }
    }
}
```

Trong `test_results.json`, lọc `method == "gprt"` rồi cộng `on_time` và `weighted_km` trên cùng tập bài theo fold và seed. Mỗi nhánh có 168 lượt bài, gồm 56 bài cho mỗi seed. [Công thức và cách đọc log](MODEL.md#thưởng-khi-giao-nhiều-đơn-hơn-gp-tốt-nhất) · [Kết quả](THU_NGHIEM_THUONG_GP.md)

## Cố định 27 cây validation cho mỗi lượt

[Kết quả kiểm tra với các seed mới](THU_NGHIEM_SEED_THUONG_GP.md)

Hai preset `gp_best_no_rl_pilot` và `gp_best_pilot` chỉ khác `use_reinforce`. Lệnh dưới giữ nguyên cách sàng lọc trên train. Ở các chu kỳ 4, 8 và 10, lấy lần lượt 12, 8 và 7 cây đầu tiên theo thứ tự gốc trước khi chấm validation. Bốn luật khởi tạo nằm trong 12 cây đầu. Cây chưa được xét ở chu kỳ 8 vẫn có thể được chọn ở chu kỳ 10. Nếu thiếu cây, lệnh báo lỗi để tránh so sánh hai ngân sách khác nhau.

```powershell
$fixedValidation = @'
from unittest.mock import patch
from run_dvrpsim_drone import main
from gprt_vrptw import trainer
from gprt_vrptw.selection import validation_candidates

def capped(archive, evaluator, screening, limit, initial_trees, validated):
    proposed = validation_candidates(archive, evaluator, screening, limit, initial_trees, validated)
    count = {0: 12, 12: 8, 20: 7}[len(validated)]
    if len(proposed) < count:
        raise RuntimeError("Insufficient distinct validation candidates")
    return proposed[:count]

with patch.object(trainer, "validation_candidates", capped):
    main()
'@
foreach ($stage in @('train', 'test')) {
    foreach ($fold in 0..3) {
        foreach ($variant in @('gp_best_no_rl', 'gp_best')) {
            $options = @('--fleet', '10', '--fold', "$fold", '--seeds', '65', '66', '67',
                         '--insertion-gaps', '5', '--retry-earlier-gaps', '--screen-initial-rules',
                         '--methods', 'gprt', '--output', "outputs/fixed27/fold_$fold/$variant")
            if ($stage -eq 'train') {
                $preset = "${variant}_pilot"
                & $projectPython -c $fixedValidation train @options --config $preset
            } else {
                & $projectPython run_dvrpsim_drone.py test @options
            }
            if ($LASTEXITCODE -ne 0) { throw "Failed $stage $variant fold $fold" }
        }
    }
}
```

Đếm số cây theo cột `validated_now` trong `learning_curves.csv`. Tổng `validation_instance_requests` ở `policy.json` phải bằng 27 nhân số bài validation của fold. Ở `test_results.json`, chỉ lấy `method == "gprt"`, ghép theo fold, seed và tên bài. Tính chênh lệch số đơn giao đúng hạn bằng kết quả bật RL trừ kết quả tắt RL. Để chạy lại nhóm cũ từ đầu với cùng giới hạn, thay danh sách seed bằng 62, 63, 64 và dùng thư mục mới.

## Kết quả và kiểm tra

- `benchmark.json` ghi cấu hình điều phối, danh sách bài toán và nhóm dữ liệu.
- Mỗi cặp phương pháp–seed xuất `policy.json` và `final_heuristic.txt`. GPRT lưu thêm checkpoint và log từng cycle.
- `test_results.json` chứa kết quả 100 khách. `transfer_results.json` chứa kết quả 200 và 400 khách.

Để kiểm tra mô phỏng và cơ chế tiếp tục huấn luyện, chạy `& $projectPython -m pytest -q`.
