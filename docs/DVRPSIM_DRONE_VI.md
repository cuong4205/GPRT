# Xe tải–drone động

## Bài toán và dữ liệu

Một đội xe tải cố định phục vụ đơn từ một depot. Mỗi đơn có tọa độ, nhu cầu, thời điểm xuất hiện và cửa sổ thời gian. Xe tải có thể giao trực tiếp hoặc mang theo hàng để drone giao. Mỗi lượt bay (sortie) phục vụ một khách giữa hai điểm dừng liên tiếp của xe, kể cả chặng depot–depot. Xe tải và drone phải gặp lại trước khi xe tiếp tục phục vụ ở điểm dừng kế tiếp. Một xe có thể về depot rồi đi chuyến mới.

Bộ `data/Dataset_DVRPTW_drone_GP_RNN/` có 56 instance 100 khách, 60 instance 200 khách và 60 instance 400 khách. Tỷ lệ đơn xuất hiện sau thời điểm 0 lần lượt là 54,6%, 63,5% và 68,1% theo số đơn trong từng quy mô. Dòng dữ liệu đầu tiên là depot ID 0, các dòng sau được đánh ID theo thứ tự. Tên instance giữ nhóm C/R/RC và loại cửa sổ 1/2. Parser kiểm tra schema, khung thời gian và năng lực tải, tính hash nội dung cho từng file và hash của tập tọa độ khách để tạo split. [Bộ đọc CSV và chia tập](../dvrpsim_drone/data.py)

| Cột CSV | Ý nghĩa và cách dùng |
|---|---|
| `x`, `y` | Tọa độ, dùng khoảng cách Euclid tính theo km |
| `demand` | Khối lượng hàng tính theo kg, gồm cả hàng drone trong tổng tải chuyến xe |
| `open`, `close` | Thời điểm sớm nhất bắt đầu và hạn **hoàn tất** phục vụ. `close` của depot là hạn về |
| `servicetime` | Giá trị thời lượng gốc của CSV. Lịch chạy lấy thời lượng theo phương tiện từ file setting |
| `drone_serve` | Cờ đủ điều kiện drone. Demand cũng phải nằm trong tải trọng drone |
| `time` | Thời điểm release tính theo phút, parser yêu cầu `0 ≤ time ≤ open ≤ close` |

| Tham số setting | Giá trị và vai trò |
|---|---|
| `TruckSpeed`, `DroneSpeed` | 50 và 80 km/h, parser quy đổi sang km/phút |
| `TruckCapacity`, `DroneCapacity` | 1300 và 10 kg, dùng cho kiểm tra tải chuyến và khả năng giao drone |
| `ServiceTimeTruck`, `ServiceTimeDrone` | 10 và 5 phút cho mỗi lần giao |
| `LaunchTime`, `RecoveryTime`, `Endurance` | 1, 1 và 30 phút. Endurance tính từ lúc bắt đầu phóng đến hết thu hồi, gồm bay, chờ, giao và đồng bộ |
| `ServiceWindow` | 5 phút trong metadata setting. Cửa sổ áp dụng khi mô phỏng lấy từ `open`, `close` của CSV |

CSV quy định giờ công bố và hạn giao. Đơn hết hạn mà chưa được giao được tính vào số đơn chưa phục vụ. Mô hình xe tải–drone hiện dùng tốc độ và thời lượng phục vụ cố định, một drone hoạt động tại một thời điểm trên mỗi xe và thời gian thu hồi xác định theo lịch. [File setting](../data/Dataset_DVRPTW_drone_GP_RNN/dvrptw-setting.txt) · [Kiểm tra lịch](../dvrpsim_drone/routing.py)

## Điều phối theo sự kiện

1. Mỗi CSV tạo một episode. DVRPSim quản lý đồng hồ và vòng đời đơn. Callback release thêm đơn vào tập chờ. Điều phối được yêu cầu khi có release, chuông hẹn xuất phát hoặc xe về depot. Ở cùng một mốc giờ, release và xe về được xử lý trước chuông hẹn và điều phối.
2. Bộ điều phối dựng lại các kế hoạch tạm của xe rảnh. Duyệt các đơn đã xuất hiện theo `(close, customer_id)` và thử chèn đơn bằng xe hoặc bằng sortie nếu đủ điều kiện. `--insertion-gaps` đặt số vị trí thử từ cuối mỗi tuyến trong vòng đầu, mặc định là ba. `--retry-earlier-gaps` mở rộng sang các vị trí sớm hơn khi vòng đầu không tìm được phương án khả thi.
3. Với từng ứng viên, tính lại cả lịch từ thời điểm hiện tại. Loại nếu vượt tải, có đơn chưa release, vượt `close`, về depot trễ hoặc vượt endurance. Nếu có sortie, điểm gặp lại là thời điểm muộn hơn giữa xe và drone cộng thời gian thu hồi. Trong các ứng viên khả thi, lấy `(heuristic score, vehicle ID, insertion index)` nhỏ nhất. Vì thứ tự duyệt đơn theo hạn đã cố định, heuristic quyết định xe, phương thức giao và vị trí chèn.
4. Kế hoạch có thể chờ ở depot để gom đơn. Mặc định thời gian giữ là 5 phút kể từ kế hoạch đầu của xe và có thể chờ thêm nếu các dịch vụ ở chặng đầu chưa sẵn sàng. Nếu lịch xuất phát muộn mất khả thi, xe có thể xuất phát ngay bằng lịch hiện tại. Gán tạm có thể đổi khi có sự kiện tiếp theo.
5. Khi xe xuất phát, các đơn trên chuyến được cam kết và rời tập chờ. Simulator phát lại timeline phóng, giao, thu hồi, về depot, kiểm tra độc lập thời điểm giao và trạng thái sortie khi phát sự kiện. Đơn còn lại cuối episode được tính là chưa phục vụ. [Điều phối và vòng đời đơn](../dvrpsim_drone/simulator.py) · [DVRPSim](https://pypi.org/project/dvrpsim/1.0.0/)

`--trip-refinement-passes` bật tinh chỉnh sau khi đã chốt đơn và giờ xuất phát. Mỗi lượt thử đảo một đoạn điểm dừng hoặc chuyển một điểm giao đủ điều kiện từ xe tải sang drone. Bộ điều phối chỉ nhận phương án giảm km có trọng số và hoàn tất trước hoặc đúng mốc về depot của kế hoạch ban đầu. Xe về sớm được giữ ở depot đến mốc khả dụng đã đặt, để lần điều phối sau dùng cùng lịch khả dụng. Kết quả ghi số chuyến đã đổi, số phút giữ xe và hash của tập khách đã phục vụ để đối chiếu theo episode. [Tinh chỉnh chuyến](../dvrpsim_drone/routing.py)

## Luật chấm vị trí chèn

Terminal được đo sau khi tính lịch ứng viên. `horizon` là hạn về depot, còn `truck_service` là thời gian phục vụ của xe.

| Terminal | Giá trị |
|---|---|
| `slack`, `trip_duration` | Thời gian từ lúc giao đến hạn của đơn và từ hiện tại đến lúc về depot, chia horizon |
| `remaining_capacity`, `demand` | Tải trống sau khi chèn và nhu cầu đơn, chia tải trọng xe |
| `current_time`, `order_age` | Thời điểm hiện tại và thời gian từ release, chia horizon |
| `extra_truck_km`, `extra_drone_km` | Km tăng thêm cho từng phương tiện, chia tích horizon và tốc độ tương ứng |
| `rendezvous_wait`, `endurance_margin` | Tổng chênh lệch thời điểm đến điểm hẹn, chia horizon. Biên endurance nhỏ nhất, chia endurance |
| `is_drone`, `is_new_trip` | Cờ giao bằng drone và cờ mở chuyến ở xe đang có kế hoạch rỗng |
| `extra_duration`, `extra_cost` | Phần tăng thời gian kết thúc, chia `truck_service`. Phần tăng km có trọng số, chia tích tốc độ xe và `truck_service` |
| `service_wait`, `min_route_slack`, `service_delay` | Tổng chờ mở cửa, biên thời gian nhỏ nhất của tuyến kể cả depot, thời gian từ hiện tại đến lúc giao đơn. Cả ba chia `truck_service` |

## Chia tập theo tọa độ

Với bộ 100 khách, bốn nhóm tọa độ được sắp theo hash của tập tọa độ. `--fold 0..3` chọn một nhóm test, nhóm liền sau theo vòng làm validation, hai nhóm còn lại làm train. Preset chính dùng quần thể 32 cây, 6 mẫu Transformer, 32 cycle và batch 4. Bộ 200/400 có 120 instance transfer và được đánh giá riêng.

| Fold | Nhóm test | Train | Validation | Test |
|---:|---|---:|---:|---:|
| 0 | C1 | 31 | 16 | 9 |
| 1 | RC1/RC2 | 17 | 23 | 16 |
| 2 | R1/R2 | 25 | 8 | 23 |
| 3 | C2 | 39 | 9 | 8 |

## Huấn luyện, chọn luật và kiểm thử

- **Train.** `DynamicEvaluator` chạy một episode cho mỗi cặp cây–instance trong batch. Fitness xếp lần lượt theo tỷ lệ chưa giao trung bình, quãng đường có trọng số trên mỗi khách, số xe dùng và số node nhân hệ số phạt. Quãng đường có trọng số là `truck_km + drone_cost_ratio * drone_km`. Vi phạm cứng bị loại trước dispatch, lỗi mô phỏng làm dừng đánh giá. Cùng evaluator cấp fitness cho tiến hóa GP, reward các cây Transformer và sàng lọc elite.
- **Validation.** Dùng cùng môi trường điều phối trên nhóm validation để chọn cây cho mỗi cặp method–seed. `--screen-initial-rules` chọn luật khởi tạo cho hai phương pháp trên một tập con cố định của train, trước khi vào vòng huấn luyện.
- **Test và transfer.** Runner đối chiếu manifest dữ liệu, fleet, fold và cấu hình điều phối, rồi nạp token của cây trong `policy.json`. Test chạy episode với cây cố định. Ba đối chứng duyệt cùng thứ tự đơn và xếp phương án bằng chi phí tăng thêm (greedy), biên thời gian của đơn (EDD) hoặc thời lượng chuyến (`trip_duration`).
- **Chỉ số.** Báo tỷ lệ giao đúng hạn, số đơn chưa giao, km xe/drone và km có trọng số, số xe dùng, số lượt giao drone, thời gian chờ gặp lại, số lần đổi gán và p95 độ trễ điều phối. So GP/GPRT trên cùng instance, seed và điều kiện chạy. Đọc mức phục vụ cùng quãng đường vì hai heuristic có thể giao số đơn khác nhau. [Evaluator động](../dvrpsim_drone/evaluator.py) · [Runner train/test](../run_dvrpsim_drone.py)

## Tham số điều phối và giao thức

| Tham số CLI | Vai trò |
|---|---|
| `--fleet`, `--fold` | Số xe bắt buộc và nhóm tọa độ giữ lại |
| `--seeds`, `--methods`, `--threads` | Seed khởi tạo tìm kiếm, lựa chọn GP/GPRT, số thread PyTorch |
| `--eval-workers` | Số tiến trình phát lại policy. Chế độ song song tái dùng kết quả cho các policy có cùng biểu thức. Dùng 1 tiến trình khi đo độ trễ điều phối |
| `--trip-refinement-passes` | Số lượt cải thiện chuyến khi chạy `validation` hoặc `test`. Giá trị 0 phát lại chuyến gốc |
| `--config` | Tên preset hoặc đường dẫn JSON huấn luyện, mặc định `additive` |
| `--hold-minutes`, `--depart-after-hold` | Thời gian giữ ở depot, mặc định 5 phút. Cờ xuất phát sau thời gian giữ tắt cơ chế chờ thêm theo thời gian mở cửa |
| `--drone-cost-ratio`, `--truck-only` | Trọng số km drone, mặc định 0.25. Cờ truck-only tắt ứng viên giao bằng drone |
| `--insertion-gaps`, `--retry-earlier-gaps` | Số vị trí chèn thử trong vòng đầu và tùy chọn thử các vị trí sớm hơn khi cần |
| `--screen-initial-rules` | Sàng lọc luật khởi tạo trên train |
| `--transfer`, `--resume` | Test trên bộ 200/400, hoặc tiếp tục một lượt train GPRT đang dang dở |

[Giải thích cấu hình GP/Transformer/RL](MODEL.md#cấu-hình-từng-thành-phần) · [Lệnh huấn luyện và đánh giá](RUN_GPRT_VRPTW.md#huấn-luyện-và-test-xe-tải-với-drone)
