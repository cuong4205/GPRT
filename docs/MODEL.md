# Mô hình GPRT và cấu hình

## Ý tưởng

Chen và cộng sự kết hợp Genetic Programming với Transformer huấn luyện bằng RL để sinh heuristic điều phối. Dự án chuyển cơ chế này sang định tuyến có cửa sổ thời gian. Grammar, bộ dựng tuyến, reward theo thứ hạng và các preset bên dưới là thiết kế của triển khai này. [Bài báo GPRT](https://arxiv.org/abs/2504.07779v2) · [Bản PDF trong repo](../RNN+GP.pdf)

Có hai mức quyết định. Ở mức học, Transformer chọn token tiếp theo dựa trên tiền tố chương trình. Một chương trình hoàn chỉnh nhận reward sau khi được chạy trên batch instance. Ở mức vận hành, bộ điều phối tạo ứng viên từ trạng thái hiện tại, loại ứng viên vi phạm ràng buộc và lấy ứng viên có điểm nhỏ nhất theo chương trình. Khi test, đầu vào của bộ điều phối là cây đã khóa từ validation.

```mermaid
flowchart LR
    T["Transformer sinh biểu thức"] --> G["GP tiến hóa quần thể"]
    T --> E["Evaluator dựng tuyến hoặc mô phỏng episode"]
    G --> E
    E --> R["Xếp hạng mẫu Transformer"]
    R --> L["REINFORCE và elite imitation"]
    E --> S["Sàng lọc elite GP"]
    S --> L
    L --> T
    E --> V["Chọn luật trên validation"]
    V --> F["Khóa biểu thức và chạy test"]
```

## Biểu diễn heuristic

Cây `sub(extra_cost, min_route_slack)` có chuỗi prefix `sub extra_cost min_route_slack`. Khi so hai vị trí chèn, điểm thấp hơn ưu tiên chi phí tăng thêm thấp hoặc biên thời gian còn lại lớn hơn. Hai hạng tử trong ví dụ dùng chuẩn hóa của evaluator xe tải–drone.

Grammar có hằng số `-1, -0.5, 0, 0.5, 1, 2`, các toán tử `add, sub, mul, pdiv, min, max, ge, le, and, or, if_else` và bộ terminal theo bài toán. `pdiv` là phép chia có bảo vệ. Grammar đếm các nhánh còn thiếu và giới hạn độ sâu, số token và tính hoàn thành của cây. `BOS`, `EOS` và `PAD` phục vụ mô hình chuỗi. [Grammar](../gprt_vrptw/grammar.py) · [Bộ tính điểm](../gprt_vrptw/evaluator.py)

Transformer là mô hình tự hồi quy với token embedding và vị trí học được, các khối self-attention Pre-LN, feed-forward GELU và lớp chiếu ra vocabulary. Causal mask giới hạn sự chú ý vào tiền tố, padding mask bỏ vị trí đệm, còn grammar mask chỉ cho lấy mẫu token hợp lệ. Log-xác suất của một biểu thức là tổng log-xác suất của các token đã lấy mẫu. [Triển khai Transformer](../gprt_vrptw/transformer.py)

## Vòng huấn luyện

1. Chia train thành các batch theo nhóm instance. Mỗi cycle dùng một batch và quay vòng khi đã dùng hết. Transformer sinh số mẫu đã định. Một phần mẫu có thể được sinh có hướng dẫn. Quần thể GP được bổ sung bằng luật khởi tạo, cá thể từ archive đã sàng lọc nếu bật và cây ngẫu nhiên.
2. GP dùng tournament selection, giữ elite và sinh cây bằng lai ghép cây con, đột biến cây con hoặc sao chép. Cây phải thỏa grammar. Mỗi biểu thức được chấm bằng cùng evaluator và được xếp hạng theo thứ tự từ điển của tuple fitness.
3. Chấm các mẫu Transformer **trước biến đổi GP** trên batch hiện tại. Đổi hạng thành reward trong `[-1, 1]`, giá trị 1 cho hạng tốt nhất và lấy hạng trung bình khi hòa. Với mẫu có tiền tố cố định, REINFORCE dùng xác suất có điều kiện của phần Transformer thực sự lấy mẫu.
4. Lấy ứng viên elite từ quần thể cuối, chấm lại trên tập sàng lọc cố định thuộc train và ưu tiên đa dạng theo tuyến quan sát được trên tập probe. Teacher forcing dùng cây elite hoàn chỉnh để tính log-xác suất âm trung bình trên các token thật dưới policy hiện tại.
5. Theo khoảng validation và ở cycle cuối, lấy ứng viên từ archive theo batch, chấm lại trên cùng tập sàng lọc train rồi chọn trên validation. Khóa biểu thức có fitness validation tốt nhất để test. [Trainer](../gprt_vrptw/trainer.py) · [GP](../gprt_vrptw/gp.py) · [Sàng lọc archive](../gprt_vrptw/selection.py)

Hàm mất mát hiện tại:

```text
L = -mean(A_i · log πθ(tokens_i)) + α · NLL_elite − β · H
```

`A_i` là advantage tách khỏi gradient. Với `batch_standardize`, nó được tính bằng reward trừ trung bình batch rồi chuẩn hóa theo độ lệch chuẩn khi độ lệch này dương. `ewma_scale` dùng baseline trung bình trượt và chuẩn hóa theo độ lệch chuẩn của batch, còn `none` chỉ trừ baseline. `H` là trung bình entropy của nhánh lấy mẫu và teacher forcing. REINFORCE dùng các mẫu on-policy, còn elite GP đóng góp qua `NLL_elite`. Evaluator cung cấp fitness sau khi dựng tuyến hoặc chạy episode. Adam, gradient clipping và backpropagation cập nhật các tham số Transformer. [REINFORCE của Williams](https://doi.org/10.1007/BF00992696) · [Neural-guided GP của Mundhenk và cộng sự](https://arxiv.org/abs/2111.00053)

## Cấu hình từng thành phần

Các preset JSON ghi đè `GPRTConfig`. Cột xe tải–drone là preset mặc định. Với GP-only, các slot tương ứng mẫu neural được dùng cho khám phá ngẫu nhiên và hai phương pháp dùng chung lịch đánh giá train. Bộ đếm lượt yêu cầu chấm, lượt chạy evaluator thực sau cache và số giây đo các loại chi phí khác nhau. [Mặc định](../gprt_vrptw/config.py) · [Preset xe tải–drone](../configs/dvrpsim_drone_additive.json) · [Preset Solomon](../configs/gprt_main.json)

| Tham số | Solomon chính | Xe tải–drone | Ý nghĩa |
|---|---:|---:|---|
| `d_model`, `nhead`, `num_layers`, `dim_feedforward` | 64 / 4 / 2 / 128 | 32 / 4 / 1 / 64 | Kích thước embedding, số đầu attention, số khối, chiều rộng feed-forward |
| `dropout`, `temperature` | 0.1 / 1 | 0.1 / 1 | Regularization khi học và độ phân tán phân phối token |
| `max_tokens`, `max_depth` | 63 / 6 | 19 / 4 | Giới hạn kích thước và độ sâu cây |
| `learning_rate`, `gradient_clip` | 0.001 / 1 | 0.001 / 1 | Bước Adam và ngưỡng chuẩn gradient |
| `population_size`, `transformer_samples` | 64 / 32 | 12 / 6 | Số cây quần thể và số mẫu neural mỗi cycle |
| `tournament_size`, `elite_count` | 5 / 2 | 3 / 2 | Số cây dự tuyển khi chọn cha mẹ và số cây giữ qua thế hệ |
| `crossover_rate`, `mutation_rate`, `reproduction_rate` | 0.6 / 0.3 / 0.1 | 0.6 / 0.3 / 0.1 | Xác suất lai ghép, đột biến và sao chép, tổng bằng 1 |
| `gp_generations`, `cycles`, `batch_size_instances` | 3 / 32 / 4 | 1 / 10 / 4 | Số thế hệ GP trong mỗi lần cập nhật neural, số cycle và số instance/episode mỗi batch |
| `screening_train_size`, `elite_screening_candidates`, `behavior_probe_size` | 8 / 8 / 1 | 6 / 4 / 1 | Kích thước tập sàng lọc train, giới hạn ứng viên elite cần chấm lại, số instance probe |
| `validation_interval`, `validation_candidates` | 4 / 16 | 4 / 12 | Tần suất validation và số ứng viên tối đa sau sàng lọc |
| `archive_seed_count`, `elite_fraction` | 0 / 0.10 | 2 / 0.10 | Số slot dành cho archive và tỷ lệ quần thể đặt mức lấy elite để imitation |
| `alpha`, `beta` | 0.10 / 0.001 | 0.25 / 0.005 | Trọng số imitation và entropy |
| `baseline_decay`, `advantage_mode` | 0.9 / `batch_standardize` | 0.9 / `batch_standardize` | Hệ số trung bình trượt và cách tính advantage |
| `imitation_warmup_steps`, `guided_samples`, `guided_mode` | 0 / 0 / `complete_prefix` | 16 / 3 / `additive_feature` | Bước học luật khởi tạo trước cycle đầu, số slot sinh có hướng dẫn và dạng tiền tố |
| `require_full_train_coverage`, `complexity_penalty` | true / 0.0001 | true / 0.0001 | Yêu cầu đủ cycle để đi hết batch train và hệ số nhân số node trong fitness |

`additive_feature` giữ nguyên cây mẹ `h` rồi lấy mẫu một terminal đặc trưng để sinh `add(h, feature)` hoặc `sub(h, feature)`. `complete_prefix` cho Transformer hoàn thành phần thiếu của một cây hướng dẫn. Preset Solomon additive dùng `initial_rule_tokens` để cấp cùng luật khởi tạo cho GP và GPRT. [Preset Solomon additive](../configs/gprt_solomon_additive.json)

## Solomon VRPTW tĩnh và động

### Bài toán tĩnh

Solomon gồm 56 instance, mỗi instance có một depot và 100 khách. File định nghĩa số xe tối đa, tải trọng, tọa độ, demand, thời gian sẵn sàng, hạn bắt đầu và thời lượng phục vụ. Bộ chia xác định 32 train, 12 validation và 12 test theo sáu nhóm `C1/C2/R1/R2/RC1/RC2`. Khoảng cách Euclid tính đủ chính xác và cũng là thời gian đi. Mỗi xe chạy tối đa một tuyến, bắt đầu và kết thúc ở depot. Bộ dựng xếp hạng các khách có thể nối tiếp, sau đó bộ kiểm tra độc lập kiểm tra tuyến, số xe, tải trọng và thời gian. [Benchmark Solomon](https://www.sintef.no/projectweb/top/vrptw/solomon-benchmark/) · [Bộ dựng tuyến](../vrptw_baselines/solver.py)

Terminal Solomon dùng khoảng cách từ vị trí hiện tại và về depot, demand, thời gian khách và trạng thái tuyến. Có thêm tỷ lệ khách còn lại, tỷ lệ xe còn lại, tỷ lệ khách có thể nối tiếp và hạng khẩn cấp theo hạn khách. Khoảng cách chuẩn hóa theo khoảng cách từ depot đến khách xa nhất với cận dưới 1. Thời gian và tải chuẩn hóa theo horizon và tải xe.

Fitness ưu tiên theo thứ tự số instance bất khả thi, tỷ lệ khách chưa phục vụ, số xe trung bình, khoảng cách chuẩn hóa trên mỗi khách và độ phức tạp cây. Khoảng cách được so sau mức phục vụ và số xe. Khi đối chiếu nghiệm tham chiếu, cần khớp mục tiêu, quy tắc làm tròn và quyền sử dụng xe. [Evaluator Solomon](../gprt_vrptw/evaluator.py)

### Đưa Solomon vào mô phỏng động

Kịch bản giữ nguyên tọa độ, demand, time window và đội xe. `dynamic_ratio=0.70` chọn số đơn ứng viên động theo làm tròn half-up. Với mỗi đơn được chọn, `release = max(0, ready_time - lead)` và `lead` là số nguyên từ 10 đến 15. Vì có thể clamp về 0, số đơn thực sự xuất hiện sau 0 có thể thấp hơn số được chọn. `cancel_candidate_ratio=0.05` chọn yêu cầu hủy độc lập, với độ trễ 1–15 sau release. Đơn đã được gán hoặc hoàn tất giữ nguyên. Kịch bản được lưu theo seed và replay chung cho các policy. Đối chứng trong simulator release tất cả đơn ở 0 và không yêu cầu hủy. [Cấu hình kịch bản](../configs/dvrpsim_dynamic.json) · [Bộ tạo kịch bản](../dvrpsim_dynamic/scenario.py)

Khi có release, hủy thành công hoặc xe về depot, bộ điều phối dựng chuyến cho xe rảnh bằng tập đơn đã biết. Các đặc trưng chuẩn hóa và look-ahead dùng snapshot đã release. Chuyến đã gán được giữ đến lúc xe về depot. Xe có thể thực hiện chuyến tiếp theo trong cùng episode. Bộ audit dựa trên tuyến và sự kiện để kiểm tra release, hủy, giao trùng, tải trọng, thời gian và khoảng cách. Việc không phục vụ được một đơn được ghi thành kết quả chất lượng dịch vụ. [Bộ điều phối Solomon](../dvrpsim_dynamic/routing.py) · [Mô phỏng và kiểm tra độc lập](../dvrpsim_dynamic/simulator.py)

Đây là đánh giá zero-shot. GP và GPRT được học và chọn trên Solomon tĩnh, rồi biểu thức được khóa trước khi replay cùng EDD hoặc greedy. Báo tỷ lệ phục vụ, đơn hủy, đơn còn lại, số xe/chuyến, quãng đường và độ trễ callback trên cùng scenario. Mô phỏng có quyền tái sử dụng xe, vì vậy kết quả nên được đọc theo điều kiện multi-trip của nó. [Hướng dẫn chạy Solomon](RUN_GPRT_VRPTW.md)
