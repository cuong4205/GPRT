# Mô hình GPRT và cấu hình

## Ý tưởng

Chen và cộng sự kết hợp Genetic Programming với Transformer huấn luyện bằng RL để sinh heuristic điều phối. Dự án chuyển cơ chế này sang định tuyến có cửa sổ thời gian. Grammar, bộ dựng tuyến, reward theo thứ hạng và các preset bên dưới là thiết kế của triển khai này. [Bài báo GPRT](https://arxiv.org/abs/2504.07779v2) · [Bản PDF trong repo](../RNN+GP.pdf)

Có hai mức quyết định. Ở mức học, Transformer chọn token tiếp theo dựa trên tiền tố chương trình. Một chương trình hoàn chỉnh nhận reward sau khi được chạy trên batch instance. Ở mức vận hành, bộ điều phối tạo ứng viên từ trạng thái hiện tại, loại ứng viên vi phạm ràng buộc và lấy ứng viên có điểm nhỏ nhất theo chương trình. Khi test, đầu vào của bộ điều phối là cây đã khóa từ validation.

```mermaid
flowchart LR
    T["Transformer sinh biểu thức"] --> G["GP tiến hóa quần thể"]
    T --> E["Evaluator mô phỏng episode xe tải–drone"]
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

`A_i` là advantage tách khỏi gradient. Với `batch_standardize`, nó được tính bằng reward trừ trung bình batch rồi chuẩn hóa theo độ lệch chuẩn khi độ lệch này dương. `ewma_scale` dùng baseline trung bình trượt và chuẩn hóa theo độ lệch chuẩn của batch, còn `none` chỉ trừ baseline. `H` là trung bình entropy của nhánh lấy mẫu và teacher forcing. REINFORCE dùng các mẫu on-policy, còn elite GP đóng góp qua `NLL_elite`. Evaluator cung cấp fitness sau khi chạy episode. Adam, gradient clipping và backpropagation cập nhật các tham số Transformer. [REINFORCE của Williams](https://doi.org/10.1007/BF00992696) · [Neural-guided GP của Mundhenk và cộng sự](https://arxiv.org/abs/2111.00053)

## Cấu hình từng thành phần

Các preset JSON ghi đè `GPRTConfig`. Bảng dưới đây mô tả preset xe tải–drone mặc định. Với GP-only, các slot tương ứng mẫu neural được dùng cho khám phá ngẫu nhiên và hai phương pháp dùng chung lịch đánh giá train. Bộ đếm lượt yêu cầu chấm, lượt chạy evaluator thực sau cache và số giây đo các loại chi phí khác nhau. [Mặc định](../gprt_vrptw/config.py) · [Preset xe tải–drone](../configs/dvrpsim_drone_additive.json)

| Tham số | Xe tải–drone | Ý nghĩa |
|---|---:|---|
| `d_model`, `nhead`, `num_layers`, `dim_feedforward` | 32 / 4 / 1 / 64 | Kích thước embedding, số đầu attention, số khối, chiều rộng feed-forward |
| `dropout`, `temperature` | 0.1 / 1 | Regularization khi học và độ phân tán phân phối token |
| `max_tokens`, `max_depth` | 19 / 4 | Giới hạn kích thước và độ sâu cây |
| `learning_rate`, `gradient_clip` | 0.001 / 1 | Bước Adam và ngưỡng chuẩn gradient |
| `population_size`, `transformer_samples` | 32 / 6 | Số cây quần thể và số mẫu neural mỗi cycle |
| `tournament_size`, `elite_count` | 3 / 2 | Số cây dự tuyển khi chọn cha mẹ và số cây giữ qua thế hệ |
| `crossover_rate`, `mutation_rate`, `reproduction_rate` | 0.6 / 0.3 / 0.1 | Xác suất lai ghép, đột biến và sao chép, tổng bằng 1 |
| `gp_generations`, `cycles`, `batch_size_instances` | 1 / 32 / 4 | Số thế hệ GP trong mỗi lần cập nhật neural, số cycle và số instance/episode mỗi batch |
| `screening_train_size`, `elite_screening_candidates`, `behavior_probe_size` | 6 / 4 / 1 | Kích thước tập sàng lọc train, giới hạn ứng viên elite cần chấm lại, số instance probe |
| `validation_interval`, `validation_candidates` | 4 / 12 | Tần suất validation và số ứng viên tối đa sau sàng lọc |
| `archive_seed_count`, `elite_fraction` | 2 / 0.10 | Số slot dành cho archive và tỷ lệ quần thể đặt mức lấy elite để imitation |
| `alpha`, `beta` | 0.25 / 0.005 | Trọng số imitation và entropy |
| `baseline_decay`, `advantage_mode` | 0.9 / `batch_standardize` | Hệ số trung bình trượt và cách tính advantage |
| `imitation_warmup_steps`, `guided_samples`, `guided_mode` | 16 / 3 / `additive_feature` | Bước học luật khởi tạo trước cycle đầu, số slot sinh có hướng dẫn và dạng tiền tố |
| `require_full_train_coverage`, `complexity_penalty` | true / 0.0001 | Yêu cầu đủ cycle để đi hết batch train và hệ số nhân số node trong fitness |

`additive_feature` giữ nguyên cây mẹ `h` rồi lấy mẫu một terminal đặc trưng để sinh `add(h, feature)` hoặc `sub(h, feature)`. `complete_prefix` cho Transformer hoàn thành phần thiếu của một cây hướng dẫn.
