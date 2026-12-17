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

Tùy chọn `reuse_screened_elites` lưu điểm của elite GP trên tập sàng lọc train sau mỗi cycle. GPRT có thể dùng các cây này để gieo quần thể qua `archive_seed_count` và tạo tiền tố qua `guided_samples` từ cycle kế tiếp. Các slot gieo từ archive ưu tiên cây khác với luật khởi tạo và mẫu Transformer đã có trong quần thể. Tùy chọn này mặc định tắt.

## Thử nghiệm Transformer sửa cây GP

Preset sửa cây `parent` dùng `advantage_mode="parent_delta"`. Đây là thiết kế thử nghiệm của dự án. Preset mặc định vẫn dùng thứ hạng trong nhóm mẫu Transformer.

1. **GP đi trước.** Mỗi chu kỳ, GP tiến hóa hai thế hệ trên cùng batch train. Quần thể ban đầu có bốn luật khởi tạo, tối đa hai cây từ kho đã sàng lọc và các cây ngẫu nhiên. Xếp các biểu thức khác nhau của quần thể đầu và cuối theo fitness trên batch này. Giữ các cây còn đủ chỗ cho hai token và một mức sâu. Nếu thiếu cây mẹ thì quay vòng danh sách hợp lệ.
2. **Sáu lượt sửa.** Mỗi cây trong ba cây mẹ đứng đầu nhận một lượt cộng và một lượt trừ. Khi tiền tố là `sub h`, Transformer chọn đặc trưng `x` để tạo `sub(h, x)`. Chỉ log-xác suất của `x` tác động đến REINFORCE. Bỏ `current_time`, `order_age` và `demand` tại vị trí này vì giá trị của chúng cố định giữa các phương án chèn cùng một đơn. Cũng bỏ phép trừ một terminal cho chính nó. Các đặc trưng này vẫn thuộc ngữ pháp GP.
3. **So sánh từng cặp.** Chấm con và mẹ trên đúng batch train đã dùng cho GP. Gọi ΔN là số đơn đúng hạn của con trừ của mẹ. Các instance trong batch có cùng số khách. D là km có trọng số trung bình trên mỗi khách. [Hàm tính mức cải thiện](../gprt_vrptw/improvement.py)

   ```text
   ΔN ≠ 0    A = sign(ΔN) × √|ΔN|
   ΔN = 0    A = 0,25 × tanh((D_mẹ − D_con) / max(0,05 × D_mẹ, 10⁻⁸))
   ```

   Khi hòa cả số đơn và quãng đường, A bằng 0. Dùng trực tiếp A đã tách gradient, giữ mốc 0 cả khi mọi phép sửa đều thua. Số xe và kích thước cây vẫn dùng để phân hạng khi chọn luật. Mức 0,25 và 5% là lựa chọn thử nghiệm. Log `gp_best_before_edits` lưu fitness tốt nhất trong toàn bộ quá trình GP của chu kỳ, có thể tốt hơn cây mẹ của một mẫu cụ thể.
4. **Học từ hai cây.** Ghép quần thể cuối và các con vào kho. Chấm lại bốn vị trí đứng đầu trên sáu bài train cố định. Chọn cây tốt nhất và ưu tiên một cây có tuyến khác, bổ sung theo fitness nếu cần. Với `gain_weighted_elites=true`, tính mức cải thiện của từng cây được chọn so với cây yếu nhất trong bốn vị trí trên cùng tập sàng lọc. Dùng công thức A ở trên để tính `w = 1 + max(0, A)`, rồi chuẩn hóa tổng hai trọng số về 1. Nhánh imitation lấy trung bình có trọng số của NLL từng cây, đã chia theo số token biểu thức. Đây là chênh lệch so với một mốc chung, không suy diễn quan hệ cha con của hai cây GP.
5. **Chu kỳ tiếp theo.** Điểm sàng lọc train được lưu để gieo lại cây tốt từ chu kỳ kế tiếp. Validation chỉ chọn biểu thức cuối. Khi test, bộ điều phối dùng biểu thức đã khóa.

Với preset này, `--methods gp` chạy GP kèm sửa ngẫu nhiên đều trong cùng tập đặc trưng hợp lệ. Cả hai phương pháp dùng cùng lịch tiến hóa, sàng lọc và hạn mức validation. Cây mẹ có thể khác từ chu kỳ thứ hai vì mỗi phương pháp có kho riêng. Để chạy GP theo giao thức cũ, dùng preset mặc định.

Với quần thể P và sáu mẫu, bản sửa cây dùng `3P + 6` lượt chấm biểu thức trên một batch, gồm quần thể đầu, hai thế hệ và sáu con. Bản cũ cũng yêu cầu `3P + 6` lượt vì có một lần gọi lại điểm quần thể cuối đã lưu trong cache. Số mô phỏng thực tế và số lượt sàng lọc cần báo riêng. [Cách chạy](RUN_GPRT_VRPTW.md#thử-nghiệm-sửa-cây-gp)

## Chọn cây và cập nhật ngay sau từng phép sửa

Bản bật RL `online_pilot` và bản tắt RL `online_no_rl_pilot` chỉ khác `use_reinforce`. Hai bản dùng cùng Transformer 11.685 tham số, cùng sáu lượt sửa mỗi chu kỳ và cùng bước khởi tạo. Từ “online” trong tên preset chỉ việc cập nhật ngay trong lúc tìm biểu thức trên train. Khi điều phối trên test, biểu thức được giữ cố định.

### Chọn cây trong giới hạn validation

Khi bật `reserve_initial_validation`, lần validation đầu dành 4 trong 12 vị trí cho bốn luật khởi tạo, theo thứ tự đã sàng lọc trên train. Tám chỗ còn lại lấy từ các cây có điểm sàng lọc train tốt nhất. Từ lần thứ hai, mỗi mốc chọn tối đa 12 biểu thức chưa được xét từ toàn bộ kho đã chấm trên cùng tập sàng lọc train. Bỏ trống vị trí nếu hết cây mới. Mỗi biểu thức chỉ được chấm validation một lần.

Giữ cây tốt nhất qua các mốc theo thứ tự fitness cũ. Khi hòa, giữ cây đã có. Danh sách đã chấm được lưu trong checkpoint. Điểm validation không tham gia xếp hạng cây mẹ, chọn giáo viên hay tính phần thưởng. Hàm [chọn ứng viên](../gprt_vrptw/selection.py) được dùng chung cho GP và GPRT.

### Học từ từng phép sửa

Với `online_edit_lr > 0` và `learn_edit_sites=false`, giữ nguyên ba cây mẹ và hai dấu của mỗi cây trong một chu kỳ. Lần lượt lấy mẫu một đặc trưng, chạy mô phỏng trên batch hiện tại và tính mức cải thiện A so với cây mẹ. Tắt dropout khi chọn đặc trưng để giảm nhiễu. A được giới hạn trong đoạn [−0,5, 1] để giảm ảnh hưởng của những lần sửa làm mất nhiều đơn. Cây mẹ vẫn có thể được giữ lại sau một lần sửa kém.

```text
g = ∇θ log πθ(đặc trưng | dấu, cây mẹ)
w = min(1, max(−0,5, A))
θ ← θ + 0,12 × w × clip_norm(g, 1)
```

Một lần sửa thắng về số đơn có trọng số 1, thua về số đơn có trọng số −0,5. Khi hòa về số đơn, tín hiệu quãng đường nằm trong đoạn [−0,25, 0,25]. Giới hạn chuẩn gradient trước khi nhân trọng số để giữ độ lớn tương đối của tín hiệu quãng đường. Mốc 0,12 và hai ngưỡng là lựa chọn thử nghiệm. Cập nhật này là biến thể REINFORCE có giới hạn gradient và phần thưởng. Mỗi mẫu chỉ được dùng một lần cho gradient chính sách. Mẫu sau lấy theo phân phối vừa cập nhật.

Kết thúc chu kỳ, Adam cập nhật một lần trên NLL có trọng số và entropy của nhánh bắt chước. Khi tắt RL, bỏ qua toàn bộ bước dịch chuyển theo g. Các bước sinh mẫu, chấm điểm, sàng lọc và cập nhật Adam vẫn giữ nguyên. Sau lần đầu chọn đặc trưng khác nhau, hai kho cây và các cây mẹ của những chu kỳ sau có thể khác nhau.

Trong log của chế độ này, `loss` là loss của bước Adam. `policy_loss` là giá trị trung bình quan sát ở các lượt sửa. `policy_gradient_norm` ghi trung bình chuẩn gradient trước khi cắt, đã nhân độ lớn trọng số. Không tính cosine giữa các gradient ở các thời điểm khác nhau. `online_steps` đếm các lượt cập nhật có trọng số khác 0. `validated_now` liệt kê các biểu thức vừa được xét tại một mốc.

## Học chọn cây mẹ và vị trí sửa

Đây là thí nghiệm của dự án. Preset chọn vị trí `location_pilot` bật `learn_edit_sites`. Danh sách đầu vào vẫn gồm tối đa ba cây GP khác nhau đứng đầu trên batch train hiện tại trong số cây còn chỗ để bọc gốc bằng một toán tử và một lá. Giới hạn này bảo đảm mọi nút trong cây đều có thể được bọc mà không vượt độ sâu hoặc số token. Nó cũng loại các cây đã chạm trần độ sâu dù có thể còn nhánh nông.

Mỗi chu kỳ có sáu lượt, xen kẽ cộng và trừ. [Transformer](../gprt_vrptw/transformer.py) dùng lại cột đầu ra của dấu đã định làm điểm vô hướng, không thêm tham số. Trong mỗi lượt, mô hình lấy mẫu ba lần.

1. Đọc lần lượt từng cây dưới dạng tiền tố. Điểm tại token cuối đã có ngữ cảnh toàn cây. Chuẩn hóa các điểm này bằng softmax trên các cây mẹ. Có thể chọn lại cùng cây trong một chu kỳ.
2. Với cây vừa chọn, dùng softmax trên điểm tại token của từng nút hợp lệ. Mỗi nút chỉ thấy tiền tố đến chính nó. Hai lần chuẩn hóa riêng tránh ưu tiên cây nhiều nút chỉ vì nó có nhiều vị trí.
3. Tại nút có cây con S, chèn dấu trước S rồi chép S. Lấy mẫu một đặc trưng x từ các đặc trưng hợp lệ theo tiền tố này. Phần còn lại của cây được giữ nguyên. Ví dụ, sửa nút thứ nhất của `mul(slack, extra_cost)` với dấu trừ và `service_wait` cho ra `mul(sub(slack, service_wait), extra_cost)`.

Với cây mẹ P, vị trí u và dấu o, thay gradient ở mục trên bằng

```text
g = ∇θ [log πθ(P | danh sách, o) + log πθ(u | P, o) + log πθ(x | tiền tố đã sửa)]
```

Tính thưởng bằng chênh lệch so với **đúng cây P đã chọn** trên cùng batch. Giữ nguyên giới hạn thưởng, cắt chuẩn một lần trên gradient tổng và cập nhật một lần mỗi khi thưởng khác 0. Dấu cố định, các token chép lại và các phép lai của GP không có hạng tử log xác suất riêng. Cây có thể thắng mẹ mà vẫn thua GP tốt nhất, nên log ghi cả hai kết quả.

Đối chứng tắt RL `location_no_rl_pilot` dùng cùng ba lần lấy mẫu và cùng bước học bắt chước, với `use_reinforce=false`. Trong log, `edit_parents` liệt kê các cây đủ điều kiện theo thứ tự fitness. `parent_rank` bắt đầu từ 1. `path=[]` là gốc và `path=[2,1]` là con thứ nhất của con thứ hai. Với `--methods gp`, cả ba quyết định đều lấy mẫu ngẫu nhiên đều trong cùng tập hợp lệ.

## Thưởng khi giao nhiều đơn hơn GP tốt nhất

Preset thử nghiệm `gp_best_pilot` đặt `edit_reward="gp_best"` cho bước REINFORCE sau mỗi phép sửa. Lấy cây G tốt nhất trong **toàn bộ các cây GP đã chấm trên batch train hiện tại**, kể cả cây không đủ chỗ sửa. Giữ G cố định suốt sáu lượt. P là cây mẹ thực sự được lấy mẫu ở mỗi lượt và C là cây con. Gọi N là số đơn giao đúng hạn trên batch, D là km có trọng số trung bình trên mỗi khách.

| Điều kiện | Thưởng |
|---|---:|
| N(C) > N(G) | +1 |
| N(P) < N(C) ≤ N(G) | +0,2 |
| N(C) < N(P) | −0,5 |
| N(C) = N(P) | 0,025 × tanh((D(P) − D(C)) / max(0,05 × D(P), 10⁻⁸)) |

Mức +1 đã là trần của cập nhật cũ. Để ưu tiên vượt G, thí nghiệm giảm mức thưởng khi chỉ hơn mẹ xuống một phần năm và giảm hệ số quãng đường xuống một phần mười. Khi hòa G về số đơn, rút ngắn đường đi không đủ nhận +1. Đây là lựa chọn thử nghiệm của dự án. Fitness, trọng số học bắt chước, thứ tự chọn cây trên validation và cách điều phối vẫn giữ nguyên.

Trong log, `gain` giữ mức cải thiện theo công thức cũ so với mẹ. Với preset mới, `reward` ghi thưởng theo bảng và `policy_weight` là trọng số thực sự dùng để cập nhật, bằng 0 khi tắt RL `gp_best_no_rl_pilot`. Cờ `beats_gp_best` so theo toàn bộ fitness, gồm cả trường hợp hòa số đơn. Để đếm lần giao thêm đơn so với G, so tỷ lệ chưa giao ở `child_fitness[1]` với `gp_best_before_edits[1]`.

[Hàm tính thưởng](../gprt_vrptw/improvement.py) · [Cách chạy ba nhánh](RUN_GPRT_VRPTW.md#so-sánh-hàm-thưởng) · [Kết quả thử nghiệm](THU_NGHIEM_THUONG_GP.md)
