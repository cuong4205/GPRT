# Mô hình và quy ước hiện hành

## Cách GP và GPRT tìm heuristic

Một heuristic là cây biểu thức được biểu diễn bằng token prefix. Grammar ràng buộc cấu trúc, độ sâu và số token; phép chia có bảo vệ. Các terminal và toán tử được định nghĩa tại `gprt_vrptw/grammar.py`. Heuristic chấm điểm các quyết định khả thi do bộ dựng tuyến đề xuất; bộ dựng tuyến và kiểm tra ràng buộc thuộc môi trường, không thuộc Transformer.

Trong mỗi cycle, GPRT lấy mẫu biểu thức từ Transformer causal theo grammar, kết hợp chúng với cây ngẫu nhiên và các cây seed được cấu hình, rồi tiến hóa quần thể bằng GP. Fitness của các mẫu Transformer được xếp hạng để tạo reward; REINFORCE dùng log-xác suất của chính các mẫu on-policy đó. Elite từ GP được sàng lọc và truyền vào một loss imitation riêng, không coi chúng là mẫu on-policy. Loss kết hợp policy loss, imitation và entropy. Preset xe tải–drone dành hai slot để gieo cây từ archive.

GP thuần dùng cùng grammar, evaluator và quy tắc chọn trên validation; các slot tương ứng với mẫu Transformer được dành cho khám phá ngẫu nhiên. Cùng cấu hình số slot/cycle không có nghĩa là cùng thời gian chạy hay cùng số lượt mô phỏng thực sau cache. Log phân biệt request, cache hit và số lần đánh giá instance thực tế.

## Xe tải–drone động

GP và GPRT được huấn luyện trực tiếp trên episode từ CSV. Split theo nhóm tọa độ của bộ 100 khách: một nhóm test, nhóm tiếp theo validation, các nhóm còn lại train; 200/400 khách dùng đánh giá chuyển quy mô. `--fleet` là số xe bắt buộc. Fitness ưu tiên lần lượt tỷ lệ chưa giao, `(km truck + hệ số × km drone) / số khách`, số xe và độ phức tạp; ràng buộc cứng được kiểm tra trước dispatch. Hạn khách là hạn **hoàn tất** phục vụ. Chi tiết giả định, cách khóa policy và kết quả: [DVRPSIM_DRONE_VI.md](DVRPSIM_DRONE_VI.md).

## Preset huấn luyện

`configs/dvrpsim_drone_additive.json` là preset mặc định với 32 cây, 6 mẫu Transformer và một thế hệ GP
mỗi cycle. Một lượt huấn luyện có 32 cycle với batch 4 instance. Transformer dùng embedding 32 chiều,
4 đầu attention, một lớp và FFN 64 chiều. Cây có tối đa 19 token và độ sâu 4.

## Diễn giải

Tách chi phí tìm heuristic offline khỏi thời gian áp dụng online; chọn mô hình bằng validation và báo test theo toàn bộ seed đã định. Không suy ra tối ưu, hiệu quả vận hành thực hay khả năng tổng quát hóa ngoài các điều kiện đã đo.
