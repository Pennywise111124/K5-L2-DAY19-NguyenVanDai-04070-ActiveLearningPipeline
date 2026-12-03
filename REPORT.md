# Báo cáo Day 19 · Active learning

Giữ các đề mục và điền nội dung vào từng chỗ trống. Nếu chưa có dữ liệu, điền `N/A` và lý do. Giữ thông tin cá nhân ngoài báo cáo.

## 1. Dữ liệu

- **Weight khởi tạo** `yolo26n.pt` (COCO), giữ nguyên ở mọi vòng. Ultralytics 8.4.215, torch 2.14.1+cu130.
- **Số ảnh test và số box theo từng lớp** (`car`, `truck`, `pedestrian`) 30 ảnh: car 82, truck 11, pedestrian 10 (tổng 103).
- **Cách tôi chọn 20 ảnh vòng 0 và lý do** Dùng `al.py init --seed 42`: lấy luân phiên giữa các đoạn ghi trong pool, ảnh cùng đoạn cách nhau ít nhất 3 giây, nhằm trải đều bối cảnh và có thể tái lập.
- **Quy ước tôi tự thêm khi gán nhãn** (kèm ID ảnh nếu có)
  - RV và xe tải thùng bị che một phần gán `truck` (test d19_272); guideline không nêu RV.
  - Hai xe van trắng gán `truck` (test d19_024).
  - Xe van trắng sau xe buýt gán `car` (test d19_084).
  - Người bị che gần hết thì bỏ (test d19_266).
  - Xe mang bảng mũi tên gán `truck` (vòng 0 d19_137); trường hợp này không chắc, vì có thể là rơ-moóc.
  - Sửa nhãn: ban đầu 6 box rơ-moóc bị gán `truck` ở vòng 1 và 2, trái guideline. Đã xóa, train lại vòng 1, soát danh sách vòng 2 mới rồi train lại vòng 2. Bộ test không đổi.

## 2. Kết quả từng phase

Dán bảng từ `results/summary.md` sau khi chạy `python3 tools/al.py summary`.

**AP50** đo chất lượng phát hiện của từng lớp ở ngưỡng [IoU](docs/GUIDELINE.md#2-cách-vẽ-box) 0,50. **mAP50** là trung bình AP50 của các lớp có nhãn trong bộ test. Dấu `–` nghĩa là chỉ số chưa xác định, chẳng hạn AP50 của một lớp không có nhãn test.

| Model | Ảnh train | mAP50 | Precision | Recall | F1 | AP50 car | AP50 truck | AP50 pedestrian |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| baseline | 0 | 0.716 | 0.816 | 0.777 | 0.796 | 0.883 | 0.360 | 0.905 |
| round0 | 20 | 0.723 | 0.889 | 0.777 | 0.829 | 0.920 | 0.451 | 0.798 |
| round1 | 35 | 0.741 | 0.863 | 0.796 | 0.828 | 0.924 | 0.464 | 0.835 |
| round2 | 50 | 0.750 | 0.876 | 0.825 | 0.850 | 0.925 | 0.454 | 0.871 |

## 3. Từng vòng active learning

Dùng số ảnh trong `selections/roundN.txt` làm mẫu số. Lấy số box từ `labels/roundN.edits.json`. Nếu còn ảnh chưa duyệt, ghi lý do.

| Vòng | Số ảnh đã duyệt / số ảnh được chọn | Số box giữ / chỉnh / đổi lớp / thêm / xóa | ID ảnh bất định tiêu biểu và vì sao model phân vân |
|---|---:|---|---|
| round1 | 15 / 15 | 38 / 20 / 0 / 10 / 7 | d19_188 (0.89): xe nhỏ ở xa, ánh nắng thấp ngả màu. d19_230 (0.86), d19_191 (0.86): chói và bóng cây gắt, có rơ-moóc dễ nhầm lớp. Đây là giả thuyết từ việc xem ảnh |
| round2 | 15 / 15 | 20 / 16 / 0 / 4 / 6 | d19_088 (0.80): nhiều xe nhỏ, chồng nhau ở giao lộ. d19_210 (0.66): chói, xe bị biển và thân cây che. d19_057 (0.50): model không có box nên nhận điểm mặc định 0.5. Đây là giả thuyết từ việc xem ảnh |

Nếu đã hoàn thành vòng 3, thêm một dòng vào bảng.

## 4. Phân tích

- **So sánh model sau train với baseline COCO** (dùng AP50 theo từng lớp nếu có) Round2 so với baseline: mAP50 0.716 → 0.750 (+0.034); car 0.883 → 0.925 (+0.042); truck 0.360 → 0.454 (+0.094); pedestrian 0.905 → 0.871 (-0.034). TP/FP/FN: 80/18/23 → 85/12/18; precision 0.816 → 0.876, recall 0.777 → 0.825. Cả nhận nhầm và bỏ sót đều giảm, nhưng bộ test nhỏ và chỉ một seed nên chưa đủ để khẳng định chắc.
- Lớp nào cải thiện nhiều nhất, lớp nào kém nhất và vì sao? Theo AP50, truck tăng nhiều nhất nhưng vẫn thấp nhất; ở ngưỡng 0.25, TP truck giảm 6 → 4 và FP giảm 9 → 1. Car TP tăng 67 → 74. Pedestrian là lớp duy nhất có AP50 thấp hơn baseline, dù TP giữ 7/10. Giả thuyết (chưa kiểm chứng): COCO coi pickup là `truck` còn lab coi là `car`, nên học lại head giúp giảm nhầm (d19_037 baseline đoán `truck` conf 0.89, round2 không còn lỗi này). Truck vẫn thấp do chỉ có 8 box train (vòng 2 không thêm box nào) và xe RV ở test khác dữ liệu train. Pedestrian chỉ có 13 box train, nhiều người nhỏ hoặc bị che.
- **Lỗi theo ID ảnh** (một ví dụ bỏ sót và một ví dụ nhận nhầm nếu có, kèm giả thuyết cho từng lỗi)
  - Bỏ sót (round2): d19_070, truck [325,121,480,194] (cao 73 px). Model đoán `car` (conf 0.68) đúng vị trí, nên bị tính cả FN truck và FP car. Giả thuyết: xe bán tải thùng công vụ có phần đầu giống pickup (lab gán `car`), trong khi train có rất ít xe chuyên dụng.
  - Nhận nhầm (round2): d19_253, pedestrian conf 0.69, thực tế là người đang đạp xe. Giả thuyết: weight COCO coi người đi xe đạp là `person`, còn nhãn train không có đủ ví dụ để model học cách loại trừ.
- Ảnh model chọn khác gì so với ảnh tôi tự chọn ở vòng 0? Vòng 0 lấy luân phiên theo đoạn ghi: 4/20 ảnh không có vật, trung bình 2.25 box/ảnh. Vòng 1 model chọn ảnh đông xe hơn (4.5 box/ảnh, không ảnh rỗng). Vòng 2 còn 2.7 box/ảnh, có 2 ảnh rỗng, một phần do luật cho ảnh không có box điểm 0.5.

Tìm dự đoán theo ID trong `results/roundN/test_predictions.csv`. Trong `preview.jpg`, box xanh là nhãn test và box đỏ là dự đoán. CSV và preview chỉ hiện dự đoán có độ tin cậy từ 0,25. AP50 còn tính dự đoán dưới ngưỡng này.

Nếu `fn = 0` (bỏ sót) hoặc `fp = 0` (nhận nhầm) trong `metrics.json`, ghi `N/A` cho loại lỗi tương ứng, ví dụ `N/A (FP = 0)`.

## 5. Giới hạn

- Bộ test 30 ảnh từ ba đoạn ghi giới hạn cách tôi diễn giải kết quả như thế nào? Truck chỉ có 11 box, pedestrian 10 box (1 box người = 10 điểm recall). Chỉ chạy một seed, nên chênh lệch nhỏ chưa đủ để kết luận. Nhãn test khởi tạo từ bản nháp AI nên có thể thiên lệch. Các ảnh cùng đoạn ghi giống nhau nên cỡ mẫu hiệu dụng còn nhỏ hơn 30; kết quả không đại diện cho đêm, mưa hay địa điểm khác.
- Tôi dừng ở vòng nào, vì sao và sẽ làm gì nếu có thêm hai giờ? Dừng ở round2. Lý do: đã đủ các vòng bắt buộc. Nếu có thêm hai giờ: soát lại nhãn pedestrian và truck, bổ sung ảnh có xe tải và người đi bộ, chạy thêm seed để đo độ dao động.