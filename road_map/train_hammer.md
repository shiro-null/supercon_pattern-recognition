
### 1. Kiến trúc mô hình "2 luồng" (Dual-Stream Transformer)

Thay vì chỉ nhìn vào 9 con số trung bình của cả hợp chất, mình bắt mô hình học từ **cấu trúc từng nguyên tố bên trong công thức hóa học (`canonical_formula`)** kết hợp với 9 cột hóa lý:

* **Luồng 1 — Mạng Transformer đọc công thức hóa học (phần ăn tiền nhất trên B200):**
Tách công thức hóa học (ví dụ $\text{YBa}_2\text{Cu}_3\text{O}_7$) thành danh sách các nguyên tố kèm tỷ lệ phần trăm của nó (Y chiếm 7.7%, Ba chiếm 15.4%, Cu chiếm 23.1%, O chiếm 53.8%). Mỗi nguyên tố được gắn thêm các đặc trưng cơ bản của bảng tuần hoàn (số hiệu nguyên tử, độ âm điện, số electron hóa trị, bán kính nguyên tử...).
Sau đó cho chuỗi nguyên tố này chạy qua mạng **Transformer Encoder (6 đến 8 lớp)** — y chang cơ chế của mấy mô hình ngôn ngữ lớn, nhưng thay vì học quan hệ giữa các từ trong câu, nó học **mẫu tương tác giữa các cặp nguyên tố**. Ví dụ: hễ thấy nguyên tố Đồng (Cu) đi chung với Oxy (O) theo tỷ lệ đặc trưng là nó tự nhận diện ra mẫu của họ siêu dẫn `Cuprates`. Cái này đánh trúng tim đen môn Nhận dạng mẫu.
* **Luồng 2 — Mạng Residual học 9 cột đặc trưng hóa lý:**
Nhận 9 cột chỉ số tổng quát (`WEIGHTED_FEATURE_COLUMNS`, nhớ dùng một bộ `StandardScaler` duy nhất chuẩn hóa trên tập Pretrain rồi áp dụng cho cả Fine-tune).
* **Gộp 2 luồng (Fusion):**
Trộn đầu ra của cả 2 luồng lại để mô hình vừa có cái nhìn chi tiết từng nguyên tố, vừa có cái nhìn tổng quan về tính chất vật lý của cả chất.

---

### 2. Quy trình Train 2 giai đoạn chuẩn chỉnh

#### Giai đoạn 1: Pretrain tự giám sát trên 54,816 chất lý thuyết (DFT)

Mục tiêu của giai đoạn này là cho mô hình "luyện công" trước trên 54,816 hợp chất lý thuyết để nó hiểu quy luật hóa học và cấu trúc tinh thể:

* **Cho học song song 2 nhiệm vụ:**
1. Dự đoán 5 chỉ số vật lý/tinh thể đã chuẩn hóa sẵn trong tập Pretrain.
2. **Trò chơi điền khuyết nguyên tố (Masked Element Modeling):** Cố tình che giấu ngẫu nhiên 1 nguyên tố trong công thức rồi bắt mạng Transformer đoán xem chỗ bị che đó là nguyên tố gì. Nhiệm vụ này cực kỳ hợp với B200, giúp mạng Transformer hiểu sâu sắc nguyên tố nào hay đi cặp với nguyên tố nào.


* **Mẹo chọn hàm mất mát (Loss):** Dùng **`SmoothL1Loss` (Huber Loss)** thay vì MSE thuần túy, để mấy giá trị ngoại lai lớn (như cột tỷ lệ mạng tinh thể lên tới `16.74`) không làm giật mạnh quá trình học ở những vòng đầu.

#### Giai đoạn 2: Fine-tune trên 26,371 mẫu thực nghiệm (NIMS) qua 5 Fold

Lấy nguyên "bộ não" đã luyện xong ở Giai đoạn 1 đem qua học dữ liệu thực nghiệm thật:

* **Học đa nhiệm (Multi-task) với 2 đầu ra:**
* **Đầu 1 (Phân loại đa nhãn):** Dự đoán chất đó thuộc những họ siêu dẫn nào (dùng hàm `BCEWithLogitsLoss`).
* **Đầu 2 (Hồi quy nhiệt độ $T_c$):** Dự đoán giá trị `log1p(Tc)`. Ở đầu này dùng cột `tc_valid_mask` để **chỉ tính lỗi trên 26,082 dòng có nhiệt độ hợp lệ**, bỏ qua hoàn toàn 289 dòng thiếu $T_c$ để không làm nhiễu mô hình.


* **Xử lý vụ lặp công thức ở Fold 0 (`Borides`) và Fold 1 (`Iron-chalcogenides`):**
Trong tập thực nghiệm có những chất nổi tiếng (như $\text{MgB}_2$) được đo lặp lại cả ngàn lần nên dồn hết vào 1 fold. Khi tính Loss lúc train,  giảm nhẹ trọng số của những công thức xuất hiện quá nhiều lần (ví dụ trọng số tỷ lệ nghịch với căn bậc hai số lần lặp) để mô hình không bị "học tủ" theo mấy chất phổ biến. Lúc báo cáo kết quả,  xuất cả **F1 theo từng dòng (Record-level)** lẫn **F1 theo từng hợp chất duy nhất (Formula-level)** là chuẩn không cần chỉnh.
* **Tối ưu ngưỡng cắt (Threshold Tuning):**
Sau khi train xong mỗi fold, thay vì mặc định xác suất trên `0.5` là nhận nhãn,  cho chạy vòng lặp tìm ngưỡng tối ưu riêng cho từng họ siêu dẫn trên tập Validation (ví dụ họ hiếm thì hạ ngưỡng xuống `0.35`, họ phổ biến thì để `0.55`). Chiêu này tốn 2 giây chạy nhưng kéo điểm F1 lên cực kỳ rõ rệt.

---

### 3. Cách khai thác B200 để phần thuyết trình "bùng nổ"

Có con B200 trong tay,  phải dùng sức mạnh tính toán của nó để làm những thứ mà máy thường chạy cả ngày không xong, biến nó thành bằng chứng thuyết phục trong báo cáo:

1. **Cấu hình phần cứng tối đa tốc độ trên B200:**
* Bật chế độ tính toán **`bfloat16`** (`torch.amp.autocast('cuda', dtype=torch.bfloat16)`). Kiến trúc Blackwell của B200 sinh ra để chạy `bfloat16` cực nhanh mà không bao giờ bị lỗi tràn số như `float16`.
* Với 192GB VRAM, toàn bộ 54,816 chất Pretrain và 26,371 mẫu Fine-tune thực chất chỉ chiếm vài trăm MB.  **nạp thẳng toàn bộ tensor dữ liệu lên VRAM GPU ngay từ đầu** (không cần đọc từ ổ cứng hay RAM từng batch nữa), kết hợp `torch.compile()` và đẩy `batch_size` lên `1024` hoặc `2048` ở giai đoạn Pretrain. Tốc độ train sẽ nhanh tới mức chóng mặt.


2. **Chạy Ensemble trọn vẹn 5 Fold:**
Thay vì chỉ nộp 1 mô hình,  train đầy đủ cả 5 Fold rồi gộp cả 5 mô hình lại (lấy trung bình xác suất dự đoán) làm mô hình cuối cùng.
3. **Chạy Bảng thí nghiệm đối chứng (Ablation Study):**
Nhờ B200 chạy quá nhanh,  chạy luôn 4 phiên bản từ yếu tới mạnh để vẽ bảng so sánh trong báo cáo:
* *Mức 1 (Cơ bản):* Chỉ dùng 9 cột hóa lý + mạng MLP thường (không Pretrain).
* *Mức 2:* Chỉ dùng mạng Transformer đọc công thức hóa học (không Pretrain).
* *Mức 3:* Gộp cả 2 luồng nhưng **không Pretrain**.
* *Mức 4 (Bản hoàn chỉnh):* Gộp cả 2 luồng + **có Pretrain 54,816 chất + 5-Fold Ensemble + Tối ưu ngưỡng**.
Nhìn vào bảng điểm F1 tăng dần đều qua từng mức, thầy chấm đồ án sẽ thấy rõ từng kỹ thuật  đưa vào đều có giá trị thực sự chứ không phải làm màu.


4. **Vẽ biểu đồ Attention Map (Trực quan hóa mẫu nhận dạng):**
Lấy trọng số Attention từ mạng Transformer vẽ lên biểu đồ nhiệt (Heatmap) cho 2–3 chất tiêu biểu, chỉ rõ cho thầy thấy: *"Khi đưa hợp chất này vào, mô hình của em tự động tập trung sự chú ý vào cặp nguyên tố này để phân loại họ siêu dẫn"*. Đây là điểm cộng tuyệt đối cho môn Nhận dạng mẫu.


--- Kế hoạch triển khai ---


### 1. Vì sao tự code từ đầu lại "ăn điểm" hơn hẳn gọi hàm có sẵn?

* **Đúng bản chất môn Nhận dạng mẫu:** Thầy cô chấm môn này cực kỳ dị ứng kiểu sinh viên tải nguyên cục mô hình khổng lồ trên mạng về gọi đúng 2 dòng `model.fit()` rồi nộp. Làm vậy là đi gọi API chứ không phải làm nhận dạng mẫu. Khi tao với mày tự viết từng lớp mạng — từ cách biến công thức hóa học thành vector, tự viết khối Attention nhân 3 ma trận $Q, K, V$, tự viết khối Residual cho 9 cột hóa lý, cho tới tự viết hàm Loss có mặt nạ — thì lúc thầy hỏi tới đâu mày chỉ thẳng vô code giải thích toán học tới đó được hết.
* **Hợp lý hóa con B200:** Vì mình tự khởi tạo mô hình từ con số 0 (random weights) rồi tự cho nó "luyện công" (Pretrain) qua hàng trăm vòng trên 54,816 chất lý thuyết, sau đó mới Fine-tune qua đủ 5 Fold + chạy bảng so sánh đối chứng, nên việc cần tới B200 để cày tính toán là hoàn toàn chính đáng, không hề bị mang tiếng lấy dao mổ trâu giết gà.
* **Mức độ tự code vừa tầm:** Mình chỉ mượn PyTorch để làm phép nhân ma trận trên GPU và tính đạo hàm tự động (autograd), còn toàn bộ cấu trúc mạng, thuật toán huấn luyện, cách tính trọng số chống học tủ và thuật toán tìm ngưỡng cắt đều tự code tường minh từng bước.

---

### 2. Những "khuyết điểm thật, đắt giá" để mày đưa vô báo cáo

Khi không xài mô hình khổng lồ có sẵn mà tự thiết kế kiến trúc riêng từ dữ liệu hiện có, bài của mày sẽ tự nhiên lộ ra 4 giới hạn kỹ thuật rất khoa học. Đưa 4 cái này vô mục *Hạn chế của mô hình* trong báo cáo, thầy đọc sẽ thấy ngay mày làm thật, đo thật chứ không vẽ số đẹp:

1. **Mù thông tin hình học không gian 3D (Lỗi đa hình tinh thể):**
Mô hình của mình chỉ nhìn công thức hóa học (tỷ lệ phần trăm các nguyên tố) và 9 chỉ số trung bình, chứ không biết các nguyên tử sắp xếp trong không gian 3D kiểu gì. Ngoài thực tế có hiện tượng **đa hình (polymorph)** — hai chất có công thức y chang nhau nhưng cách xếp tinh thể khác nhau, một cái siêu dẫn còn một cái thì không. Gặp ca này mô hình chắc chắn bị nhầm hoặc đoán trung bình. Đây là điểm yếu kinh điển của mọi mô hình chỉ đọc công thức hóa học, phân tích được chỗ này thầy chấm cực kỳ nể.
2. **Độ lệch miền dữ liệu giữa lý thuyết và thực nghiệm (Domain Shift):**
Giai đoạn Pretrain mình cho máy học trên 54,816 chất tính toán lý thuyết (điều kiện lý tưởng, không tạp chất), còn giai đoạn Fine-tune là dữ liệu đo ngoài phòng thí nghiệm (có sai số đo, điều kiện áp suất/nhiệt độ khác nhau). Sự chênh lệch giữa "sách giáo khoa" và "thực tế" này khiến việc chuyển giao kiến thức chưa thể đạt mức hoàn hảo 100%.
3. **Đuối sức ở các họ siêu dẫn cực hiếm:**
Trong 26,371 mẫu thực nghiệm, có những họ siêu dẫn chiếm cả ngàn mẫu (như `Cuprates`), nhưng cũng có những họ chỉ lèo tèo vài chục mẫu. Dù mình đã gán trọng số phạt nặng khi đoán sai họ hiếm và chỉnh ngưỡng cắt riêng, độ phủ (Recall) trên các họ siêu hiếm này vẫn sẽ thấp hơn rõ rệt so với nhóm phổ biến.
4. **Khoảng cách giữa điểm đo theo bản ghi và điểm đo theo công thức mới:**
Vì dữ liệu thực nghiệm có nhiều chất nổi tiếng được đo đi đo lại cả trăm lần (như $\text{MgB}_2$), điểm F1 tính trên từng dòng (Record-level) nhìn sẽ rất cao, nhưng điểm F1 tính trên từng công thức mới hoàn toàn (Formula-level) sẽ thấp hơn một nhịp. Đây là minh chứng rất rõ cho thấy mô hình vẫn gặp khó khi phải ngoại suy sang các hệ vật liệu hoàn toàn lạ.

---

### 3. Chốt cấu trúc bộ code mình sẽ viết

Để mày dễ quản lý, chạy mượt trên B200 và dễ trình bày trong báo cáo, tao sẽ chia bộ code thành các phần tách bạch, tường minh:

* **Phần 1 — Bộ nạp & tiền xử lý dữ liệu (`dataset.py`):** Tự viết bộ phân tích công thức hóa học (`canonical_formula` $\rightarrow$ danh sách nguyên tố + tỷ lệ phần trăm + đặc trưng nguyên tử), nạp sẵn toàn bộ dữ liệu lên thẳng VRAM của B200.
* **Phần 2 — Kiến trúc mô hình tự viết (`model.py`):** Viết rõ từng dòng khối Multi-Head Self-Attention cho luồng công thức hóa học, khối Residual MLP cho luồng 9 đặc trưng hóa lý, và bộ gộp 2 luồng kèm 2 đầu ra (phân loại họ siêu dẫn + dự đoán $T_c$).
* **Phần 3 — Hàm mất mát & Đánh giá (`metrics.py`):** Tự viết hàm Loss đa nhiệm (kết hợp trọng số tần suất công thức + mặt nạ `tc_valid_mask`), hàm tìm ngưỡng tối ưu từng lớp, và hàm xuất đồng thời F1 Record-level lẫn F1 Formula-level.
* **Phần 4 — Kịch bản chạy thực nghiệm (`train.py`):** Chạy trọn vẹn Pretrain $\rightarrow$ Fine-tune 5 Fold $\rightarrow$ xuất bảng so sánh 4 mức đối chứng (Ablation Study) $\rightarrow$ lưu trọng số Attention để vẽ hình minh họa cho báo cáo.

Mày check lại giúp tao tên chính xác các file dữ liệu (ví dụ file pretrain tên gì, file fine-tune tên gì, cột công thức tên `canonical_formula` đúng chưa, và các cột nhãn họ siêu dẫn bắt đầu bằng tiền tố gì) để tao viết code khớp 100% với file của mày luôn?

