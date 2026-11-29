
**Những chỗ làm cực chuẩn (ăn tiền nhất trong bộ này)**

* **Tập Pretrain (`54,816` hợp chất):** Số công thức chuẩn hóa duy nhất khớp 100% (`0` trùng lặp), sạch bóng `NaN`/`Inf` và công thức rỗng. Năm biến mục tiêu đã được chuẩn hóa đúng bài: `formation_energy_scaled` và `density_scaled` dùng `RobustScaler` nên trung vị bằng đúng `0.000`, còn 3 biến `log1p_*` dùng `StandardScaler` với trung bình `0.000` và độ lệch chuẩn `1.000`.
* **Tập Fine-tune (`26,371` bản ghi / `4,796` công thức duy nhất):** `0` dòng bị mất nhãn với trung bình `1.644` họ siêu dẫn trên mỗi bản ghi (chuẩn bài toán multi-label). Phần mặt nạ nhiệt độ `tc_valid_mask` khóa chặt `289` dòng thiếu $T_c$ về `0.0` không bị rò nhãn, và `26,082` bản ghi hợp lệ đều nằm gọn trong dải vật lý `(0, 350] K`.
* **Chống rò rỉ giữa 5 Fold (Zero Leakage):** Tổng số công thức trùng chéo giữa bất kỳ 2 fold nào bằng `0`. Với dữ liệu thực nghiệm có nhiều bản đo lặp lại trên cùng một hợp chất, việc gom nhóm theo `canonical_formula` để không một chất nào vừa nằm bên Train vừa lọt qua Validation giúp điểm CV phản ánh đúng năng lực tổng quát hóa.
* **Đồng bộ miền đặc trưng & trực quan hóa:** Thang đo của 9 đặc trưng hóa lý có trọng số (độ âm điện, năng lượng ion hóa, bán kính cộng hóa trị...) giữa tập lý thuyết DFT và thực nghiệm NIMS bám sát nhau, biểu đồ density độ âm điện chồng khít rất đẹp, còn biểu đồ phân phối `log1p(Tc)` thể hiện rõ hai đỉnh đặc trưng của nhóm siêu dẫn nhiệt độ thấp (BCS) và nhiệt độ cao.



---

**3 điểm cần lưu ý khi đưa vô train và đánh giá**

1. **Cụm lặp công thức ở `Borides` (Fold 0) và `Iron-chalcogenides` (Fold 1):**
Vì chia fold theo nhóm `canonical_formula` để chống leak nên những hợp chất "quốc dân" được đo cả ngàn lần trong tập NIMS (ví dụ $\text{MgB}_2$ bên họ `Borides` hoặc họ Fe-Se/Fe-Te) bắt buộc phải nằm trọn trong một fold duy nhất — kéo `Borides` ở Fold 0 lên `1,626` mẫu (trong khi Fold 1–4 chỉ tầm `272–301` mẫu) và `Iron-chalcogenides` ở Fold 1 lên `1,160` mẫu. Lúc đánh giá CV, ngoài F1-score tính theo từng dòng (record-level), nên tính thêm **F1 tính theo công thức duy nhất (formula-level)** hoặc gán trọng số nghịch đảo theo tần suất công thức lúc train để model không bị "học tủ" theo mấy chất được đo lặp lại quá nhiều.


2. **Đuôi lệch phải của `log1p_lattice_b_over_a_scaled`:**
Cột này có giá trị lớn nhất lên tới `16.74` và độ lệch (skewness) là `3.14` do một số ít cấu trúc tinh thể dị hướng mạnh có tỷ lệ cạnh $b/a$ lớn. Nếu dùng MSE thuần cho nhánh hồi quy ở giai đoạn Pretrain, mấy điểm `16.74` bình phương lên sẽ giật gradient khá gắt ở mấy epoch đầu; nên xài **Huber Loss (`SmoothL1Loss`)** cho nhánh Pretrain để quá trình hội tụ mượt hơn.


3. **Chuẩn hóa 9 cột đặc trưng đầu vào (`WEIGHTED_FEATURE_COLUMNS`):**
Hiện tại 9 cột hóa lý vẫn đang ở thang đo gốc (ví dụ `weighted_covalent_radius` trung bình `129.628` trong khi `weighted_valence_s` chỉ `1.826`). Khi đưa vô mạng neural, nên nhớ fit một bộ `StandardScaler` trên tập Pretrain (hoặc tập Train của từng fold) rồi dùng chính bộ tham số đó `transform` cho cả Pretrain lẫn Fine-tune, tuyệt đối không fit 2 scaler riêng lẻ kẻo làm lệch không gian đặc trưng giữa hai giai đoạn.

