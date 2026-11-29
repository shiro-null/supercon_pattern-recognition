
### Chốt phương hướng Preprocessing cho pipeline học sâu 2 giai đoạn

Mục tiêu cốt lõi của khâu tiền xử lý này là **đồng bộ hóa không gian biểu diễn đầu vào** giữa hai tập dữ liệu khác nguồn, giúp bộ Encoder (CrabNet / Roost) học quy luật liên kết nguyên tử ở tập lý thuyết xong chuyển sang tập thực nghiệm nhận diện được ngay mà không bị sốc phân phối.

#### 1. Bộ chuẩn hóa công thức hóa học dùng chung (Unified Formula Tokenizer)

Cả hai tập đều đi qua duy nhất một bộ parser công thức hóa học theo quy chuẩn sau:

* **Làm sạch & Giải ngoặc đệ quy:** Xóa toàn bộ khoảng trắng thừa (`PrRu 2 Si 2` $\rightarrow$ `PrRu2Si2`), chuẩn hóa dấu gạch ngang unicode (`−`, `–` $\rightarrow$ `-`), và viết hàm bung ngoặc đơn/vuông (ví dụ `(Ba1-xKx)Fe2As2` hay `CaCd4(TcO3)4`) để cộng dồn chính xác tổng số nguyên tử của từng nguyên tố.
* **Xử lý biến số pha tạp (`x, y, δ`):** Với 78.4% công thức pha tạp bên NIMS, ưu tiên thay giá trị số cụ thể từ cột `variables` (nếu có); nếu bài báo không ghi rõ thì thế một hằng số pha tạp nhỏ đại diện $x = 0.05$ để giữ nguyên sự có mặt của nguyên tố pha tạp trong hợp chất. Loại bỏ 519 dòng nhiễu chỉ chứa ký hiệu biến ảo (`Ln`, `Ax`, `Mx`) không có nguyên tố thật nào.
* **Đóng gói Tensor đầu vào cố định (`MAX_LEN = 10`):** Dùng chung từ vựng **118 nguyên tố** (`0` là Padding, `1` $\rightarrow$ `118` là số hiệu nguyên tử $Z$). Mỗi hợp chất được biến thành cặp tensor kích thước cố định `[10]` gồm `element_ids` (`int64`) và `element_fractions` (`float32`, chuẩn hóa sao cho tổng tỷ lệ mol bằng `1.0`).
* **Ma trận đặc trưng hóa lý nguyên tố (`[119, F]`):** Tính sẵn bảng hằng số vật lý cố định của 118 nguyên tố (số hiệu $Z$, khối lượng nguyên tử, độ âm điện Pauling, bán kính nguyên tử, số electron hóa trị lớp $s, p, d, f$, năng lượng ion hóa thứ nhất...) làm lớp nền cho Element Embedding. Cách này giúp mô hình tự nội suy đặc tính của các nguyên tố hiếm khi chuyển từ miền DFT sang miền thực nghiệm.

#### 2. Tiền xử lý tập Pretrain (`raw_materials_data.csv` $\rightarrow$ `pretrain_dft.pt`)

* **Khử đa hình về trạng thái cơ bản (Polymorph Deduplication):** Gom nhóm 72,640 dòng theo công thức chuẩn hóa và chỉ giữ lại 1 cấu trúc tinh thể có **`formation_energy` thấp nhất** (trạng thái bền vững nhất ở 0 K). Tập Pretrain cô đọng còn **54,816 hợp chất đơn trị (1-1)**, triệt tiêu hoàn toàn hiện tượng một công thức map tới nhiều giá trị thể tích/mật độ khác nhau gây nhiễu gradient.
* **Chuẩn hóa 5 biến mục tiêu vật lý ($Y_{\text{pretrain}}$):**
1. `formation_energy`: chuẩn hóa bằng `RobustScaler`.
2. `density`: chuẩn hóa bằng `RobustScaler`.
3. `log1p(volume)`: biến đổi log để triệt tiêu độ lệch phải cực đại (`skew = 4.55`), sau đó chuẩn hóa bằng `StandardScaler`.
4. `log1p(lattice_c / lattice_a)` và `log1p(lattice_b / lattice_a)`: trích xuất tỷ lệ bất đẳng hướng của ô mạng tinh thể (đặc trưng hình học cực nhạy với các họ siêu dẫn cấu trúc phân lớp như Cuprates và Iron-pnictides), chuẩn hóa bằng `StandardScaler`.



#### 3. Tiền xử lý tập Fine-tune (`supercon2_v22.12.03.csv` $\rightarrow$ `finetune_nims.pt`)

* **Lọc mẫu hợp lệ:** Xóa các dòng thiếu `formula` hoặc `materialClass` và các dòng không chứa nguyên tố thật nào, giữ lại khoảng **26,394 bản ghi thực nghiệm sạch**.
* **Nhãn chính Multi-Label 12 chiều ($Y_{\text{class}}$):** Tách chuỗi cột `materialClass` theo dấu phẩy thành vector nhị phân 12 chiều (`Alloys`, `Oxides`, `Pnictides`, `Iron-pnictides`, `Chalcogenides`, `Borides`, `Iron-chalcogenides`, `Cuprates`, `Fluorides`, `Carbides`, `Hydrides`, `Nitrides`), đồng thời tính sẵn vector trọng số `pos_weight` cho hàm mất mát `BCEWithLogitsLoss` để trị mất cân bằng lớp.
* **Nhãn phụ trợ nhiệt độ tới hạn ($Y_{T_c}$):** Parse cột `criticalTemperature` có nhận diện đơn vị (`mK` chia cho `1000.0`, dạng khoảng lấy trung bình cộng), lọc dải vật lý `(0, 350] K`, biến đổi **`log1p(Tc)`** kèm theo mặt nạ `tc_valid_mask` (mẫu nào thiếu hoặc lỗi số liệu $T_c$ thì chỉ tính loss phân loại họ, không tính loss hồi quy $T_c$).
* **Chia 5-Fold chống rò rỉ dữ liệu:** Dùng `StratifiedGroupKFold` gom nhóm theo **công thức hóa học chuẩn hóa** và phân tầng theo nhãn hiếm nhất của từng mẫu. Bước này đảm bảo tuyệt đối không có chuyện cùng một hợp chất xuất hiện ở cả tập Train lẫn tập Validation.

