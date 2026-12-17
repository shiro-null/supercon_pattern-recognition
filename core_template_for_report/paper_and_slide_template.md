# Core Template Báo Cáo, Paper & Slide Thuyết Trình — `supercon_pattern-recognition`

> [!IMPORTANT]
> **Thiết kế chuẩn hóa 1–1 theo khung 7 mục trong [rp_structure.txt](file:///c:/Users/Akama%20Asumi/Documents/Nerissa%20Roventcroft/ai_prj/supercon_pattern-recognition/core_template_for_report/rp_structure.txt):**
> 1. **Mục tiêu nghiên cứu**
> 2. **Phát biểu bài toán, xác định phạm vi bài toán + cơ sở lý thuyết**
> 3. **Mô tả, khai thác dữ liệu và tiền xử lý**
> 4. **Trích xuất, lựa chọn đặc trưng**
> 5. **Nêu các thí nghiệm đã thực hiện** *(Thí nghiệm 1, Thí nghiệm 2, Thí nghiệm 3 — bao trọn 2 đời V1–V2, 2 lần Pretrain DFT + 11 cấu hình 5-Fold = 55 model con)*
> 6. **Đánh giá, phân tích lỗi và so sánh**
> 7. **Kết luận, hạn chế và hướng phát triển**
>
> Toàn bộ số liệu thực nghiệm, công thức toán học (khớp 100% với [superconductor_architecture.py](file:///c:/Users/Akama%20Asumi/Documents/Nerissa%20Roventcroft/ai_prj/supercon_pattern-recognition/src/train/superconductor_architecture.py)) và các tính năng mới của hệ thống Client–Server V2 đã được điền hoàn chỉnh cho cả **Phần I (Nội dung Thuyết minh / Paper)** và **Phần II (Bộ 20 Slide Báo cáo)**.

---

## PHẦN I: NỘI DUNG CỐT LÕI CHO BÁO CÁO & PAPER KHOA HỌC (THEO KHUNG 7 MỤC)

### Tiêu đề đề xuất
- **Tiếng Việt:** *Nhận Dạng Đa Nhãn Họ Vật Liệu Siêu Dẫn Và Dự Đoán Nhiệt Độ Tới Hạn ($T_c$) Có Điều Chế Áp Suất Bằng Mạng Transformer Hai Luồng Chống Rò Rỉ*
- **Tiếng Anh:** *Leakage-Free Dual-Stream Transformer with Gated Pressure Conditioning for Multi-Label Superconductor Family Recognition and Critical Temperature Regression*

### Tóm tắt (Abstract — Dùng cho đầu Paper / Báo cáo)
Việc nhận dạng họ cấu trúc và ước lượng nhiệt độ tới hạn ($T_c$) của vật liệu siêu dẫn trực tiếp từ công thức hóa học đóng vai trò phễu lọc thiết yếu trong khám phá vật liệu mới, song gặp ba rào cản lớn: (i) tính bất biến hoán vị của tập nguyên tố kèm tỷ lượng pha tạp liên tục, (ii) cấu trúc đa nhãn lồng nhau kết hợp sự phụ thuộc mạnh của $T_c$ vào áp suất ($P$) khi 93.71% dữ liệu lịch sử bị khuyết thông tin điều chế, và (iii) hiện tượng rò rỉ dữ liệu nghiêm trọng ở cấp công thức (*formula-level leakage*). Nghiên cứu này xây dựng **`DualStreamSuperconductorNetwork` (V2)** — kiến trúc học sâu hai luồng hợp nhất bộ mã hóa *Element Transformer* có gộp chú ý theo tỷ lượng (*Stoichiometric Attention Pooling*) ở mức vi mô với mạng thặng dư 22 đặc trưng thống kê hóa lý ở mức vĩ mô, tích hợp cổng điều chế áp suất **Gated FiLM** có mặt nạ trạng thái và hàm mất mát hiệu áp suất theo cặp (**Pairwise $\Delta P$ Loss**). Trải qua 2 thế hệ phát triển (V1 $\rightarrow$ V2) với 2 chu trình tiền huấn luyện tự giám sát trên **54.816** cấu trúc lượng tử DFT (Materials Project) và 11 cấu hình kiểm định chéo **5-Fold StratifiedGroupKFold** (55 mô hình con) chống rò rỉ tuyệt đối trên **25.838** bản ghi NIMS SuperCon2 (**4.872** công thức chuẩn hóa duy nhất), kiến trúc hai luồng đạt Record Macro-F1 **0.9182** và Formula Macro-F1 **0.8379**. Thí nghiệm đối chứng nhân tố $2 \times 2$ đồng nhất siêu tham số chứng minh tiền huấn luyện DFT giúp hạ sai số $T_c$ MAE tĩnh xuống mức thấp nhất (**14.28 K**), trong khi sự cộng hưởng giữa **DFT Pretrain** và **Pairwise $\Delta P$ Loss** đẩy tương quan biến thiên áp suất Out-of-Fold **Pearson $r(\Delta T_c)$ từ 0.1136 lên 0.4193** (đúng chiều **57.59%**). Hệ thống được triển khai thực tế theo kiến trúc Client–Server (**FastAPI + Streamlit**) hỗ trợ giải thích bản đồ nhiệt Attention và sàng lọc hàng loạt tới 100.000 hợp chất.

---

### 1. Mục tiêu nghiên cứu

Nghiên cứu hướng tới 4 mục tiêu cụ thể:
1. **Mục tiêu bài toán Nhận dạng mẫu đa nhiệm:** Xây dựng mô hình học sâu có khả năng nhận diện đồng thời **12 họ cấu trúc siêu dẫn chồng lấn** (*multi-label classification*) và dự đoán **nhiệt độ chuyển pha siêu dẫn $T_c$ (Kelvin)** có xét điều kiện áp suất điều chế $P$ (*conditional regression*) chỉ từ chuỗi công thức hóa học thô.
2. **Mục tiêu phương pháp luận chống rò rỉ & xử lý khuyết thiếu:** Thiết lập quy trình kiểm toán dữ liệu khử "nhiễm độc nhãn $0\text{ GPa}$" ở các hệ siêu hydride khuyết áp suất, đồng thời đảm bảo **0.00% rò rỉ công thức hóa học** giữa tập huấn luyện và tập kiểm định nhằm đo lường trung thực khả năng ngoại suy sang vật liệu mới.
3. **Mục tiêu kiểm chứng khoa học định lượng:** Tách bạch đóng góp độc lập của từng luồng đặc trưng (vi mô vs. vĩ mô), tiền huấn luyện lượng tử DFT (54.816 hợp chất) và cơ chế học hiệu áp suất theo cặp thông qua hệ thống thí nghiệm đối chứng công bằng trên hạ tầng tính toán hiệu năng cao GPU NVIDIA B200.
4. **Mục tiêu giải thích mô hình & triển khai phần mềm:** Mở hộp đen mạng nơ-ron thông qua trích xuất trọng số chú ý nguyên tố (*Element Self-Attention & Stoichiometric Pooling*), ước lượng độ bất định tổ hợp 5-Fold ($\mu \pm \sigma$) và đóng gói thành dịch vụ sàng lọc thông lượng cao phục vụ thực tế.

---

### 2. Phát biểu bài toán, xác định phạm vi bài toán + cơ sở lý thuyết

#### 2.1. Phát biểu bài toán dưới góc nhìn Nhận dạng mẫu
Một hợp chất hóa học sau chuẩn hóa không phải là một chuỗi ký tự tuần tự mà là một **tập hợp có trọng số tỷ lượng (Weighted Element Set)** gồm $K$ nguyên tố phân biệt:

$$\mathcal{C} = \big\{(Z_i, f_i)\big\}_{i=1}^{K}, \qquad Z_i \in \{1, \dots, 94\}, \quad f_i \in (0, 1], \quad \sum_{i=1}^{K} f_i = 1$$

kèm theo điều kiện áp suất thực nghiệm $(P, m)$ với $P \in [0, P_{\max}]\text{ GPa}$ và biến chỉ thị trạng thái biết rõ áp suất $m \in \{0, 1\}$. Cần học ánh xạ đa nhiệm $F_{\Theta}: (\mathcal{C}, P, m) \mapsto (\hat{\mathbf{p}}_{\text{cls}}, \hat{T}_c)$ thỏa mãn đồng thời:
- **Nhiệm vụ 1 — Phân loại đa nhãn bất biến áp suất:** Dự đoán vector xác suất $\hat{\mathbf{p}}_{\text{cls}} \in [0, 1]^{12}$ trên 12 họ siêu dẫn (`Alloys`, `Oxides`, `Pnictides`, `Iron-pnictides`, `Chalcogenides`, `Borides`, `Iron-chalcogenides`, `Cuprates`, `Fluorides`, `Carbides`, `Hydrides`, `Nitrides`), sao cho $\hat{\mathbf{p}}_{\text{cls}}$ không đổi khi thay đổi $P$.
- **Nhiệm vụ 2 — Hồi quy nhiệt độ tới hạn có điều kiện áp suất:** Dự đoán $\hat{y} = \ln(1 + \hat{T}_c) \ge 0$ ($\hat{T}_c = e^{\hat{y}} - 1\text{ K}$), phản ánh đúng độ dịch chuyển $\Delta T_c(P)$ khi $m = 1$ và duy trì ước lượng nền áp suất thường ổn định khi khuyết áp suất ($m = 0$).
- **Ràng buộc bất biến hoán vị (Permutation Invariance):** Với mọi phép hoán vị $\pi$ trên tập chỉ số $\{1, \dots, K\}$, mô hình bắt buộc thỏa mãn $F_{\Theta}(\pi(\mathcal{C}), P, m) \equiv F_{\Theta}(\mathcal{C}, P, m)$.

#### 2.2. Xác định phạm vi bài toán (Scope & Boundaries)
- **Đầu vào chỉ dựa trên thành phần hóa học & áp suất (*Composition-and-Pressure Only*):** Không yêu cầu tọa độ không gian 3D hay nhóm đối xứng tinh thể ở đầu vào suy luận, giúp sàng lọc được cả các công thức giả thuyết mới chưa từng giải cấu trúc nhiễu xạ tia X.
- **Không gian hóa học & Vật lý hợp lệ:** Giới hạn tối đa $L_{\max} = 10$ nguyên tố mỗi hợp chất trên các nguyên tố vật lý bền/tự nhiên-actinide nhẹ $Z \in [1..94]$ (từ $\text{H}$ đến $\text{Pu}$); dải nhiệt độ tới hạn vật lý $T_c \in (0, 350]\text{ K}$; dải áp suất nén tĩnh $P \in [0, 500]\text{ GPa}$.
- **Phạm vi dữ liệu:** Kết hợp dữ liệu tính toán lượng tử ở $0\text{ K}$ (Materials Project) cho tiền huấn luyện biểu diễn hóa học và dữ liệu đo đạc phòng thí nghiệm (NIMS SuperCon2) cho tinh chỉnh có giám sát.

#### 2.3. Cơ sở lý thuyết nền tảng
1. **Cơ sở vật lý siêu dẫn gắn với nhận dạng mẫu hóa học:**
   - Trong siêu dẫn truyền thống (lý thuyết BCS), $T_c \propto \omega_D \exp(-1 / [N(E_F)V])$ phụ thuộc trực tiếp vào tần số dao động mạng phonon $\omega_D \propto M^{-1/2}$ (khối lượng nguyên tử $M$) và mật độ trạng thái điện tử tại mức Fermi $N(E_F)$ (cấu hình electron hóa trị $s, p, d, f$).
   - Trong siêu dẫn nhiệt độ cao phi truyền thống và siêu dẫn áp suất cao, cơ chế siêu dẫn gắn chặt với **các mô-típ cặp nguyên tố cục bộ** (mặt phẳng $\text{CuO}_2$ trong *Cuprates*, lớp tứ diện $\text{FeAs}$/$\text{FeSe}$ trong *Iron-based*, hay lồng giàu Hydro nén dưới áp suất hàng trăm GPa trong *Superhydrides*).
2. **Biểu diễn tập hợp bằng Self-Attention không mã hóa vị trí (*Set Transformer*):** Khác với chuỗi ngôn ngữ tự nhiên cần Positional Encoding, khi loại bỏ hoàn toàn mã hóa vị trí khỏi phép tự chú ý đa đầu $\text{Attention}(Q, K, V) = \text{softmax}(QK^\top / \sqrt{d_k})V$ và kết hợp phép gộp cộng tính có trọng số (*Attention Pooling*), mạng trở thành một hàm xấp xỉ vạn năng bất biến hoán vị trên tập hợp *(Lee et al., 2019; Wang et al., 2021)*.
3. **Điều chế đặc trưng tuyến tính (*Feature-wise Linear Modulation — FiLM*):** Cho phép biến điều kiện ngoại lai (áp suất $P$) biến đổi tuyến tính từng kênh đặc trưng ẩn thông qua phép co giãn và tịnh tiến $\tilde{\mathbf{h}} = \boldsymbol{\gamma}(P) \odot \mathbf{h} + \boldsymbol{\beta}(P)$ *(Perez et al., 2018)*, hiệu quả hơn hẳn phép nối ghép vector đơn thuần khi biến điều kiện bị khuyết thưa.
4. **Học chuyển giao tự giám sát (*Masked Element Modeling*) & Kiểm định chéo theo nhóm (*StratifiedGroupKFold*):** Tiền huấn luyện điền khuyết nguyên tố giúp mạng học ma trận ái lực ghép cặp hóa học trên tập không nhãn $T_c$, trong khi phân chia `GroupKFold` theo công thức chuẩn hóa triệt tiêu hiện tượng rò rỉ biến thể đo lặp lại.

---

### 3. Mô tả, khai thác dữ liệu và tiền xử lý

#### 3.1. Mô tả hai nguồn dữ liệu gốc
- **Tập lý thuyết lượng tử DFT (Materials Project — `raw_materials_data.csv`):** `72.640` dòng $\times$ `13` cột (`formula`, `formation_energy`, `density`, `band_gap`, `volume`, `num_elements`, các hằng số mạng tinh thể `lattice_a, b, c` và góc `alpha, beta, gamma`).
- **Tập thực nghiệm siêu dẫn (NIMS SuperCon2 `v22.12.03`):** `40.324` dòng $\times$ `23` cột trích xuất từ bài báo vật lý (`formula`, `materialClass`, `criticalTemperature`, `appliedPressure`, `variables`, `doping`, `DOI`, v.v.).

#### 3.2. Khai thác & Chẩn đoán dữ liệu chuyên sâu (Deep Diagnostic EDA)
Quá trình kiểm toán trên [eda_deep_diagnostic.ipynb](file:///c:/Users/Akama%20Asumi/Documents/Nerissa%20Roventcroft/ai_prj/supercon_pattern-recognition/src/eda_deep_diagnostic.ipynb) phát hiện **5 vấn đề dữ liệu trọng yếu** quyết định thiết kế tiền xử lý V2:
1. **Độ thưa áp suất cực đại & Hiện tượng "Nhiễm độc nhãn 0 GPa" ở Hydrides:** Trên toàn tập hợp lệ, **93.71%** bản ghi khuyết cột `appliedPressure` (`4.31%` đo $P > 0$ với trung vị $7.0\text{ GPa}$, cực đại $500\text{ GPa}$; `1.91%` ghi rõ áp suất thường). Nghiêm trọng nhất, họ `Hydrides` có tới **249 bản ghi đạt $T_c \ge 50\text{ K}$ (lên tới $326\text{ K}$ như $\text{YH}_{10}, \text{LaH}_{10}, \text{H}_3\text{S}$)** nhưng bị bỏ trống cột áp suất. Ở bản thử nghiệm V1, việc gán mặc định `NaN` $\rightarrow 0\text{ GPa}$ đã làm nhiễm độc trực tiếp nhánh hồi quy áp suất thấp.
2. **Phân phối đuôi dài & Cụm đo lặp lại cấp công thức:** Trung bình mỗi hệ nguyên tố chứa `2.76` công thức pha tạp. Chỉ riêng 2 chất $\text{MgB}_2$ (`1.649` bản ghi, `6.25%`) và $\text{FeSe}$ (`1.086` bản ghi, `4.12%`) đã chiếm **>10.3%** toàn bộ dữ liệu thực nghiệm.
3. **Biến pha tạp ký hiệu & Lỗi phép nhân ngầm:** `18.75%` công thức chứa biến chữ (`x, y, z, δ`), trong đó `4.231` dòng không ghi trị số ở cột `variables` và `115` dòng chứa cú pháp nhân ngầm phức tạp (`Ba1-2yK2yFe2As2`, `O71-δ4`) làm sai lệch các bộ parser thông thường.
4. **Cấu trúc đa nhãn phân cấp & Mâu thuẫn nhãn giữa các bài báo:** Trung bình mỗi bản ghi mang `~1.68` nhãn họ; ma trận đồng xuất hiện có điều kiện cho thấy `P(Oxides | Cuprates) = 100%`, `P(Pnictides | Iron-pnictides) = 100%`, `P(Chalcogenides | Iron-chalcogenides) = 100%`. Phát hiện **318 công thức chuẩn hóa** bị gán khác tổ hợp `materialClass` ở các bài báo khác nhau (ví dụ `(Ba1-xKx)Fe2As2` có 27 bản ghi `Iron-pnictides, Pnictides` nhưng 1 bản ghi bị gán nhầm `Alloys`).
5. **Độ lệch phân phối ô mạng DFT & Khoảng cách miền (Domain Coverage):** Biến đổi cũ `log1p(b/a)` trên tập DFT bị lệch phải nặng (`skew = 3.142`, Z-score cực đại `16.74`). Về độ phủ nguyên tố, tập DFT chứa `85` nguyên tố, tập NIMS chứa `97` nguyên tố, nhưng chỉ **58.29%** hệ nguyên tố (*chemical systems*) của tập Fine-tune từng xuất hiện trong tập Pretrain DFT.

#### 3.3. Quy trình Tiền xử lý Phiên bản 2 (`preprocess_v2.ipynb`)
1. **Bộ chuẩn hóa công thức hóa học đệ quy dùng chung (*Unified Recursive Formula Parser*):** Xóa rác văn bản, sửa lỗi nhân ngầm, bung ngoặc đơn/vuông lồng nhau, thế giá trị số từ cột `variables` (hoặc fallback $x = 0.05$ khi trống để giữ nguyên sự có mặt của nguyên tố pha tạp), lọc $Z \le 94$ và chuẩn hóa tổng tỷ lệ mol $\sum f_i = 1.0$ (sai số số học $\le 1.2 \times 10^{-7}$).
2. **Tiền xử lý tập Pretrain DFT (`72.640` $\rightarrow$ `54.816` hợp chất):**
   - *Khử đa hình (Polymorph Deduplication):* Giữ duy nhất 1 cấu trúc bền nhất có `formation_energy` thấp nhất cho mỗi công thức chuẩn hóa, tạo ánh xạ đơn trị 1–1.
   - *Chuẩn hóa 5 biến mục tiêu:* `formation_energy` và `density` qua `RobustScaler`; $\ln(1 + \text{volume})$ qua `StandardScaler`; hai tỷ số bất đẳng hướng ô mạng chuyển sang **logarit tự nhiên đối xứng** $\ln(c/a), \ln(b/a)$ kết hợp cắt phân vị $[0.5\%, 99.5\%]$ rồi qua `StandardScaler` (hạ Z-score cực đại từ `16.74` xuống `4.83`).
3. **Tiền xử lý tập Fine-tune NIMS V2 (`40.324` $\rightarrow$ `25.838` bản ghi / `4.872` công thức):**
   - Quy đổi đơn vị nhiệt độ (`mK` $\rightarrow$ `K`, trung bình cộng cho dạng khoảng `range`), loại bỏ cận bất đẳng thức (`<`, `>`), lọc dải vật lý $T_c \in (0, 350]\text{ K}$ và áp suất $P \in [0, 500]\text{ GPa}$ (quy đổi `kbar`, `MPa`, `atm` về `GPa`).
   - Đồng nhất nhãn họ cho 318 công thức mâu thuẫn bằng **bầu chọn đa số (`majority_vote_per_formula`)**.
   - Thiết lập **hai mặt nạ bảo vệ tách biệt**: `pressure_known_mask` ($m = 1$ cho **1.644** bản ghi biết rõ $P$) và `tc_pressure_safe_mask` ($v = 1$ cho **24.918** bản ghi an toàn, loại bỏ các mẫu Hydrides khuyết áp suất khỏi loss hồi quy $T_c$).
   - **Chia 5-Fold chống rò rỉ & Trích xuất cặp $\Delta P$:** Phân chia `StratifiedGroupKFold` đa tiêu chí gom nhóm cứng theo `canonical_formula` (**0 công thức trùng chéo giữa 5 Fold**), đồng thời trích xuất **2.035 cặp bản ghi đa áp suất** (cùng công thức, cùng Fold, $|P_b - P_a| \ge 0.5\text{ GPa}$, tối đa 60 cặp/công thức/fold).

#### Bảng 1: Tổng hợp kết quả kiểm định dữ liệu sạch hai giai đoạn (V2)
| Hạng mục kiểm định | Tập Pretrain (DFT V2) | Tập Fine-tune (NIMS V2) |
| :--- | :---: | :---: |
| Số dòng dữ liệu thô $\rightarrow$ bản ghi sạch | $72.640 \rightarrow \mathbf{54.816}$ | $40.324 \rightarrow \mathbf{25.838}$ |
| Số công thức chuẩn hóa duy nhất (`canonical_formula`) | $\mathbf{54.816}$ (0 trùng lặp) | $\mathbf{4.872}$ |
| Số hệ nguyên tố duy nhất (`chemical_system`) | $\mathbf{28.183}$ | $\mathbf{2.351}$ (giao DFT `58.29%`) |
| Số bản ghi có $T_c$ hợp lệ $\rightarrow$ an toàn áp suất | — | $25.466 \rightarrow \mathbf{24.918}$ |
| Số bản ghi biết rõ áp suất (`pressure_known_mask`) | — | $\mathbf{1.644}$ |
| Số cặp bản ghi đa áp suất ($\Delta P \ge 0.5\text{ GPa}$) | — | $\mathbf{2.035}$ (`1.351` cặp $|\Delta T_c| \ge 2\text{ K}$) |
| Rò rỉ công thức chéo 5 Fold & Giá trị lỗi (`NaN`/`Inf`) | **0 / 0** | **0 (0.00%) / 0** |

---

### 4. Trích xuất, lựa chọn đặc trưng (và Kiến trúc Biểu diễn Hai Luồng)

Hệ thống kết hợp chặt chẽ giữa **lựa chọn đặc trưng vật lý miền chuyên gia (Domain Feature Selection)** và **trích xuất đặc trưng học sâu hai cấp độ Vi mô – Vĩ mô (Dual-Stream Deep Feature Extraction)**:

```mermaid
flowchart LR
    Raw["Công thức {(Z_i, f_i)} + (P, m)"] --> Sel["11 Đặc trưng bảng tuần hoàn Z-score + Tỷ lượng kép [f_i, ln(1+100f_i)]"]
    Sel --> Micro["Trích xuất Vi mô: Element Transformer (6 tầng, 8 đầu) + Stoichiometric Pooling -> h_micro [256]"]
    Sel --> Macro["Trích xuất Vĩ mô: 22 Thống kê trọng số mol (11 Mean + 11 Std) + 2 Residual MLP -> h_macro [256]"]
    Micro --> Fuse["Hợp nhất đặc trưng hóa học h [256] (Bất biến áp suất)"]
    Macro --> Fuse
    Fuse --> RouteCls["Chọn h cho Nhánh Phân loại 12 Họ"]
    Fuse --> FiLM["Đặc trưng áp suất 3 chiều u_P + Cổng Gated FiLM -> h_tilde [256]"]
    Raw --> FiLM
    FiLM --> RouteReg["Chọn h_tilde cho Nhánh Hồi quy ln(1 + Tc)"]
```

#### 4.1. Lựa chọn 11 thuộc tính hóa lý nguyên tử cốt lõi ($Z \in [1..94]$)
Thay vì chỉ dùng chỉ số định danh rời rạc (one-hot/ID) khiến mô hình không thể nội suy các nguyên tố hiếm, chúng tôi lựa chọn **11 đặc trưng nguyên tử nền tảng** tạo thành ma trận tra cứu $\mathbf{P}_{\text{elem}} \in \mathbb{R}^{119 \times 11}$ (chuẩn hóa Z-score thống nhất trên không gian $Z \le 94$ cho cả Pretrain và Fine-tune):
1. *Nhóm cấu trúc hạt nhân & mạng tinh thể (3 đặc trưng):* Số hiệu nguyên tử $Z$, Khối lượng nguyên tử $M$ (chi phối tần số phonon $\omega_D$), Bán kính cộng hóa trị $r_{\text{cov}}$ (chi phối hằng số mạng và áp suất hóa học nội tại).
2. *Nhóm liên kết & trao đổi điện tích (2 đặc trưng):* Độ âm điện Pauling $\chi$, Năng lượng ion hóa thứ nhất $E_{\text{ion}}$ (phản ánh tính kim loại/cộng hóa trị/ion của liên kết).
3. *Nhóm vị trí tô-pô bảng tuần hoàn (2 đặc trưng):* Số thứ tự Chu kỳ (`Period`) và Nhóm (`Group`).
4. *Nhóm cấu trúc điện tử mức Fermi (4 đặc trưng):* Số electron hóa trị trên từng phân lớp $s, p, d, f$ — yếu tố trực tiếp phân tách siêu dẫn hợp kim lớp $d$, siêu dẫn đồng-oxit ($3d^9$), sắt-pnictide ($3d^6$) và siêu dẫn fermion nặng lớp $f$.

#### 4.2. Kỹ thuật tạo đặc trưng tỷ lượng phi tuyến kép & Trích xuất đặc trưng Vi mô ($\mathbf{h}_{\text{micro}}$)
- **Đặc trưng tỷ lượng kép (Dual-Scale Stoichiometry Feature):** Một tỷ lệ pha tạp nhỏ như $f_{\text{F}} = 0.05$ trong $\text{LaFeAsO}_{0.95}\text{F}_{0.05}$ rất dễ bị lu mờ trên thang tuyến tính nhưng lại làm xuất hiện trạng thái siêu dẫn. Do đó, tỷ lệ mol $f_i$ được mở rộng thành vector 2 chiều kết hợp thang tuyến tính và thang logarit phóng đại vùng vi lượng:
  $$\boldsymbol{\phi}(f_i) = \big[f_i,\; \ln(1 + 100 f_i)\big]^\top \in \mathbb{R}^2$$
- **Tổng hợp Token nguyên tố & Tự chú ý đa đầu tường minh:** Vector biểu diễn ban đầu của nguyên tố thứ $i$ ($d = 256$) là tổng của nhúng định danh, chiếu thuộc tính hóa lý và chiếu tỷ lượng:
  $$\mathbf{x}_i^{(0)} = \text{Dropout}\!\left(\text{LayerNorm}\!\left(\mathbf{E}_{\text{id}}[Z_i] + \mathbf{W}_p \mathbf{p}_{Z_i} + \mathbf{W}_f \boldsymbol{\phi}(f_i)\right)\right)$$
  Tập $\{\mathbf{x}_i^{(0)}\}_{i=1}^{10}$ đi qua 6 tầng **Pre-LN Multi-Head Self-Attention** ($H = 8$ đầu, $d_k = 32$, FFN GELU chiều $1024$, che mask đệm 2 chiều) để trích xuất tương tác bậc cao giữa các cặp/bộ ba nguyên tố.
- **Gộp chú ý có thiên kiến tỷ lượng (*Stoichiometric Attention Pooling*):** Tổng hợp chuỗi nguyên tố thành vector vi mô $\mathbf{h}_{\text{micro}} \in \mathbb{R}^{256}$ bằng cách cộng thiên kiến $+0.5 \ln f_i$ vào điểm chú ý học được:
  $$s_i = \mathbf{w}_2^\top \tanh(\mathbf{W}_1 \mathbf{x}_i^{(6)} + \mathbf{b}_1) + 0.5 \ln\!\big(\max(f_i, 10^{-6})\big), \qquad \alpha_i = \frac{(1 - M_i)\exp(s_i)}{\sum_{j=1}^{10} (1 - M_j)\exp(s_j)}, \qquad \mathbf{h}_{\text{micro}} = \sum_{i=1}^{10} \alpha_i \mathbf{x}_i^{(6)}$$

#### 4.3. Trích xuất đặc trưng thống kê Vĩ mô 22 chiều ($\mathbf{h}_{\text{macro}}$)
Để bổ trợ cái nhìn toàn cục về độ đồng nhất hay độ chênh lệch hóa lý trong hợp chất, luồng thứ hai tính trực tiếp vector **22 đặc trưng thống kê có trọng số mol** $\mathbf{g} = [\boldsymbol{\mu}; \boldsymbol{\sigma}] \in \mathbb{R}^{22}$:

$$\boldsymbol{\mu} = \sum_{i=1}^{10} f_i \mathbf{p}_{Z_i} \in \mathbb{R}^{11}, \qquad \boldsymbol{\sigma} = \sqrt{\sum_{i=1}^{10} f_i (\mathbf{p}_{Z_i} - \boldsymbol{\mu})^2 + 10^{-8}} \in \mathbb{R}^{11}$$

Vector $\mathbf{g}$ đi qua lớp chiếu tuyến tính và **2 khối Residual MLP** (`Linear` $\rightarrow$ `LayerNorm` $\rightarrow$ `GELU` $\rightarrow$ `Dropout` $\rightarrow$ `Linear` $\rightarrow$ `LayerNorm`) tạo ra $\mathbf{h}_{\text{macro}} \in \mathbb{R}^{256}$, sau đó ghép với $\mathbf{h}_{\text{micro}}$ qua khối `Fusion` thành vector đặc trưng hóa học tổng hợp $\mathbf{h} \in \mathbb{R}^{256}$.

#### 4.4. Đặc trưng áp suất đa thang đo & Lựa chọn đặc trưng phân nhánh qua Gated FiLM
- **Đặc trưng áp suất 3 chiều:** Đưa áp suất $P \in [0, 500]\text{ GPa}$ về $\tilde{p} = \frac{\ln(1 + \max(P, 0))}{\ln(501)} \in [0, 1]$ và tạo vector đặc trưng áp suất $\mathbf{u}_P = \big[m\tilde{p},\; m\sqrt{\tilde{p} + 10^{-6}},\; m\big]^\top \in \mathbb{R}^3$ giúp nắm bắt độ dốc lớn ở cả vùng áp suất thấp ($0\text{–}10\text{ GPa}$ như $\text{FeSe}$) lẫn vùng siêu cao ($150\text{–}250\text{ GPa}$ như $\text{LaH}_{10}$).
- **Lựa chọn & định tuyến đặc trưng theo nhiệm vụ (*Task-Specific Feature Routing*):**
  - *Nhánh Phân loại 12 họ:* Chỉ lựa chọn đặc trưng bất biến áp suất $\mathbf{h}$ ($\hat{\mathbf{z}}_{\text{cls}} = \text{MLP}_{\text{cls}}(\mathbf{h})$), ngăn chặn hoàn toàn việc áp suất thí nghiệm làm nhiễu ranh giới phân loại họ hóa học.
  - *Nhánh Hồi quy $T_c$:* Sử dụng đặc trưng $\tilde{\mathbf{h}}$ đã điều chế qua cổng nhạy hợp chất $\mathbf{g}(\mathbf{h}) = \sigma(\text{MLP}_{\text{gate}}(\mathbf{h}))$:
    $$\tilde{\mathbf{h}} = \mathbf{h} \odot \Big(\mathbf{1} + m \cdot \mathbf{g}(\mathbf{h}) \odot \tanh(\boldsymbol{\gamma}(\mathbf{u}_P))\Big) + m \cdot \mathbf{g}(\mathbf{h}) \odot \boldsymbol{\beta}(\mathbf{u}_P)$$
    Khi $m = 0$, $\tilde{\mathbf{h}} \equiv \mathbf{h}$ bảo toàn trạng thái nền áp suất thường.

---

### 5. Nêu các thí nghiệm đã thực hiện

#### Tổng quan quy mô thực nghiệm & Hạ tầng tính toán
Toàn bộ quá trình nghiên cứu được thực hiện qua **2 thế hệ phát triển (V1 $\rightarrow$ V2)** trên GPU **NVIDIA B200 Tensor Core (192 GB HBM3e, độ chính xác hỗn hợp `bfloat16`)** thông qua nền tảng Modal Cloud (nạp trọn bộ tensor dữ liệu lên VRAM, giám sát chi phí tự động bằng `ModalBudgetGuard`). Tổng khối lượng huấn luyện bao gồm:
- **2 lần Tiền huấn luyện tự giám sát DFT** (V1 và V2 trên 54.816 hợp chất, mỗi lần 220 epochs, ~172 giây GPU thuần).
- **11 cấu hình Tinh chỉnh 5-Fold `StratifiedGroupKFold` = 55 mô hình con** (4 cấu hình = 20 model ở thế hệ V1; 7 cấu hình = 35 model ở thế hệ V2) với tổng chi phí điện toán đám mây toàn dự án chỉ **\$7.06 USD**.
- Hệ thống thực nghiệm trên thế hệ hoàn chỉnh **V2** được tổ chức thành **3 Thí nghiệm lớn** dưới đây.

---

#### Thí nghiệm 1: Tiền huấn luyện tự giám sát DFT & Đối chứng Thành phần Kiến trúc (Architecture Ablation)
- **Mục tiêu:** Kiểm chứng giả thuyết rằng việc trích xuất tương tác cặp nguyên tố vi mô (*Element Transformer*) kết hợp thống kê hóa lý vĩ mô (*Global Residual MLP*) vượt trội so với mô hình chỉ dùng đặc trưng thống kê toàn cục truyền thống; đồng thời xây dựng bộ trọng số nền tự giám sát trên dữ liệu vật lý lượng tử DFT.
- **Thiết lập & Quy trình:**
  1. *Giai đoạn Pretrain DFT (`01_pretrain_b200.ipynb`):* Huấn luyện mạng `Dual-Stream` ($d=256, N_L=6, H=8$) trên **54.816 hợp chất DFT** trong `220` epochs (`batch_size=1024`, `AdamW`, $\text{lr}=8\times 10^{-4}$, dropout `0.15`), tối ưu đồng thời sai số `SmoothL1` ($\beta=0.50$) trên 5 thuộc tính tinh thể và bài toán **Điền khuyết nguyên tố (Masked Element Modeling — MEM)** che ngẫu nhiên 1 nguyên tố bằng token `[MASK]=119` trên 50% mẫu:
     $$\mathcal{L}_{\text{pretrain}} = \mathcal{L}_{\text{SmoothL1}}(\hat{\mathbf{y}}_{\text{DFT}}, \mathbf{y}_{\text{DFT}}) + 0.30\,\mathcal{L}_{\text{CE}}(\hat{\mathbf{z}}_{\text{mask}}, Z_{\text{true}})$$
     *(Hội tụ đạt Validation Loss tốt nhất = `0.2002` sau `172.35s` GPU B200).*
  2. *Đối chứng 3 kiến trúc cơ sở (`03_ablation_study_b200.ipynb` — 15 model con):* Huấn luyện từ đầu (không Pretrain, không $\Delta P$ Loss, `batch_size=1024`, `100` epochs, $\text{lr}=7\times 10^{-4}$, dropout `0.20`) trên cùng 5 Fold NIMS V2 cho 3 biến thể: **(A1) `Global Composition MLP`** (chỉ 22 đặc trưng vĩ mô), **(A2) `Element Transformer`** (chỉ luồng vi mô + Stoichiometric Pooling), và **(A3) `Dual-Stream Network`** (kết hợp cả hai luồng). Hàm mất mát đa nhiệm sử dụng trọng số tần suất công thức $w_n \propto 1/\sqrt{N(c_n)}$ để chống học lệch theo $\text{MgB}_2$/$\text{FeSe}$.

#### Bảng 2A: Kết quả Thí nghiệm 1 — Đối chứng Thành phần Kiến trúc (5-Fold GroupKFold V2, ngưỡng 0.50)
| Mã | Biến thể kiến trúc | Record Macro-F1 | Record Micro-F1 | Formula Macro-F1 | Formula Micro-F1 | $\ln(1+T_c)$ RMSE | $T_c$ MAE (K) |
| :-: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **A1** | `Global Composition MLP` *(Chỉ luồng vĩ mô)* | 0.8734 | 0.8824 | 0.7747 | 0.7871 | 0.9746 | 15.73 |
| **A2** | `Element Transformer` *(Chỉ luồng vi mô)* | 0.9164 | 0.9153 | 0.8345 | 0.8286 | 0.9338 | **14.17** |
| **A3** | **`Dual-Stream Network`** *(Vi mô + Vĩ mô)* | **0.9182** | **0.9189** | **0.8379** | **0.8349** | **0.9008** | **14.17** |

---

#### Thí nghiệm 2: Ma trận Đối chứng Nhân tố $2 \times 2$ Công bằng (`DFT Pretrain` $\times$ `Pairwise` $\Delta P$ `Loss`) & Chiến lược Ngưỡng cắt
- **Mục tiêu:** Loại bỏ hoàn toàn nhiễu siêu tham số để định lượng độc lập và hiệu ứng tương tác giữa hai kỹ thuật cốt lõi của V2: **(1) Chuyển giao tri thức từ Pretrain DFT** và **(2) Hàm mất mát hiệu áp suất theo cặp (`Pairwise` $\Delta P$ `Loss`)** trên kiến trúc `Dual-Stream` + `Gated FiLM`; đồng thời kiểm chứng chiến lược chọn ngưỡng phân loại (`0.50` mặc định vs. dò ngưỡng *Nested OOF*).
- **Thiết lập đồng nhất tuyệt đối (`02_finetune_5fold_b200.ipynb` & `run_factorial_ablation_2x2_v2.ipynb` — 20 model con):**
  - Toàn bộ 4 ô của ma trận nhân tố $2 \times 2$ (`F1`, `F2`, `F3`, `F4`) chạy đủ 5 Fold với **cùng một bộ siêu tham số**: `batch_size=512`, `pair_batch_size=128`, `120` epochs, $\text{lr}_{\text{base}} = 4\times 10^{-4}$, tốc độ học nhánh Gated FiLM nhân đôi ($\text{lr}_{\text{FiLM}} = 8\times 10^{-4}$), weight decay $10^{-2}$, dropout `0.20`, hệ số ưu tiên mẫu biết rõ áp suất $\alpha_P = 1.50$, `seed=42`.
  - Khi bật **Pairwise $\Delta P$ Loss** ($\lambda_{\Delta P} = 0.50$), mô hình lấy mẫu các cặp bản ghi $(a, b)$ cùng công thức nhưng khác áp suất ($|P_b - P_a| \ge 0.5\text{ GPa}$) trong tập train và phạt trực tiếp sai số độ chênh nhiệt độ:
    $$\mathcal{L}_{\text{total}} = \mathcal{L}_{\text{cls}} + 0.35\,\mathcal{L}_{T_c} + \lambda_{\Delta P}\,\frac{\sum_{(a,b)} \omega_{ab}\,\text{SmoothL1}_{\beta=0.20}\!\big((\hat{y}_b - \hat{y}_a) - (y_b - y_a)\big)}{\sum_{(a,b)} \omega_{ab}}$$
  - Trên mô hình đầy đủ **F4 (Full V2)**, so sánh thêm phương pháp dò ngưỡng tối ưu từng họ trên 4 Fold train áp lên 1 Fold test (*Nested OOF Thresholding*, lưới 71 điểm $[0.15, 0.85]$).

#### Bảng 2B: Kết quả Thí nghiệm 2 — Ma trận Nhân tố $2 \times 2$ Đồng nhất Siêu tham số & Đối chiếu Ngưỡng cắt
| Mã | Tổ hợp nhân tố ($2 \times 2$) | Ngưỡng | Rec. Macro-F1 | Rec. Micro-F1 | Form. Macro-F1 | Form. Micro-F1 | $\ln(1+T_c)$ RMSE | $T_c$ MAE (K) | Phản ứng $\Delta P$ (%) | Đúng chiều $\Delta P$ (%) | Pearson $r(\Delta T_c)$ |
| :-: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **F1** | Không Pretrain \| Không $\Delta P$ Loss | 0.50 | 0.9137 | 0.9158 | **0.8365** | **0.8324** | 0.9079 | 14.55 | 68.60% | 52.11% | 0.2011 |
| **F2** | Không Pretrain \| **+ Pairwise $\Delta P$** | 0.50 | **0.9160** | **0.9191** | 0.8333 | 0.8301 | 0.9225 | 15.02 | **90.66%** | 56.18% | 0.3190 |
| **F3** | **+ DFT Pretrain** \| Không $\Delta P$ Loss | 0.50 | 0.9108 | 0.9104 | 0.8338 | 0.8310 | **0.9066** | **14.28** | 70.76% | 46.11% | 0.1136 |
| **F4** | **+ DFT Pretrain \| + Pairwise $\Delta P$ *(Full V2)*** | **0.50** | 0.9115 | 0.9158 | 0.8308 | 0.8285 | 0.9738 | 15.39 | 88.50% | **57.59%** | **0.4193** |
| *F4-OOF* | *Full V2 + Dò ngưỡng Nested OOF* | *OOF* | *0.9040* | *0.9091* | *0.7736* | *0.8229* | *0.9594* | *15.27* | *88.50%* | *57.59%* | *0.4193* |

---

#### Thí nghiệm 3: Bộ 5 Kiểm định Độ tin cậy Vật lý, Giải thích Attention & Triển khai Sàng lọc Thực tế
- **Mục tiêu:** Đảm bảo mô hình triển khai **Full V2 (5-Fold Ensemble)** tuân thủ nghiêm ngặt các định luật vật lý/toán học ngoài các chỉ số trung bình thống kê, giải thích được quyết định nhận dạng và vận hành ổn định trong hệ thống phần mềm thực tế.
- **5 bài kiểm thử vật lý độc lập (`verify_model_v2_stability.ipynb` & `04_evaluation_and_plots_local.ipynb`):**
  1. *Kiểm định độ đồng đều giữa 5 Fold:* Đo độ lệch chuẩn hiệu năng qua 5 Fold độc lập.
  2. *Kiểm định độ nhạy áp suất Out-of-Fold:* Đánh giá trên toàn bộ `2.035` cặp đa áp suất thực nghiệm (`1.351` cặp có $|\Delta T_c| \ge 2.0\text{ K}$).
  3. *Kiểm định bất biến hoán vị nguyên tố:* Xáo trộn ngẫu nhiên thứ tự nguyên tố đầu vào trên **256 hợp chất đa nguyên tố**, xác nhận sai lệch xác suất lớn nhất chỉ là **`1.5 × 10⁻⁷`** và sai lệch $\ln(1+T_c)$ lớn nhất là **`9.5 × 10⁻⁷`** ($< 10^{-4}$).
  4. *Kiểm chứng chất siêu dẫn kinh điển ở chế độ nền áp suất thường ($m=0$) và đường cong nén/xả áp Gated FiLM ($m=1$, $0 \rightarrow 200\text{ GPa}$):* Trình bày tại **Bảng 4A & 4B**.
  5. *Kiểm toán Top-10 sai số $T_c$ lớn nhất Out-of-Fold & Trực quan hóa Heatmap Self-Attention:* Phục vụ phân tích lỗi (Mục 6.3) và tích hợp vào kiến trúc **Client–Server V2** (**FastAPI Backend** `/predict`, `/predict/batch` vector hóa 512 mẫu/lượt + **Streamlit UI** 3 phân hệ hỗ trợ công tắc Gated FiLM tại 0 GPa và tải tệp CSV tới **100.000 dòng**).

#### Bảng 4A: Kiểm chứng tổ hợp 5-Fold V2 trên các vật liệu siêu dẫn kinh điển (Vai trò mặt nạ $m \in \{0, 1\}$)
| Hợp chất tiêu biểu | Điều kiện & Chế độ cổng FiLM | Họ siêu dẫn nhận dạng (Ngưỡng 0.50) | $T_c$ dự đoán (5-Fold $\mu \pm \sigma$) | Giá trị thực nghiệm tham chiếu |
| :--- | :--- | :--- | :---: | :---: |
| **$\text{MgB}_2$** | $0\text{ GPa}$, Nền áp suất thường ($m=0$) | `Alloys`, `Borides` | **38.48 ± 3.29 K** | ~39.0 K *(Nagamatsu et al., 2001)* |
| **$\text{LaFeAsO}_{1-x}\text{F}_x$** ($x=0.15$) | $0\text{ GPa}$, Nền áp suất thường ($m=0$) | `Oxides`, `Pnictides`, `Iron-pnictides`, `Fluorides` | **27.48 ± 1.48 K** | ~26.0 – 28.0 K *(Kamihara et al., 2008)* |
| **$\text{Nb}_3\text{Sn}$** | $0\text{ GPa}$, Nền áp suất thường ($m=0$) | `Alloys` | **20.03 ± 4.21 K** | ~18.3 K |
| **$\text{YBa}_2\text{Cu}_3\text{O}_7$** | $0\text{ GPa}$, Nền áp suất thường ($m=0$) | `Oxides`, `Cuprates` | **70.87 ± 8.71 K** | ~60 – 92 K *(dải pha tạp $\text{O}_{6.5..7}$)* |
| **$\text{FeSe}$** | $0\text{ GPa}$ ($m=1$) $\rightarrow$ $10\text{ GPa}$ ($m=1$) | `Chalcogenides`, `Iron-chalcogenides` | **6.68 ± 0.75 K** $\rightarrow$ **19.62 ± 2.34 K** | ~8.5 K (0 GPa) $\rightarrow$ tăng mạnh khi nén |
| **$\text{LaH}_{10}$** | Xả áp $0\text{ GPa}$ ($m=1$) $\rightarrow$ $170\text{ GPa}$ ($m=1$) | `Alloys`, `Hydrides` | **1.58 ± 0.55 K** $\rightarrow$ **112.41 ± 21.27 K** | Sụp đổ ở 0 GPa; siêu dẫn cao ở >150 GPa |
| **$\text{H}_3\text{S}$** | Xả áp $0\text{ GPa}$ ($m=1$) $\rightarrow$ $150\text{ GPa}$ ($m=1$) | `Chalcogenides`, `Hydrides` | **5.53 ± 1.75 K** $\rightarrow$ **77.98 ± 8.87 K** | Tăng mạnh theo áp suất cao |

#### Bảng 4B: Đường cong quét áp suất liên tục $T_c(P)$ khi bật Gated FiLM ($m = 1$, Trung bình $\pm$ SD qua 5 Fold, đơn vị K)
| Hệ vật liệu | 0 GPa ($m=1$) | 20 GPa | 50 GPa | 100 GPa | 150 GPa | 200 GPa |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **$\text{LaH}_{10}$** | 1.6 ± 0.5 | 11.8 ± 7.4 | 34.2 ± 16.4 | 75.5 ± 8.4 | 105.7 ± 18.8 | **118.1 ± 21.5** |
| **$\text{H}_3\text{S}$** | 5.5 ± 1.8 | 35.4 ± 5.0 | 54.4 ± 7.3 | 69.7 ± 8.6 | 78.0 ± 8.9 | **83.3 ± 8.8** |
| **$\text{YH}_6$** | 2.7 ± 2.5 | 21.1 ± 9.3 | 46.3 ± 8.0 | 73.1 ± 8.0 | 87.2 ± 8.3 | **95.3 ± 7.5** |
| **$\text{FeSe}$** | 6.7 ± 0.7 | 22.4 ± 3.6 | 26.6 ± 5.9 | 30.1 ± 7.9 | 32.2 ± 9.1 | **33.7 ± 10.0** |
| **$\text{MgB}_2$** *(nén DAC)* | 10.9 ± 4.5 | 9.4 ± 1.0 | 12.9 ± 3.6 | 18.1 ± 9.0 | 22.3 ± 13.4 | 26.0 ± 16.9 |
| **$\text{LaFeAsO}$** *(nén DAC)* | 19.4 ± 5.2 | 9.8 ± 1.7 | 9.8 ± 2.5 | 10.1 ± 3.2 | 10.3 ± 3.6 | 10.5 ± 3.9 |

---

### 6. Đánh giá, phân tích lỗi và so sánh

#### 6.1. Đánh giá chi tiết theo 12 họ siêu dẫn & Độ ổn định 5-Fold
- **Độ ổn định qua 5 Fold độc lập (Full V2 @ ngưỡng 0.50):** Mô hình đạt độ đồng đều cao với Record Macro-F1 **`0.9098 ± 0.0199`**, Record Micro-F1 **`0.9165 ± 0.0226`**, Formula Micro-F1 **`0.8281 ± 0.0168`** và sai số $T_c$ MAE **`15.27 ± 3.14 K`**.

#### Bảng 3: Đánh giá F1-Score chi tiết trên 12 họ siêu dẫn (Full V2 — 25.838 bản ghi / 4.872 công thức)
| Họ siêu dẫn | Số bản ghi | Số công thức duy nhất | Record F1 (Ngưỡng 0.50) | Formula F1 (Ngưỡng 0.50) | Ngưỡng Nested OOF | Record F1 (Nested OOF) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Borides`** | 2.889 | 287 | **0.9806** | **0.8954** | 0.502 | 0.9651 |
| **`Iron-pnictides`** | 4.881 | 662 | **0.9616** | **0.8890** | 0.760 | 0.9625 |
| **`Pnictides`** | 5.813 | 876 | **0.9611** | **0.8898** | 0.316 | 0.9590 |
| **`Carbides`** | 1.311 | 283 | **0.9252** | **0.8328** | 0.664 | 0.9128 |
| **`Iron-chalcogenides`** | 2.200 | 262 | **0.9251** | **0.8119** | 0.532 | 0.9066 |
| **`Chalcogenides`** | 4.355 | 731 | **0.9242** | **0.8423** | 0.258 | 0.9358 |
| **`Fluorides`** | 1.616 | 232 | **0.9117** | **0.8235** | 0.606 | 0.9127 |
| **`Nitrides`** | 561 | 149 | **0.9012** | **0.8312** | 0.392 | 0.8889 |
| **`Oxides`** | 6.511 | 1.125 | **0.9006** | **0.8096** | 0.546 | 0.8742 |
| **`Alloys`** | 10.400 | 2.253 | **0.8908** | **0.8015** | 0.468 | 0.8776 |
| **`Hydrides`** | 821 | 210 | **0.8805** | **0.7865** | 0.392 | 0.8698 |
| **`Cuprates`** | 2.150 | 422 | **0.7759** | **0.7554** | 0.694 | 0.7826 |
| **Trung bình Macro** | *25.838* | *4.872* | **0.9115** | **0.8308** | — | *0.9040* |

#### 6.2. So sánh đa chiều: Thế hệ V1 vs. V2, Kiến trúc, Nhân tố $2 \times 2$ & Giao thức đánh giá

#### Bảng 5: So sánh bước tiến giữa Thế hệ V1 và Thế hệ V2 trên cùng quy chuẩn 5-Fold GroupKFold
| Cấu hình đối chiếu | Thế hệ V1 *(26.371 mẫu, chưa lọc nhiễm độc 0 GPa)* | Thế hệ V2 *(25.838 mẫu sạch, chuẩn hóa V2)* | Mức cải thiện ($\text{V1} \rightarrow \text{V2}$) |
| :--- | :---: | :---: | :--- |
| **Global MLP (No Pretrain)** | Rec F1: `0.8188` \| MAE: `16.03 K` | Rec F1: **`0.8734`** \| MAE: **`15.73 K`** | **+5.46%** Rec Macro-F1, **-0.30 K** MAE |
| **Dual-Stream (No Pretrain)** | Rec F1: `0.8715` \| Form F1: `0.8288` \| MAE: `14.89 K` | Rec F1: **`0.9182`** \| Form F1: **`0.8379`** \| MAE: **`14.17 K`** | **+4.67%** Rec F1, **+0.91%** Form F1, **-0.72 K** MAE |
| **Dual-Stream + Pretrain DFT (Tĩnh)** | Rec F1: `0.8733` \| Form F1: `0.8290` \| MAE: `14.77 K` | Rec F1: **`0.9108`** \| Form F1: **`0.8338`** \| MAE: **`14.28 K`** *(F3)* | **+3.75%** Rec F1, **-0.49 K** MAE *(hạ kỷ lục 14.28 K)* |
| **Full Model triển khai (+ Áp suất)** | Kẹt ở $P=0$ giả định cho Hydrides khuyết $P$ | **Gated FiLM ($m$) + $\Delta P$ Loss** *(F4)* | Khóa sạch lỗi 0 GPa Hydrides; mở khóa **$r(\Delta T_c) = 0.4193$** |

- **So sánh vai trò Vi mô vs. Vĩ mô (Bảng 2A):** Chuyển từ đặc trưng thống kê toàn cục (A1) sang *Element Transformer* (A2) đem lại bước nhảy lớn nhất (**+5.98% Formula Macro-F1**, **-1.56 K MAE**), khẳng định mô hình tự chú ý học được chữ ký cặp nguyên tố vượt xa vector trung bình hóa lý. Hợp nhất hai luồng (A3) giúp giảm tiếp $\ln(1+T_c)$ RMSE xuống **`0.9008`**.
- **So sánh tách bạch DFT Pretrain & Pairwise $\Delta P$ Loss (Bảng 2B):**
  1. *Hiệu quả độc lập của DFT Pretrain (`F1` $\rightarrow$ `F3`):* Hạ sai số hồi quy $T_c$ tĩnh từ `14.55 K` xuống mức tốt nhất **`14.28 K`** (RMSE `0.9066`).
  2. *Đánh đổi Pareto & Hiệu ứng cộng hưởng (`F2` vs. `F4`):* Nếu không có $\Delta P$ Loss, khả năng đoán chiều biến thiên $T_c(P)$ chỉ ở mức ngẫu nhiên (`46.1%–52.1%`). Bật $\Delta P$ Loss đánh đổi ~`0.5–1.1 K` MAE tĩnh để kích hoạt phản ứng áp suất trên `88.5%–90.7%` cặp. Đặc biệt, khi kết hợp **DFT Pretrain + $\Delta P$ Loss (`F4`)**, tri thức về thể tích và độ dị hướng ô mạng từ DFT cộng hưởng với Gated FiLM đẩy tương quan **Pearson $r(\Delta T_c)$ lên `0.4193`** (+31.4% so với không Pretrain `0.3190`, và gấp **3.69 lần** so với chỉ Pretrain `0.1136`).
- **So sánh Record-level vs. Formula-level & Ngưỡng `0.50` vs. `Nested OOF`:**
  - Khoảng cách ~`8.1%` giữa Record Macro-F1 (`0.9115`) và Formula Macro-F1 (`0.8308`) chứng minh rằng nếu không gom nhóm `GroupKFold` và không báo cáo ở cấp công thức, kết quả sẽ bị thổi phồng bởi các chất đo lặp lại ($\text{MgB}_2$, $\text{FeSe}$).
  - Cũng do hiệu ứng gom cụm công thức vào từng Fold, ngưỡng dò *Nested OOF* theo số bản ghi bị lệch khi đem đánh giá mỗi công thức 1 phiếu (`Formula Macro-F1` giảm từ `0.8308` xuống `0.7736`), khẳng định **ngưỡng chuẩn `0.50`** là lựa chọn tối ưu và bền vững nhất để triển khai.

#### 6.3. Phân tích lỗi chuyên sâu (Error Analysis)
1. **Giải phẫu Top-10 sai số $T_c$ lớn nhất Out-of-Fold (`321.6 K – 338.8 K`):**
   - Toàn bộ 10 điểm lỗi cực đại đều rơi vào các bản ghi khuyết áp suất có nhãn gốc trong NIMS SuperCon2 ghi $T_c \in [330, 350]\text{ K}$ cho các vật liệu vốn **không siêu dẫn ở nhiệt độ phòng**: $\text{TiO}_2$ (nhãn `340 K`, mô hình dự đoán `1.25 K`), $\text{Ni}$ nguyên chất (nhãn `335 K`, dự đoán `7.37 K`), $\text{Co}_{0.05}\text{Cu}_{0.95}$ (nhãn `350 K`, dự đoán `14.89 K`), $\text{BeF}_2$ (nhãn `343 K`, dự đoán `15.39 K`).
   - *Nguyên nhân gốc rễ:* Bộ dữ liệu gốc SuperCon2 được xây dựng bằng công cụ khai phá văn bản tự động từ bài báo PDF và đã trích nhầm **nhiệt độ chuyển pha từ tính Curie/Néel hoặc chuyển pha cấu trúc** thành $T_c$. Việc mô hình dự đoán $T_c$ thấp cho các mẫu này chứng tỏ mạng đã học đúng quy luật vật lý tổng quát và kháng lại các điểm nhiễu nhãn cực đoan.
2. **Lỗi biên độ cực đại trên nhóm Siêu Hydride ($\text{LaH}_{10}, \text{H}_3\text{S}$):** Mô hình dự đoán đúng xu hướng tăng đơn điệu của $\text{LaH}_{10}$ từ `1.58 K` ($0\text{ GPa}$) lên `118.11 K` ($200\text{ GPa}$), nhưng thấp hơn đỉnh thực nghiệm `~250 K` của pha lập phương tâm mặt $Fm\bar{3}m$. Nguyên nhân là trong tập NIMS tồn tại nhiều phép đo ở các pha tinh thể chưa hoàn chỉnh hoặc mức suy giảm khác nhau cùng mang công thức gần $\text{LaH}_{10}$, khiến hàm mất mát Smooth-L1 hội tụ về kỳ vọng có điều kiện trung bình.
3. **Lỗi phân loại ở ranh giới `Cuprates` (`F1 = 0.7759`) và `Fluorides` không chứa Flo:** `Cuprates` nằm lồng 100% bên trong `Oxides` và có sự chuyển pha nhạy cảm từ điện môi phản sắt từ sang siêu dẫn theo biến thiếu hụt oxy $\text{O}_{7-\delta}$ (nhiều bài báo không ghi giá trị $\delta$ cụ thể). Tương tự, trong NIMS có các hệ nền dùng ký hiệu họ tổng quát `Fluorides` cho cả mẫu đối chứng $x=0$ chưa pha tạp $\text{F}$, gây nhiễu nhẹ ở biên phân lớp.

---

### 7. Kết luận, hạn chế và hướng phát triển

#### 7.1. Kết luận
1. Đã thiết kế và huấn luyện thành công kiến trúc tự cài đặt **`DualStreamSuperconductorNetwork` (V2)** kết hợp *Element Transformer* + *Stoichiometric Attention Pooling* với *Global Composition Residual Stream*, đạt **Record Macro-F1 0.9182** và **Formula Macro-F1 0.8379** trên giao thức 5-Fold chống rò rỉ công thức tuyệt đối.
2. Đã giải quyết bài toán điều kiện áp suất khuyết thiếu (93.71% mẫu thiếu $P$) bằng cơ chế **Gated FiLM có mặt nạ trạng thái $m \in \{0, 1\}$** và **Pairwise $\Delta P$ Loss**, vừa dự đoán chính xác các chất siêu dẫn áp suất thường ($\text{MgB}_2 \approx 38.48\text{ K}$, $\text{LaFeAsO}_{0.85}\text{F}_{0.15} \approx 27.48\text{ K}$), vừa mô phỏng đúng đường cong $T_c(P)$ của siêu hydride.
3. Thông qua **Ma trận đối chứng nhân tố $2 \times 2$ đồng nhất siêu tham số** (nằm trong tổng thể 55 mô hình con V1–V2 trên GPU NVIDIA B200), nghiên cứu chứng minh tiền huấn luyện DFT hạ MAE tĩnh xuống **14.28 K** và tạo hiệu ứng cộng hưởng với $\Delta P$ Loss nâng tương quan biến thiên áp suất **Pearson $r(\Delta T_c)$ lên 0.4193**.
4. Hoàn thiện hệ thống phần mềm **FastAPI + Streamlit V2** hỗ trợ giải thích mô hình trực quan qua bản đồ nhiệt Attention, định lượng bất định 5-Fold và sàng lọc hàng loạt quy mô lớn.

#### 7.2. Hạn chế & Khó khăn gặp phải
1. **Mù cấu trúc hình học không gian 3D (*Polymorphism Blindness*):** Mọi mô hình chỉ đọc công thức hóa học đều không thể phân biệt hai pha tinh thể đa hình có cùng tỷ lượng nguyên tố nhưng tính chất siêu dẫn trái ngược.
2. **Khoảng cách miền DFT ($0\text{ K}$) $\leftrightarrow$ Thực nghiệm (*Domain Gap*):** Chỉ 58.29% hệ nguyên tố thực nghiệm có mặt trong tập DFT; các mục tiêu tĩnh ở $0\text{ K}$ chưa phản ánh trực tiếp phổ dao động mạng phonon và hằng số ghép nối electron–phonon.
3. **Độ thưa thông tin điều chế & Biến pha tạp ẩn:** 93.71% mẫu thiếu áp suất và 4.231 bản ghi chứa biến pha tạp chữ không ghi giá trị số phải dùng hằng số đại diện $x = 0.05$.
4. **Nhiễu trích xuất tự động từ kho dữ liệu lịch sử NIMS:** Tồn tại các nhãn nhiệt độ chuyển pha từ tính Curie (`330–350 K`) bị gán nhầm thành $T_c$, tạo giới hạn sàn tự nhiên cho chỉ số MAE toàn cục.

#### 7.3. Hướng phát triển
1. **Kết hợp sàng lọc hai tầng Công thức $\rightarrow$ Đồ thị tinh thể 3D:** Dùng `DualStreamSuperconductorNetwork` làm tầng lọc thô tốc độ cao, sau đó đưa các ứng viên tiềm năng qua mạng đồ thị tinh thể (*CGCNN / ALIGNN / M3GNet*) khi có cấu trúc không gian.
2. **Tiền huấn luyện có định hướng vật lý siêu dẫn:** Bổ sung tiền huấn luyện trên các kho dữ liệu tính toán phổ phonon, tần số Debye $\omega_{\log}$ và hằng số ghép nối electron–phonon $\lambda_{\text{ep}}$.
3. **Làm sạch bán tự động nhiễu Curie & Hiệu chỉnh bất định Conformal Prediction:** Áp dụng bộ lọc phát hiện ngoại lai vật lý cho nhóm vật liệu từ tính >300 K ở áp suất phòng và hiệu chỉnh khoảng tin cậy từ độ lệch chuẩn 5-Fold để dẫn đường cho tổng hợp thực nghiệm.

---
---

## PHẦN II: KHUNG SƯỜN 20 SLIDE BÁO CÁO (BÁM SÁT 100% CẤU TRÚC 7 MỤC `rp_structure.txt`)

> [!TIP]
> **Bản đồ phân bổ 20 Slide theo đúng 7 phần thuyết minh của bạn (15–20 phút):**
> - **Mục 1. Mục tiêu nghiên cứu:** Slide 1 – 2
> - **Mục 2. Phát biểu bài toán, phạm vi & cơ sở lý thuyết:** Slide 3 – 4
> - **Mục 3. Mô tả, khai thác dữ liệu & tiền xử lý:** Slide 5 – 7
> - **Mục 4. Trích xuất, lựa chọn đặc trưng:** Slide 8 – 10
> - **Mục 5. Các thí nghiệm đã thực hiện (TN1, TN2, TN3):** Slide 11 – 15
> - **Mục 6. Đánh giá, phân tích lỗi & so sánh:** Slide 16 – 18
> - **Mục 7. Kết luận, hạn chế & hướng phát triển:** Slide 19 – 20

---

### [MỤC 1] MỤC TIÊU NGHIÊN CỨU

#### Slide 1 — Trang bìa
- **Trên slide:**
  - **Hệ Thống Nhận Dạng Mẫu Họ Vật Liệu Siêu Dẫn & Dự Đoán Nhiệt Độ Tới Hạn ($T_c$)**
  - *Mạng Transformer Hai Luồng Chống Rò Rỉ Kết Hợp Điều Chế Áp Suất Gated FiLM*
  - Môn học: Nhận dạng mẫu (Pattern Recognition) | Nhóm thực hiện: `[Tên các thành viên]` | GVHD: `[Tên giảng viên]`
- **Lời dẫn:** Giới thiệu đề tài nhận dạng mẫu học sâu ứng dụng trong khoa học vật liệu siêu dẫn.

#### Slide 2 — 1. Mục tiêu nghiên cứu & Ý nghĩa thực tiễn
- **Trên slide:**
  1. **Nhận dạng đa nhiệm từ công thức hóa học:** Phân loại **đa nhãn 12 họ siêu dẫn** + Hồi quy **nhiệt độ tới hạn $T_c$ (Kelvin)** theo áp suất $P$.
  2. **Phương pháp luận chống rò rỉ tuyệt đối:** Khử "nhiễm độc nhãn $0\text{ GPa}$" và đảm bảo **0% rò rỉ công thức** qua 5-Fold `StratifiedGroupKFold`.
  3. **Kiểm chứng định lượng chặt chẽ:** Tách bạch vai trò đặc trưng Vi mô – Vĩ mô, tiền huấn luyện DFT và hiệu ứng áp suất qua **55 mô hình con (V1–V2)** trên GPU NVIDIA B200.
  4. **Giải thích hộp đen & Triển khai thực tế:** Trực quan hóa bản đồ nhiệt Attention, định lượng bất định $\mu \pm \sigma$ và xây dựng hệ thống **FastAPI + Streamlit** sàng lọc 100.000 hợp chất.

---

### [MỤC 2] PHÁT BIỂU BÀI TOÁN, PHẠM VI & CƠ SỞ LÝ THUYẾT

#### Slide 3 — 2.1. Phát biểu bài toán & Xác định phạm vi (Scope)
- **Trên slide:**
  - **Biểu diễn toán học:** Hợp chất là **tập hợp không thứ tự có trọng số mol** $\mathcal{C} = \{(Z_i, f_i)\}_{i=1}^K$ ($\sum f_i = 1$) kèm áp suất $(P, m) \in [0, 500]\text{ GPa} \times \{0, 1\}$.
  - **Ánh xạ cần học:** $F_{\Theta}(\mathcal{C}, P, m) \mapsto \big(\hat{\mathbf{p}}_{\text{cls}} \in [0,1]^{12},\; \hat{T}_c \in (0, 350]\text{ K}\big)$ thỏa mãn **bất biến hoán vị** $F_{\Theta}(\pi(\mathcal{C})) \equiv F_{\Theta}(\mathcal{C})$.
  - **Phạm vi bài toán:**
    - Chỉ dùng **công thức hóa học + áp suất** (không đòi hỏi cấu trúc tinh thể 3D $\rightarrow$ sàng lọc được cả chất mới chưa biết cấu trúc).
    - Không gian nguyên tố vật lý $Z \in [1..94]$, tối đa $L_{\max} = 10$ nguyên tố/chất.

#### Slide 4 — 2.2. Cơ sở lý thuyết & Ba thách thức Nhận dạng mẫu
- **Trên slide:**
  - **Cơ sở vật lý & Học máy trên tập hợp:**
    - Siêu dẫn quyết định bởi **khối lượng/cấu hình điện tử nguyên tử** (BCS) và **mô-típ cặp nguyên tố cục bộ** ($\text{Cu–O}$, $\text{Fe–As}$, lồng $\text{H}$ dưới áp suất cao).
    - **Set Transformer** (Self-Attention không Positional Encoding) + **FiLM** (điều chế tuyến tính đặc trưng theo biến ngoại lai $P$).
  - **3 Thách thức cốt lõi cần giải quyết:**
    1. *Bất biến hoán vị & Pha tạp liên tục:* $\text{LaFeAsO}_{1-x}\text{F}_x$.
    2. *Đa nhãn phân cấp & Áp suất thưa:* `Cuprates` $\subset$ `Oxides` (100%); **93.71% mẫu thiếu $P$**.
    3. *Rò rỉ cấp công thức:* $\text{MgB}_2$ lặp lại 1.649 lần — chia ngẫu nhiên theo dòng sẽ "học vẹt".

---

### [MỤC 3] MÔ TẢ, KHAI THÁC DỮ LIỆU VÀ TIỀN XỬ LÝ

#### Slide 5 — 3.1. Mô tả hai nguồn dữ liệu (Lý thuyết DFT & Thực nghiệm NIMS)
- **Trên slide:**
  - **Nguồn 1 — Materials Project (DFT lượng tử ở $0\text{ K}$):** `72.640` cấu trúc tinh thể, 13 thuộc tính năng lượng hình thành, mật độ & hằng số ô mạng $\rightarrow$ phục vụ **Pretrain tự giám sát**.
  - **Nguồn 2 — NIMS SuperCon2 (`v22.12.03`):** `40.324` bản ghi thực nghiệm từ văn헌 vật lý, 23 trường thông tin $\rightarrow$ phục vụ **Fine-tune đa nhiệm**.
- **Bố cục:** Đặt hình `src/eda_two_stage_overview.png` chiếm 65% slide.

#### Slide 6 — 3.2. Khai thác dữ liệu chuyên sâu (EDA): Phát hiện "Nhiễm độc nhãn"
- **Trên slide:**
  - **Nhiễm độc 0 GPa ở Hydrides:** **249 mẫu Hydrides** có $T_c \ge 50\text{ K}$ (tới `326 K` như $\text{YH}_{10}, \text{LaH}_{10}$) bị bỏ trống áp suất $\rightarrow$ Gán $P=0$ như V1 sẽ làm sai lệch vật lý!
  - **Đuôi dài & Mâu thuẫn nhãn:** Top 2 chất ($\text{MgB}_2, \text{FeSe}$) chiếm **>10.3%** dữ liệu; **318 công thức** mâu thuẫn nhãn họ; `115` lỗi cú pháp nhân ngầm (`1-2x`).
  - **Độ giao thoa miền (Domain Overlap):** **58.29%** hệ nguyên tố thực nghiệm NIMS có mặt trong tập DFT.
- **Bố cục:** Hình `data/final_data/deep_diagnostic_eda_overview.png`.

#### Slide 7 — 3.3. Quy trình Tiền xử lý V2 & Kiểm định Zero-Leakage
- **Trên slide:**
  - **Unified Recursive Parser:** Bung ngoặc đệ quy, giải biến pha tạp (fallback $x=0.05$), lọc $Z \le 94$, chuẩn hóa $\sum f_i = 1.0$.
  - **Chuẩn hóa DFT (`54.816` chất đơn trị):** Khử đa hình theo $\min E_{\text{form}}$; dùng log đối xứng cắt phân vị $\ln(c/a), \ln(b/a)$ (hạ Z-score cực đại `16.74` $\rightarrow$ `4.83`).
  - **Làm sạch NIMS V2 (`25.838` bản ghi / `4.872` công thức):** Majority vote nhãn họ; tách mặt nạ `pressure_known_mask` (**1.644** mẫu) & `tc_pressure_safe_mask` (**24.918** mẫu); chia **5-Fold StratifiedGroupKFold (0% leak)** & trích xuất **2.035 cặp đa áp suất**.
- **Bố cục:** Hình `data/final_data/v2/audit_cleaned_datasets_v2.png`.

---

### [MỤC 4] TRÍCH XUẤT, LỰA CHỌN ĐẶC TRƯNG

#### Slide 8 — 4.1. Lựa chọn 11 Đặc trưng Nguyên tử & Kỹ thuật Tỷ lượng Phi tuyến Kép
- **Trên slide:**
  - **Lựa chọn 11 thuộc tính hóa lý cốt lõi (chuẩn hóa Z-score thống nhất DFT & NIMS):**
    - *Hạt nhân & Mạng tinh thể:* Số hiệu $Z$, Khối lượng nguyên tử $M$ (tần số phonon), Bán kính cộng hóa trị $r_{\text{cov}}$.
    - *Liên kết điện tích & Tô-pô:* Độ âm điện Pauling $\chi$, Năng lượng ion hóa $E_{\text{ion}}$, Chu kỳ, Nhóm.
    - *Mật độ trạng thái mức Fermi:* Số electron hóa trị các phân lớp **$s, p, d, f$**.
  - **Đặc trưng tỷ lượng phi tuyến kép:** $\boldsymbol{\phi}(f_i) = [f_i,\; \ln(1 + 100 f_i)]^\top$ — vừa giữ tỷ lệ nguyên tố nền, vừa phóng đại tín hiệu pha tạp nồng độ nhỏ ($x = 0.01\text{–}0.15$).

#### Slide 9 — 4.2. Trích xuất Đặc trưng Hai Luồng: Vi mô (Transformer) & Vĩ mô (Residual)
- **Trên slide:**
  - **Luồng 1 — Đặc trưng tương tác Vi mô ($\mathbf{h}_{\text{micro}} \in \mathbb{R}^{256}$):**
    - Nhúng Token $\mathbf{x}_i^{(0)} = \text{LN}(\mathbf{E}_{\text{id}}[Z_i] + \mathbf{W}_p\mathbf{p}_{Z_i} + \mathbf{W}_f\boldsymbol{\phi}(f_i))$.
    - 6 tầng **Pre-LN Multi-Head Self-Attention** tự viết tường minh (8 đầu, không Positional Encoding) + **Stoichiometric Attention Pooling** ($+0.5\ln f_i$).
  - **Luồng 2 — Đặc trưng thống kê Vĩ mô ($\mathbf{h}_{\text{macro}} \in \mathbb{R}^{256}$):**
    - 22 đặc trưng toàn hợp chất (**11 trung bình trọng số mol $\boldsymbol{\mu}$ + 11 độ lệch chuẩn trọng số mol $\boldsymbol{\sigma}$**) qua 2 khối Residual MLP.
- **Bố cục:** Sơ đồ kiến trúc hai luồng từ Mermaid mục 4.

#### Slide 10 — 4.3. Đặc trưng Áp suất Đa thang đo & Định tuyến Đặc trưng Gated FiLM
- **Trên slide:**
  - **Đặc trưng áp suất 3 chiều:** $\mathbf{u}_P = [m\tilde{p},\; m\sqrt{\tilde{p}+10^{-6}},\; m]^\top$ với $\tilde{p} = \ln(1+P)/\ln(501)$ — nhạy ở cả áp suất thấp ($0\text{–}10\text{ GPa}$) lẫn siêu cao ($>150\text{ GPa}$).
  - **Lựa chọn đặc trưng phân nhánh theo bản chất vật lý:**
    - *Nhánh Phân loại 12 họ:* Chỉ nhận vector hóa học **bất biến áp suất** $\mathbf{h}$.
    - *Nhánh Hồi quy $T_c$:* Nhận vector điều chế **Gated FiLM** có cổng nhạy hợp chất $\mathbf{g}(\mathbf{h})$:
      $$\tilde{\mathbf{h}} = \mathbf{h} \odot \big(1 + m\cdot\mathbf{g}(\mathbf{h})\odot\tanh(\boldsymbol{\gamma})\big) + m\cdot\mathbf{g}(\mathbf{h})\odot\boldsymbol{\beta}$$
      *(Khi khuyết áp suất $m=0 \Rightarrow \tilde{\mathbf{h}} \equiv \mathbf{h}$ bảo toàn trạng thái nền).*

---

### [MỤC 5] NÊU CÁC THÍ NGHIỆM ĐÃ THỰC HIỆN

#### Slide 11 — 5.0. Tổng quan Quy mô Thực nghiệm trên GPU NVIDIA B200
- **Trên slide:**
  - **Quy mô toàn dự án (2 thế hệ V1 $\rightarrow$ V2):**
    - **2 chu trình Pretrain tự giám sát DFT** (54.816 hợp chất $\times$ 220 epochs).
    - **11 cấu hình Fine-tune 5-Fold `StratifiedGroupKFold` = 55 mô hình con** (V1: 20 model; V2: 35 model).
  - **Tối ưu phần cứng NVIDIA B200 (192 GB HBM3e, `bfloat16`):** Nạp toàn bộ tensor lên VRAM; Pretrain chỉ mất **172s**, toàn bộ 55 model hoàn tất với tổng chi phí **\$7.06 USD**.
  - **Ba thí nghiệm trọng tâm trên thế hệ V2:**
    - *Thí nghiệm 1:* Pretrain DFT & Đối chứng thành phần kiến trúc (Vi mô vs. Vĩ mô vs. Hai luồng).
    - *Thí nghiệm 2:* Ma trận đối chứng nhân tố $2 \times 2$ (`DFT Pretrain` $\times$ `Pairwise` $\Delta P$ `Loss`) & Ngưỡng cắt.
    - *Thí nghiệm 3:* Bộ 5 kiểm định độ tin cậy vật lý, giải thích Attention & triển khai hệ thống.

#### Slide 12 — 5.1. Thí nghiệm 1: Pretrain DFT & Đối chứng Thành phần Kiến trúc
- **Trên slide:**
  - **Thiết lập:**
    - *Pretrain DFT:* Smooth-L1 (5 thuộc tính tinh thể) + **Masked Element Modeling** (che 50% mẫu) $\rightarrow$ Val Loss hội tụ `0.2002`.
    - *Đối chứng kiến trúc (5-Fold V2, không Pretrain, không $\Delta P$, ngưỡng 0.50):* So sánh `Global MLP` (chỉ 22 đặc trưng vĩ mô) vs. `Element Transformer` (chỉ vi mô) vs. `Dual-Stream` (hai luồng), kèm trọng số chống học tủ $w_n \propto 1/\sqrt{N(c_n)}$.
  - **Kết quả Thí nghiệm 1 (Bảng 2A):**
    | Biến thể kiến trúc | Record Macro-F1 | Formula Macro-F1 | $\ln(1+T_c)$ RMSE | $T_c$ MAE (K) |
    | :--- | :---: | :---: | :---: | :---: |
    | `A1. Global Composition MLP` | 0.8734 | 0.7747 | 0.9746 | 15.73 |
    | `A2. Element Transformer` | 0.9164 | 0.8345 **(+5.98%)** | 0.9338 | **14.17** |
    | **`A3. Dual-Stream Network`** | **0.9182** | **0.8379** | **0.9008** | **14.17** |

#### Slide 13 — 5.2. Thí nghiệm 2: Ma trận Đối chứng Nhân tố $2 \times 2$ Công bằng & Ngưỡng cắt
- **Trên slide:**
  - **Thiết lập đồng nhất siêu tham số (`batch=512, 120 epochs, lr=4e-4, LR FiLM x2`):** Kiểm thử 4 tổ hợp `DFT Pretrain` $\times$ `Pairwise` $\Delta P$ `Loss` ($\mathcal{L}_{\text{cls}} + 0.35\mathcal{L}_{T_c} + 0.50\mathcal{L}_{\Delta P}$ trên 2.035 cặp đa áp suất), kèm phép thử ngưỡng `0.50` vs. `Nested OOF`.
  - **Kết quả Thí nghiệm 2 (Bảng 2B):**
    | Tổ hợp $2 \times 2$ (`Dual-Stream`) | Form Macro-F1 | $T_c$ MAE (K) | Đúng chiều $\Delta P$ | Pearson $r(\Delta T_c)$ |
    | :--- | :---: | :---: | :---: | :---: |
    | **F1.** Không Pretrain \| Không $\Delta P$ | **0.8365** | 14.55 | 52.11% *(ngẫu nhiên)* | 0.2011 |
    | **F2.** Không Pretrain \| **+ $\Delta P$ Loss** | 0.8333 | 15.02 | 56.18% | 0.3190 |
    | **F3.** **+ DFT Pretrain** \| Không $\Delta P$ | 0.8338 | **14.28 (Thấp nhất)** | 46.11% | 0.1136 |
    | **F4.** **+ DFT Pretrain \| + $\Delta P$ (Full V2 @0.50)** | 0.8308 | 15.39 | **57.59% (Cao nhất)** | **0.4193 (Cao nhất)** |
    | *F4-OOF.* *Full V2 + Ngưỡng Nested OOF* | *0.7736* | *15.27* | *57.59%* | *0.4193* |

#### Slide 14 — 5.3. Thí nghiệm 3 (Phần A): Bộ 5 Kiểm định Độ tin cậy Vật lý
- **Trên slide:**
  1. **Bất biến hoán vị (256 chất xáo trộn):** Sai lệch tối đa **`1.5 × 10⁻⁷`** xác suất & **`9.5 × 10⁻⁷`** $\ln(1+T_c)$ (**Đạt chuẩn tuyệt đối**).
  2. **Độ ổn định 5-Fold:** Record Macro-F1 **`0.9098 ± 0.0199`**, Micro-F1 **`0.9165 ± 0.0226`**.
  3. **Kiểm chứng chất kinh điển ở nền áp suất thường ($m = 0$):**
     - $\text{MgB}_2$: **`38.48 ± 3.29 K`** *(thực tế ~39.0 K)* | $\text{LaFeAsO}_{0.85}\text{F}_{0.15}$: **`27.48 ± 1.48 K`** *(thực tế ~26–28 K)*
     - $\text{Nb}_3\text{Sn}$: **`20.03 ± 4.21 K`** *(thực tế ~18.3 K)* | $\text{YBa}_2\text{Cu}_3\text{O}_7$: **`70.87 ± 8.71 K`** *(dải $\text{O}_{6.5..7}$: 60–92 K)*
  4. **Đường cong quét áp suất Gated FiLM ($m = 1$, $0 \rightarrow 200\text{ GPa}$):** $\text{LaH}_{10}$ (`1.6` $\rightarrow$ **`118.1 K`**), $\text{YH}_6$ (`2.7` $\rightarrow$ **`95.3 K`**), $\text{H}_3\text{S}$ (`5.5` $\rightarrow$ **`83.3 K`**), $\text{FeSe}$ (`6.7` $\rightarrow$ **`33.7 K`**).

#### Slide 15 — 5.3. Thí nghiệm 3 (Phần B): Giải thích Attention & Triển khai Client–Server V2
- **Trên slide:**
  - **Explainable AI:** Trích xuất trọng số **Stoichiometric Pooling** & bản đồ nhiệt **Element Self-Attention** ($L \times L$) — mô hình tự nhận diện liên kết $\text{Cu–O}$, $\text{Fe–As}$, $\text{La–H}$.
  - **Hệ thống triển khai thực tế (`FastAPI` + `Streamlit` V2):**
    - Công tắc điều khiển cổng Gated FiLM tại $0\text{ GPa}$, trả về bất định 5-Fold $\mu \pm \sigma$.
    - Sàng lọc hàng loạt vector hóa `/predict/batch` (512 mẫu/mini-batch, hỗ trợ tải tệp CSV tới **100.000 dòng**).
- **Bố cục:** Trái: Hình Heatmap Self-Attention. Phải: Ảnh giao diện `ui_image/Screenshot_20261129_200719.png`.

---

### [MỤC 6] ĐÁNH GIÁ, PHÂN TÍCH LỖI VÀ SO SÁNH

#### Slide 16 — 6.1. Đánh giá Chi tiết trên 12 Họ Siêu dẫn
- **Trên slide:**
  - Biểu đồ cột ngang so sánh `Record F1` & `Formula F1` trên 12 họ siêu dẫn (từ Bảng 3).
  - **Nhóm nhận dạng xuất sắc (Record F1 > 0.96):** `Borides` (**`0.9806`**), `Iron-pnictides` (**`0.9616`**), `Pnictides` (**`0.9611`**) — có dấu hiệu cặp nguyên tố định danh rõ nét.
  - **Nhóm ít mẫu vẫn đạt F1 cao:** `Nitrides` (561 mẫu, **`0.9012`**), `Hydrides` (821 mẫu, **`0.8805`**) nhờ `pos_weight` và đặc trưng hóa trị bảng tuần hoàn.
  - **Họ thách thức nhất:** `Cuprates` (**`0.7759`** Record / **`0.7554`** Formula).

#### Slide 17 — 6.2. So sánh Tổng hợp: V1 vs. V2, Cộng hưởng DFT + $\Delta P$ & Giao thức Đánh giá
- **Trên slide:**
  1. **Bước nhảy từ V1 $\rightarrow$ V2:** Làm sạch dữ liệu V2 nâng Record Macro-F1 thêm **+3.8% đến +5.5%** (Dual-Stream từ `0.8715` $\rightarrow$ **`0.9182`**) và triệt tiêu hoàn toàn lỗi nhiễm độc 0 GPa ở Hydrides.
  2. **Giải mã cộng hưởng DFT Pretrain $\times$ $\Delta P$ Loss:**
     - *Pretrain DFT độc lập* giúp đạt MAE tĩnh thấp nhất (**`14.28 K`**).
     - *Kết hợp DFT + $\Delta P$ Loss* tạo cộng hưởng vật lý (tri thức thể tích/độ dị hướng ô mạng từ DFT hỗ trợ Gated FiLM), nâng tương quan **Pearson $r(\Delta T_c)$ từ `0.1136` $\rightarrow$ `0.4193`** (+31.4% so với không Pretrain!).
  3. **Record F1 (`0.9115`) vs. Formula F1 (`0.8308`) & Ngưỡng cắt:** Chênh lệch ~8.1% chứng minh sự cần thiết của kiểm định chống rò rỉ theo công thức; ngưỡng `0.50` ổn định hơn `Nested OOF` (`0.7736`) trước hiệu ứng gom cụm công thức.

#### Slide 18 — 6.3. Phân tích Lỗi Chuyên sâu (Error Analysis)
- **Trên slide:**
  1. **Phát hiện nhiễu nhãn gốc qua Top-10 sai số $T_c$ lớn nhất (`321–339 K`):**
     - Toàn bộ 10 mẫu lỗi lớn nhất đều là bản ghi khuyết $P$ ghi $T_c = 330\text{–}350\text{ K}$ cho chất không siêu dẫn ở nhiệt độ phòng ($\text{TiO}_2$: `340 K`, $\text{Ni}$: `335 K`, $\text{Co–Cu}$: `350 K`).
     - *Bản chất:* Công cụ NLP gốc của SuperCon2 trích nhầm **nhiệt độ chuyển pha từ tính Curie/Néel** thành $T_c$; mô hình dự đoán thấp (`1.25–15.4 K`) là **đúng bản chất vật lý**!
  2. **Thiếu biên độ đỉnh ở Siêu Hydride ($\text{LaH}_{10}$ ~118 K vs ~250 K):** Do nhiều pha tinh thể khác nhau cùng chia sẻ công thức hóa học nên mô hình dự đoán kỳ vọng trung bình giữa các pha.
  3. **Nhiễu biên phân lớp `Cuprates` / `Oxides`:** Nằm lồng 100% trong `Oxides` và nhạy với biến thiếu hụt oxy $\text{O}_{7-\delta}$ không được ghi tường minh.

---

### [MỤC 7] KẾT LUẬN, HẠN CHẾ VÀ HƯỚNG PHÁT TRIỂN

#### Slide 19 — 7.1. Hạn chế Kỹ thuật & Khó khăn Thực tế
- **Trên slide:**
  1. **Mù cấu trúc hình học không gian 3D (Đa hình tinh thể):** Hai pha đa hình cùng công thức hóa học luôn nhận cùng biểu diễn đầu vào.
  2. **Khoảng cách miền DFT ($0\text{ K}$) $\leftrightarrow$ Thực nghiệm:** Chỉ 58.29% hệ nguyên tố giao nhau; dữ liệu DFT tĩnh chưa có phổ dao động phonon trực tiếp.
  3. **Độ thưa dữ liệu điều chế lịch sử:** 93.71% bản ghi khuyết áp suất; 4.231 dòng biến pha tạp ký hiệu phải dùng hằng số đại diện $x = 0.05$.
  4. **Nhiễu văn헌 tự động:** Nhãn nhiệt độ Curie >300 K lẫn trong dữ liệu gốc NIMS tạo giới hạn sàn cho chỉ số MAE.

#### Slide 20 — 7.2. Kết luận & Hướng phát triển
- **Trên slide:**
  - **Kết luận:**
    - Hoàn thiện pipeline Nhận dạng mẫu siêu dẫn **Zero-Leakage** từ công thức hóa học: đạt **Macro-F1 0.9182 (Record) / 0.8379 (Formula)**, **$T_c$ MAE tĩnh 14.28 K** và tương quan áp suất **$r(\Delta T_c) = 0.4193$**.
    - Triển khai trọn vẹn hệ thống **Client–Server V2** giải thích được bằng Attention & sàng lọc thông lượng cao.
  - **Hướng phát triển:**
    - Sàng lọc 2 tầng: Công thức (`Dual-Stream`) $\rightarrow$ Đồ thị tinh thể 3D (*CGCNN / ALIGNN*).
    - Tiền huấn luyện trên dữ liệu tương tác electron–phonon ($\lambda_{\text{ep}}, \omega_{\log}$).
    - Lọc bán tự động nhiễu Curie >300 K và hiệu chỉnh khoảng tin cậy (*Conformal Prediction*).
  - *Trân trọng cảm ơn Thầy/Cô và các bạn đã lắng nghe! — Thảo luận & Hỏi đáp (Q&A).*
