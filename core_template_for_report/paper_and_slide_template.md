# Khung Sườn Hoàn Chỉnh Paper & Slide Báo Cáo — `supercon_pattern-recognition` (Bản V2 + Đối Chứng Nhân Tố 2×2)

> [!IMPORTANT]
> **Trạng thái tài liệu (Đã điền đầy đủ 100% số liệu thực nghiệm mới nhất):**
> - Toàn bộ thẻ `[TBD]` trước đây đã được thay thế bằng **số liệu thực tế đã kiểm chứng** từ bản **V2** và thí nghiệm bổ sung **Ma trận Đối chứng Nhân tố $2 \times 2$ (`run_factorial_ablation_2x2_v2.ipynb` — commit `d54bf85`)**.
> - Đã bổ sung đầy đủ phân tích **tách bạch hiệu ứng DFT Pretrain vs. Pairwise $\Delta P$ Loss**, bảng **kiểm chứng vật lý chế độ nền áp suất thường ($m=0$) vs. xả áp tường minh ($m=1$)** trên các chất siêu dẫn kinh điển ($\text{MgB}_2 \approx 38.48\text{ K}$, $\text{LaFeAsO}_{0.85}\text{F}_{0.15} \approx 27.48\text{ K}$, $\text{YBCO} \approx 70.87\text{ K}$, $\text{LaH}_{10}$, $\text{H}_3\text{S}$, $\text{FeSe}$), cùng đặc tả **các chức năng mới cập nhật trên FastAPI Backend V2 & Streamlit UI V2**.
> - Bạn chỉ cần điền `[Tên các thành viên]` và `[Tên giảng viên]` ở trang bìa là có thể xuất bản thành Paper (Word/LaTeX) và Slide (PowerPoint/Beamer).

---

## PHẦN I: KHUNG SƯỜN PAPER KHOA HỌC (CẤU TRÚC IMRaD)

### Tiêu đề đề xuất
- **Tiếng Việt:** *Mạng Transformer Hai Luồng Chống Rò Rỉ Kết Hợp Điều Chế Áp Suất Gated FiLM Cho Nhận Dạng Đa Nhãn Họ Vật Liệu Siêu Dẫn Và Dự Đoán Nhiệt Độ Tới Hạn ($T_c$)*
- **Tiếng Anh:** *Leakage-Free Dual-Stream Transformer with Gated Pressure Conditioning for Multi-Label Superconductor Family Recognition and Critical Temperature Regression*

---

### Tóm tắt (Abstract — ~210 từ)

Việc nhận dạng họ cấu trúc và dự đoán nhiệt độ tới hạn ($T_c$) của vật liệu siêu dẫn trực tiếp từ công thức hóa học đóng vai trò thiết yếu trong sàng lọc vật liệu thông lượng cao, nhưng đối mặt với ba thách thức cốt lõi: (i) tính bất biến hoán vị của tập nguyên tố kèm tỷ lượng pha tạp liên tục, (ii) cấu trúc đa nhãn chồng lấn kết hợp sự phụ thuộc phi tuyến của $T_c$ vào áp suất điều chế ($P$), và (iii) hiện tượng rò rỉ dữ liệu nghiêm trọng ở mức công thức hóa học (*formula-level leakage*) trong các kho dữ liệu thực nghiệm. Bài báo này đề xuất **`DualStreamSuperconductorNetwork` (V2)**, một kiến trúc học sâu hai luồng kết hợp bộ mã hóa *Element Transformer* có cơ chế gộp chú ý theo tỷ lượng (*Stoichiometric Attention Pooling*) ở mức vi mô với mạng thặng dư thống kê hóa lý toàn cục ở mức vĩ mô. Để mô hình hóa hiệu ứng áp suất mà không làm nhiễu 93.7% bản ghi khuyết thông tin điều chế, chúng tôi thiết kế khối **Gated FiLM** có mặt nạ trạng thái áp suất và cổng nhạy theo hợp chất, huấn luyện cùng hàm mất mát hiệu áp suất theo cặp (**Pairwise $\Delta P$ Loss**). Trên giao thức kiểm định chéo **5-Fold StratifiedGroupKFold** chống rò rỉ tuyệt đối trên **25.838** bản ghi thực nghiệm NIMS SuperCon2 (**4.872** công thức chuẩn hóa duy nhất) kết hợp tiền huấn luyện tự giám sát trên **54.816** cấu trúc DFT từ Materials Project, kiến trúc hai luồng đạt Record Macro-F1 tới **0.9182** (Formula Macro-F1 **0.8379**). Đặc biệt, thí nghiệm đối chứng nhân tố $2 \times 2$ đồng nhất siêu tham số chứng minh tiền huấn luyện DFT giúp hạ sai số hồi quy $T_c$ tĩnh xuống mức thấp nhất (**14.28 K** MAE), trong khi sự kết hợp cộng hưởng giữa **DFT Pretrain** và **Pairwise $\Delta P$ Loss** nâng hệ số tương quan biến thiên áp suất Out-of-Fold **Pearson $r(\Delta T_c)$ từ 0.1136 lên 0.4193** (độ chính xác chiều **57.59%** trên 1.351 cặp biến thiên mạnh).

**Từ khóa:** *Pattern Recognition, Superconductors, Set Transformer, Feature-wise Linear Modulation (FiLM), Self-Supervised Pretraining, Pairwise Pressure Loss, Formula-Level Data Leakage.*

---

### 1. Giới thiệu (Introduction)

#### 1.1. Bối cảnh & Động lực
- Khám phá vật liệu siêu dẫn nhiệt độ cao có ý nghĩa chiến lược trong truyền tải điện không tổn hao, nam châm từ trường siêu mạnh và tính toán lượng tử.
- Tính toán phiếm hàm mật độ (DFT) cho phổ tương tác electron–phonon và thí nghiệm tổng hợp trong đe kim cương áp suất cao (*Diamond Anvil Cell — DAC*) tốn kém nhiều thời gian; do đó, nhận dạng mẫu trực tiếp từ công thức hóa học (*composition-only screening*) là phễu lọc đầu tiên không thể thiếu.

#### 1.2. Ba thách thức nhận dạng mẫu đặc thù
1. **Biểu diễn tập hợp có trọng số liên tục (Weighted Set Representation):** Công thức hóa học như $\text{LaFeAsO}_{1-x}\text{F}_x$ không phải chuỗi ký tự có thứ tự mà là một tập hợp bất biến hoán vị $\mathcal{C} = \{(Z_i, f_i)\}_{i=1}^{K}$ với $\sum_i f_i = 1$.
2. **Đa nhãn phân cấp & Điều kiện hóa áp suất khuyết thiếu:** Một hợp chất có thể đồng thời thuộc nhiều họ (ví dụ `Cuprates` $\subset$ `Oxides` 100%, `Iron-pnictides` $\subset$ `Pnictides` 100%). Trong khi phân loại họ là bất biến theo áp suất, $T_c$ lại thay đổi mạnh theo áp suất $P$ (đặc biệt ở nhóm *Superhydrides* như $\text{LaH}_{10}, \text{H}_3\text{S}$ chỉ siêu dẫn nhiệt độ cao dưới $P > 100\text{–}200\text{ GPa}$), song **93.71%** bản ghi lịch sử không ghi nhận áp suất.
3. **Rò rỉ dữ liệu cấp công thức & Nhiễm độc nhãn thực nghiệm:** Các hệ vật liệu nổi tiếng ($\text{MgB}_2$, $\text{FeSe}$, $\text{Sr}_2\text{RuO}_4$, $\text{YBCO}$) được đo lặp lại hàng trăm đến hàng nghìn lần. Chia tập ngẫu nhiên theo dòng khiến mô hình "học vẹt" công thức thay vì học quy luật hóa lý.

#### 1.3. Đóng góp chính của bài báo
1. **Quy trình kiểm toán và làm sạch dữ liệu hai giai đoạn (V2):** Xây dựng bộ phân tích cú pháp công thức đệ quy xử lý phép nhân ngầm và biến pha tạp ($Z \le 94$), khử đa hình DFT về trạng thái cơ bản ($54.816$ chất), xử lý $318$ công thức mâu thuẫn nhãn bằng *majority vote*, và chặn đứng hiện tượng **"nhiễm độc nhãn 0 GPa"** trên $249$ bản ghi *Hydrides* có $T_c \ge 50\text{ K}$ nhưng khuyết áp suất.
2. **Kiến trúc `DualStreamSuperconductorNetwork` tích hợp Gated FiLM có mặt nạ trạng thái:** Tách biệt biểu diễn hóa học bất biến áp suất cho nhánh phân loại đa nhãn 12 họ và biểu diễn điều chế Gated FiLM kết hợp **Pairwise $\Delta P$ Loss** cho nhánh hồi quy $T_c(P)$, bảo toàn tuyệt đối tính bất biến hoán vị (sai lệch $< 10^{-6}$).
3. **Giao thức đánh giá kép chống rò rỉ & Thiết kế đối chứng nhân tố $2 \times 2$:** Đánh giá đồng thời ở cấp bản ghi (*Record-level*) và cấp công thức duy nhất (*Formula-level*) trên 5-Fold `StratifiedGroupKFold`, sử dụng ma trận đối chứng $2 \times 2$ đồng nhất siêu tham số để tách bạch độc lập hiệu ứng chuyển giao tri thức từ DFT và sự đánh đổi Pareto của hàm mất mát hiệu áp suất $\Delta P$.
4. **Hệ thống phần mềm Client–Server V2 giải thích được (Explainable AI):** Triển khai máy chủ suy luận tổ hợp 5-Fold **FastAPI** và ứng dụng **Streamlit** hỗ trợ điều khiển tường minh cổng Gated FiLM tại $0\text{ GPa}$, ước lượng độ bất định ($\mu \pm \sigma$), trích xuất bản đồ nhiệt tự chú ý nguyên tố và sàng lọc hàng loạt tới $100.000$ dòng CSV.

---

### 2. Các nghiên cứu liên quan (Related Work)

- **Đặc trưng hóa học thống kê (Descriptor-based ML):** Bộ đặc trưng Magpie *(Ward et al., 2016)* kết hợp Random Forest / Gradient Boosting trên tập SuperCon *(Stanev et al., 2018; Hamidieh, 2018)*. *Hạn chế:* Mất thông tin tương tác cặp nguyên tố cục bộ và thường đánh giá trên phép chia ngẫu nhiên có rò rỉ biến thể pha tạp.
- **Mạng nơ-ron học biểu diễn từ công thức:** *ElemNet* *(Jha et al., 2018)*, *Roost* *(Goodall & Lee, 2020)* và *CrabNet* *(Wang et al., 2021)* ứng dụng cơ chế Attention trên đồ thị/tập nguyên tố. *Điểm tiến bộ của nghiên cứu này:* Kết hợp song song luồng tương tác vi mô có thiên kiến logarit tỷ lượng (*stoichiometric log-bias*) với luồng thống kê vĩ mô 22 chiều, đồng thời giải quyết bài toán đa nhiệm có điều kiện áp suất khuyết thiếu.
- **Điều chế đặc trưng tuyến tính & Tiền huấn luyện vật liệu:** Cơ chế FiLM *(Perez et al., 2018)* và tiền huấn luyện tự giám sát trên dữ liệu DFT từ Materials Project *(Jain et al., 2013)*.

---

### 3. Dữ liệu, Kiểm toán Chẩn đoán & Tiền xử lý (Data & Preprocessing V2)

#### 3.1. Nguồn dữ liệu hai giai đoạn
- **Tập tiền huấn luyện lý thuyết (Materials Project — DFT):** `72.640` bản ghi tinh thể với 13 thuộc tính cấu trúc ô mạng và năng lượng lượng tử tính toán ở $0\text{ K}$.
- **Tập tinh chỉnh thực nghiệm (NIMS SuperCon2 `v22.12.03`):** `40.324` bản ghi trích xuất tự động từ văn헌 vật lý thực nghiệm với 23 cột siêu dữ liệu.

#### 3.2. Các phát hiện cốt lõi từ chẩn đoán dữ liệu chuyên sâu (Deep Diagnostic EDA)
*(Từ [eda_deep_diagnostic.ipynb](file:///c:/Users/Akama%20Asumi/Documents/Nerissa%20Roventcroft/ai_prj/supercon_pattern-recognition/src/eda_deep_diagnostic.ipynb) & [audit_preprocess_v2.ipynb](file:///c:/Users/Akama%20Asumi/Documents/Nerissa%20Roventcroft/ai_prj/supercon_pattern-recognition/src/audit_preprocess_v2.ipynb))*
- **Độ thưa áp suất & Nhiễm độc nhãn 0 GPa ở Hydrides:** `93.71%` bản ghi thiếu thông tin `appliedPressure` (`4.31%` đo áp suất dương $P > 0$ với trung vị $7.0\text{ GPa}$, cực đại $500\text{ GPa}$; `1.91%` ghi rõ áp suất thường). Riêng họ `Hydrides` có tới **249 bản ghi đạt $T_c \ge 50\text{ K}$ (lên tới $326\text{ K}$ như $\text{YH}_{10}, \text{LaH}_{10}, \text{H}_3\text{S}$)** nhưng bị bỏ trống cột áp suất. Nếu gán mặc định $P = 0\text{ GPa}$ như cách làm ngây thơ, mô hình sẽ học sai nghiêm trọng rằng siêu hydride có $T_c > 250\text{ K}$ ngay ở áp suất phòng.
- **Phân phối đuôi dài cấp công thức:** Chỉ riêng $\text{MgB}_2$ (`1.649` bản ghi, `6.25%`) và $\text{FeSe}$ (`1.086` bản ghi, `4.12%`) chiếm hơn $10.3\%$ toàn tập dữ liệu; trung bình mỗi hệ nguyên tố có `2.76` công thức pha tạp.
- **Lỗi nhân ngầm, Mâu thuẫn nhãn đa họ & Kiểm duyệt $T_c$:** Phát hiện `18.75%` công thức chứa biến pha tạp (`x, y, z, δ`), `115` dòng dính lỗi nhân ngầm (`1-2x`, `2y`), `318` công thức chuẩn hóa bị mâu thuẫn nhãn họ giữa các nguồn xuất bản, và các bản ghi cận trên/cận dưới (`< 1 K`, `> 40 K`) hoặc ngoài dải vật lý ($> 350\text{ K}$).
- **Độ giao thoa miền DFT – Thực nghiệm:** Giới hạn không gian vật lý thực tại $Z \le 94$ (loại bỏ các ký hiệu nhiễu/nguyên tố siêu nặng nhân tạo không có trong DFT); tỷ lệ hệ nguyên tố (*chemical systems*) của tập Fine-tune có mặt trong tập Pretrain DFT đạt **`58.29%`**.

#### 3.3. Quy trình chuẩn hóa V2 & Chia Fold chống rò rỉ
1. **Unified Formula Parser V2:** Chuẩn hóa ký tự Unicode, bung ngoặc đệ quy, sửa lỗi nhân ngầm, thay thế biến pha tạp từ cột `variables` (fallback $x = 0.05$ khi khuyết), đóng gói thành cặp tensor cố định $L_{\max} = 10$ với sai số chuẩn hóa tổng tỷ lệ mol $|\sum f_i - 1| \le 1.2 \times 10^{-7}$.
2. **Khử đa hình DFT & Logarit đối xứng cắt phân vị:** Gom nhóm 72.640 cấu trúc theo công thức chuẩn hóa và giữ cấu trúc có `formation_energy` thấp nhất $\rightarrow$ **`54.816` hợp chất đơn trị (0 trùng lặp)**. Năm biến mục tiêu vật lý gồm: `formation_energy` & `density` (`RobustScaler`, trung vị `0.000`), $\ln(1 + \text{volume})$ (`StandardScaler`), và 2 tỷ số cạnh ô mạng dùng **logarit tự nhiên đối xứng** $\ln(c/a), \ln(b/a)$ kết hợp cắt phân vị $[0.5\%, 99.5\%]$ trước khi qua `StandardScaler` (giảm mạnh độ lệch skewness của $b/a$ từ `3.142` xuống `1.878` và Z-score cực đại từ `16.74` xuống `4.83`).
3. **Mặt nạ an toàn áp suất & Trích xuất cặp đa áp suất:** Lọc $T_c \in (0, 350]\text{ K}$ (chấp nhận cả trị số chính xác và trung bình khoảng đo `range`, loại bỏ cận bất đẳng thức và $0\text{ K}$); đồng nhất nhãn họ bằng **bầu chọn đa số theo công thức (`majority_vote_per_formula`)**. Thiết lập hai mặt nạ tách biệt:
   - `pressure_known_mask` ($m \in \{0, 1\}$): chỉ bật `True` cho **1.644** bản ghi thực sự ghi rõ áp suất đo ($P > 0$ hoặc ghi tường minh `ambient / 0 GPa`).
   - `tc_pressure_safe_mask` ($v \in \{0, 1\}$): giữ **24.918** bản ghi an toàn cho hồi quy $T_c$, loại bỏ hoàn toàn các bản ghi Hydrides/giàu Hydro bị khuyết áp suất khỏi hàm mất mát hồi quy để chống nhiễm độc nhãn.
4. **5-Fold StratifiedGroupKFold & Cặp $\Delta P$:** Phân tầng đa tiêu chí (12 họ siêu dẫn + trạng thái có áp suất dương) nhưng gom nhóm cứng theo `canonical_formula` (**0 công thức giao nhau giữa 5 Fold**). Trích xuất **2.035 cặp bản ghi đa áp suất** (cùng công thức chuẩn hóa, cùng Fold, $|P_b - P_a| \ge 0.5\text{ GPa}$, tối đa 60 cặp/công thức/fold).

#### Bảng 1: Thống kê kiểm định hai tập dữ liệu sau tiền xử lý V2
| Chỉ số thống kê | Tập Pretrain (DFT V2) | Tập Fine-tune (NIMS V2) |
| :--- | :---: | :---: |
| Số bản ghi gốc $\rightarrow$ sau làm sạch | $72.640 \rightarrow \mathbf{54.816}$ | $40.324 \rightarrow \mathbf{25.838}$ |
| Số công thức chuẩn hóa duy nhất | $\mathbf{54.816}$ (100% đơn trị) | $\mathbf{4.872}$ |
| Số hệ nguyên tố duy nhất (*chemical systems*) | $\mathbf{28.183}$ | $\mathbf{2.351}$ |
| Giới hạn số hiệu nguyên tử vật lý ($Z_{\max}$) | $Z \le 94$ (`0` vượt ngưỡng) | $Z \le 94$ (`0` vượt ngưỡng) |
| Số bản ghi có $T_c$ hợp lệ (`exact` + `range`) | — | $\mathbf{25.466}$ |
| Số bản ghi an toàn cho hồi quy $T_c$ (`tc_pressure_safe_mask`) | — | $\mathbf{24.918}$ |
| Số bản ghi biết rõ áp suất (`pressure_known_mask == True`) | — | $\mathbf{1.644}$ |
| Số công thức mâu thuẫn nhãn đã đồng nhất (*majority vote*) | — | $\mathbf{318}$ |
| Tổng số cặp đa áp suất ($\Delta P \ge 0.5\text{ GPa}$) | — | $\mathbf{2.035}$ (`1.351` cặp $|\Delta T_c| \ge 2\text{ K}$) |
| Số ô thiếu (`NaN`/`Inf`) & Số công thức rò rỉ chéo 5 Fold | **0 / 0** | **0 / 0** (0.00% leakage) |

---

### 4. Phương pháp đề xuất (Methodology)

```mermaid
flowchart LR
    In["Công thức {(Z_i, f_i)} + Áp suất (P, m)"] --> Micro["Luồng 1: Element Transformer (6 tầng, 8 đầu, d=256)"]
    In --> Macro["Luồng 2: Global Residual MLP (22 thống kê hóa lý)"]
    Micro --> Pool["Stoichiometric Attention Pooling"]
    Pool --> Fuse["Hợp nhất đặc trưng h (256)"]
    Macro --> Fuse
    Fuse --> Cls["Nhánh phân loại đa nhãn (12 họ siêu dẫn)"]
    Fuse --> FiLM["Khối điều chế áp suất Gated FiLM"]
    In --> FiLM
    FiLM --> Reg["Nhánh hồi quy log(1 + Tc)"]
```

#### 4.1. Biểu diễn Token nguyên tố & Luồng vi mô (Element Transformer)
Với mỗi hợp chất gồm tối đa $L = 10$ vị trí nguyên tố $(Z_i, f_i)$ và mặt nạ đệm $M_i \in \{0, 1\}$, mỗi nguyên tố được tra cứu vector $D = 11$ thuộc tính bảng tuần hoàn chuẩn hóa Z-score $\mathbf{p}_{Z_i} \in \mathbb{R}^{11}$ *(số hiệu $Z$, nguyên tử khối, độ âm điện Pauling, bán kính cộng hóa trị, năng lượng ion hóa thứ nhất, chu kỳ, nhóm, số electron hóa trị lớp $s, p, d, f$)*. Vector token đầu vào $\mathbf{x}_i^{(0)} \in \mathbb{R}^{d}$ ($d = 256$) kết hợp nhúng định danh nguyên tử, thuộc tính hóa lý và đặc trưng tỷ lượng kép $\boldsymbol{\phi}(f_i) = [f_i, \ln(1 + 100 f_i)]^\top$:

$$\mathbf{x}_i^{(0)} = \text{Dropout}\!\left(\text{LayerNorm}\!\left(\mathbf{E}_{\text{id}}[Z_i] + \mathbf{W}_p \mathbf{p}_{Z_i} + \mathbf{W}_f \boldsymbol{\phi}(f_i)\right)\right)$$

Tập không thứ tự $\{\mathbf{x}_i^{(0)}\}_{i=1}^{L}$ (loại bỏ Positional Encoding để bảo toàn bất biến hoán vị) đi qua $N_L = 6$ tầng **Pre-LN Transformer Encoder** tự cài đặt tường minh (`ExplicitMultiHeadElementAttention`, $H = 8$ đầu, $d_k = 32$, FFN GELU chiều $1024$), che đồng thời cả khóa (key) và truy vấn (query) đệm. Đầu ra tầng cuối $\mathbf{x}_i^{(N_L)}$ được gộp qua **Stoichiometric Attention Pooling** có cộng thiên kiến logarit tỷ lệ mol:

$$s_i = \mathbf{w}_2^\top \tanh(\mathbf{W}_1 \mathbf{x}_i^{(N_L)} + \mathbf{b}_1) + 0.5 \ln\!\big(\max(f_i, 10^{-6})\big), \qquad \alpha_i = \frac{(1 - M_i)\exp(s_i)}{\sum_{j=1}^{L} (1 - M_j)\exp(s_j)}$$

$$\mathbf{h}_{\text{micro}} = \sum_{i=1}^{L} \alpha_i \mathbf{x}_i^{(N_L)}$$

#### 4.2. Luồng vĩ mô (Global Composition Residual Stream) & Hợp nhất
Song song với luồng vi mô, mô hình tính trực tiếp trung bình có trọng số mol $\boldsymbol{\mu} \in \mathbb{R}^{11}$ và độ lệch chuẩn có trọng số mol $\boldsymbol{\sigma} \in \mathbb{R}^{11}$ của toàn bộ hợp chất:

$$\boldsymbol{\mu} = \sum_{i=1}^{L} f_i \mathbf{p}_{Z_i}, \qquad \boldsymbol{\sigma} = \sqrt{\sum_{i=1}^{L} f_i (\mathbf{p}_{Z_i} - \boldsymbol{\mu})^2 + 10^{-8}}$$

Vector thống kê toàn cục $\mathbf{g} = [\boldsymbol{\mu}; \boldsymbol{\sigma}] \in \mathbb{R}^{22}$ đi qua lớp chiếu tuyến tính và 2 khối mạng thặng dư (*Residual MLP Blocks* với `LayerNorm` + `GELU`) sinh ra $\mathbf{h}_{\text{macro}} \in \mathbb{R}^{d}$. Hai luồng được hợp nhất thành biểu diễn hóa học bất biến áp suất $\mathbf{h} = \text{Fusion}([\mathbf{h}_{\text{micro}}; \mathbf{h}_{\text{macro}}]) \in \mathbb{R}^{d}$.

#### 4.3. Điều chế áp suất Gated FiLM có mặt nạ trạng thái
Nhánh phân loại 12 họ siêu dẫn chỉ phụ thuộc bản chất hóa học nên dự đoán trực tiếp từ $\mathbf{h}$: $\hat{\mathbf{z}}_{\text{cls}} = \text{MLP}_{\text{cls}}(\mathbf{h}) \in \mathbb{R}^{12}$. Ngược lại, nhánh hồi quy $T_c$ nhận biểu diễn $\tilde{\mathbf{h}}$ điều chế qua khối **`GatedPressureConditioningFiLM`**. Đặt áp suất chuẩn hóa logarit $\tilde{p} = \frac{\ln(1 + \max(P, 0))}{\ln(1 + P_{\max})}$ ($P_{\max} = 500\text{ GPa}$) và mặt nạ biết áp suất $m \in \{0, 1\}$. Vector đầu vào áp suất $\mathbf{u}_P = [m\tilde{p},\; m\sqrt{\tilde{p} + 10^{-6}},\; m]^\top \in \mathbb{R}^3$ đi qua mạng mã hóa 3 tầng (khởi tạo lớp cuối $\mathcal{N}(0, 0.02^2)$, bias $\mathbf{0}$ để truyền dẫn gradient ngay từ epoch đầu mà không làm xáo trộn trọng số Pretrain) sinh ra $(\boldsymbol{\gamma}, \boldsymbol{\beta})$, điều tiết bởi cổng độ nhạy hợp chất $\mathbf{g}(\mathbf{h}) = \sigma(\text{MLP}_{\text{gate}}(\mathbf{h}))$:

$$\tilde{\mathbf{h}} = \mathbf{h} \odot \Big(\mathbf{1} + m \cdot \mathbf{g}(\mathbf{h}) \odot \tanh(\boldsymbol{\gamma})\Big) + m \cdot \mathbf{g}(\mathbf{h}) \odot \boldsymbol{\beta}$$

- **Ý nghĩa vật lý kép của mặt nạ $m$:**
  - Khi mẫu khuyết thông tin áp suất hoặc hoạt động ở nền áp suất phòng tiêu chuẩn ($m = 0$), $\tilde{\mathbf{h}} \equiv \mathbf{h}$ giữ nguyên biểu diễn nền mà không bị ép về $P = 0$ nhân tạo.
  - Khi $P > 0\text{ GPa}$ hoặc người dùng xác nhận phép đo thực nghiệm tường minh tại $0\text{ GPa}$ ($m = 1$, ví dụ khảo sát quá trình xả áp *decompression* của siêu hydride về $0\text{ GPa}$), cổng FiLM kích hoạt đầy đủ để điều chế $T_c(P)$.

#### 4.4. Học chuyển giao hai giai đoạn & Tổ hợp hàm mất mát
1. **Giai đoạn 1 — Tiền huấn luyện tự giám sát DFT (54.816 hợp chất):** Kết hợp hồi quy `SmoothL1Loss` ($\beta = 0.50$) trên 5 tính chất lượng tử DFT và nhiệm vụ **Điền khuyết nguyên tố (Masked Element Modeling — MEM)** che ngẫu nhiên 1 nguyên tố hợp lệ bằng token `[MASK]=119` (kèm vector thuộc tính học được $\mathbf{p}_{\text{mask}} \in \mathbb{R}^{11}$) trên 50% số mẫu mỗi batch:
   $$\mathcal{L}_{\text{pretrain}} = \mathcal{L}_{\text{SmoothL1}}\!\left(\hat{\mathbf{y}}_{\text{DFT}}, \mathbf{y}_{\text{DFT}}\right) + 0.30 \, \mathcal{L}_{\text{CE}}\!\left(\hat{\mathbf{z}}_{\text{mask}}, Z_{\text{true}}\right)$$
2. **Giai đoạn 2 — Tinh chỉnh đa nhiệm chống lệch tần suất & Pairwise $\Delta P$ Loss:**
   - **Trọng số chống học tủ theo tần suất công thức:** Mẫu có công thức chuẩn hóa $c_n$ lặp lại $N(c_n)$ lần trong tập train được gán trọng số chuẩn hóa $w_n = \frac{1/\sqrt{N(c_n)}}{\frac{1}{N_{\text{train}}}\sum_k 1/\sqrt{N(c_k)}}$.
   - **Phân loại đa nhãn ($\mathcal{L}_{\text{cls}}$):** `BCEWithLogitsLoss` có `pos_weight` theo từng họ nhân với $w_n$.
   - **Hồi quy nhiệt độ tới hạn có trọng số áp suất ($\mathcal{L}_{T_c}$):** `SmoothL1Loss` ($\beta = 0.25$) trên $y_n = \ln(1 + T_{c,n})$, khóa mặt nạ an toàn $v_n \in \{0, 1\}$ và khuếch đại cho các mẫu biết rõ áp suất theo hệ số $w_n^{(P)} = 1 + \alpha_P m_n (0.5 + \tilde{p}_n)$ với $\alpha_P = 1.50$.
   - **Hàm mất mát hiệu áp suất theo cặp (Pairwise $\Delta P$ Loss — $\mathcal{L}_{\Delta P}$):** Lấy mẫu ngẫu nhiên lô cặp $(a, b)$ có **cùng công thức chuẩn hóa** trong tập train ($|P_b - P_a| \ge 0.5\text{ GPa}$), ép mô hình học trực tiếp độ chênh lệch nhiệt độ để triệt tiêu đường tắt từ thành phần hóa học:
     $$\mathcal{L}_{\Delta P} = \frac{\sum_{(a,b)} \omega_{ab} \, \text{SmoothL1}_{\beta=0.20}\!\big((\hat{y}_b - \hat{y}_a) - (y_b - y_a)\big)}{\sum_{(a,b)} \omega_{ab}}$$
   - **Hàm mục tiêu tổng hợp:**
     $$\mathcal{L}_{\text{total}} = \mathcal{L}_{\text{cls}} + \lambda_{T_c} \mathcal{L}_{T_c} + \lambda_{\Delta P} \mathcal{L}_{\Delta P}, \qquad (\lambda_{T_c} = 0.35,\; \lambda_{\Delta P} = 0.50)$$

---

### 5. Thiết lập thực nghiệm (Experimental Setup)

- **Tổng quan quy mô thực nghiệm (2 thế hệ V1–V2 | 2 Pretrain DFT + 11 cấu hình 5-Fold = 55 mô hình con):**
  - Toàn bộ dự án trải qua **2 đời dữ liệu và kiến trúc (V1 $\rightarrow$ V2)** gồm **4 cụm thí nghiệm huấn luyện** và **5 bài kiểm định vật lý**:
    1. *Tiền huấn luyện DFT (2 lần):* V1 (`pretrained_backbone_b200.pt`) và V2 (`pretrained_backbone_b200_v2.pt` trên dữ liệu ô mạng log đối xứng).
    2. *Mô hình chính & Ngưỡng cắt (2 cấu hình $\times$ 5 Fold = 10 model con):* Full Dual-Stream V1 và Full Dual-Stream V2 (+ Gated FiLM có mặt nạ $m$ & $\Delta P$ Loss), kèm so sánh ngưỡng `0.50` vs. *Nested OOF*.
    3. *Đối chứng thành phần kiến trúc (6 cấu hình $\times$ 5 Fold = 30 model con):* 3 biến thể (`Global MLP`, `Element Transformer`, `Dual-Stream`) lặp lại độc lập trên cả V1 và V2.
    4. *Ma trận đối chứng nhân tố $2 \times 2$ công bằng V2 (3 cấu hình bổ sung $\times$ 5 Fold = 15 model con + dùng lại Full V2):* Tách bạch `DFT Pretrain` $\times$ `Pairwise` $\Delta P$ `Loss` trên cùng siêu tham số.
    5. *Bộ 5 kiểm định vật lý & ổn định (`verify_model_v2_stability.ipynb`):* Ổn định 5-Fold, độ nhạy áp suất $\Delta P$ (2.035 cặp), bất biến hoán vị (256 chất), đường cong $T_c(P)$ kinh điển và phân tích Top-10 sai số lớn nhất.
  - *Ghi chú trình bày:* Các bảng số liệu bên dưới báo cáo chi tiết trên thế hệ hoàn chỉnh **V2** (7 cấu hình 5-Fold = 35 model con + 1 Pretrain DFT V2).
- **Cấu hình siêu tham số:**
  - *Kiến trúc mạng chung:* $d = 256$, $N_L = 6$ tầng Transformer, $H = 8$ đầu chú ý.
  - *Stage 1 — Pretrain DFT (`01_pretrain_b200.ipynb`):* `AdamW` ($\text{lr} = 8 \times 10^{-4}$, weight decay $10^{-2}$), `CosineAnnealingLR`, batch size `1024`, `220` epochs, dropout `0.15` (Val Loss tốt nhất đạt `0.2002`).
  - *Thí nghiệm A — Đối chứng Thành phần Kiến trúc (`03_ablation_study_b200.ipynb`):* So sánh 3 chế độ mạng (`Global MLP` vs. `Element Transformer` vs. `Dual-Stream`) từ khởi tạo ngẫu nhiên, không $\Delta P$ Loss (`batch_size=1024`, `100` epochs, $\text{lr} = 7 \times 10^{-4}$, dropout `0.20`).
  - *Thí nghiệm B — Ma trận Đối chứng Nhân tố $2 \times 2$ Công bằng (`02_finetune_5fold_b200.ipynb` & `run_factorial_ablation_2x2_v2.ipynb`):* Toàn bộ 4 tổ hợp (`DFT Pretrain` $\in \{\text{Tắt, Bật}\}$ $\times$ `Pairwise` $\Delta P$ `Loss` $\in \{0.0, 0.50\}$) dùng **đồng nhất tuyệt đối một bộ siêu tham số**: `batch_size=512`, `pair_batch_size=128`, `120` epochs, $\text{lr}_{\text{base}} = 4 \times 10^{-4}$, hệ số nhân tốc độ học nhánh Gated FiLM $\times 2.0$ ($\text{lr}_{\text{FiLM}} = 8 \times 10^{-4}$), weight decay $10^{-2}$, dropout `0.20`, $\lambda_{T_c} = 0.35$, $\alpha_P = 1.50$, `seed=42`.
- **Hạ tầng tính toán & Hiệu năng thực thi trên NVIDIA B200:**
  - Huấn luyện với độ chính xác hỗn hợp **`bfloat16`** trên GPU **NVIDIA B200 (192 GB HBM3e)** qua Modal Cloud, nạp toàn bộ tensor dữ liệu trực tiếp lên VRAM:
    - *Pretrain DFT (220 epochs trên 54.816 chất):* `172.35s` GPU thuần (chi phí `\$0.35`).
    - *Fine-tune 5-Fold Full V2:* `446.24s` GPU thuần (`\$0.85`).
    - *Đối chứng kiến trúc 3 biến thể $\times$ 5 Fold:* `485.76s` GPU thuần (`\$0.91`).
    - *Đối chứng nhân tố $2 \times 2$ bổ sung (15 chu trình Fold):* `~1.213s` tính phí (`\$2.21`).
    - *Tổng chi phí đám mây toàn dự án (kể cả thử nghiệm):* chỉ **`\$7.06 USD`**, được giám sát tự động bởi lớp `ModalBudgetGuard`.
- **Hệ thống chỉ số đánh giá không rò rỉ:**
  1. *Phân loại đa nhãn:* **Record-level Macro/Micro-F1** (25.838 bản ghi OOF) và **Formula-level Macro/Micro-F1** (gom trung bình xác suất theo 4.872 công thức duy nhất). Ngưỡng OOF (khi kiểm thử) được dò lồng nhau (*nested 4-train-fold $\rightarrow$ 1-val-fold*) trên lưới 71 điểm $[0.15, 0.85]$.
  2. *Hồi quy $T_c$:* **RMSE** trên $\ln(1 + T_c)$ và **MAE (Kelvin)** trên 24.918 bản ghi an toàn.
  3. *Độ nhạy vật lý áp suất Out-of-Fold (trên 2.035 cặp đa áp suất):* Tỷ lệ cặp có phản ứng ($|\Delta \hat{T}_c| > 0.1\text{ K}$), độ chính xác đoán đúng chiều tăng/giảm và hệ số tương quan **Pearson $r(\Delta T_c, \Delta \hat{T}_c)$** trên 1.351 cặp có biến thiên thực nghiệm đáng kể ($|\Delta T_c| \ge 2.0\text{ K}$).

---

### 6. Kết quả thực nghiệm (Experimental Results)

#### 6.1. Đối chứng Thành phần Kiến trúc: Vi mô vs. Vĩ mô vs. Hai luồng

#### Bảng 2A: Đóng góp của từng luồng biểu diễn (5-Fold StratifiedGroupKFold, không Pretrain, không $\Delta P$, ngưỡng 0.50)
| Biến thể kiến trúc | Record Macro-F1 | Record Micro-F1 | Formula Macro-F1 | Formula Micro-F1 | $\ln(1+T_c)$ RMSE | $T_c$ MAE (K) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **A1. Global Composition MLP** *(Chỉ luồng vĩ mô 22 đặc trưng)* | 0.8734 | 0.8824 | 0.7747 | 0.7871 | 0.9746 | 15.73 |
| **A2. Element Transformer** *(Chỉ luồng vi mô + Stoich. Pooling)* | 0.9164 | 0.9153 | 0.8345 | 0.8286 | 0.9338 | **14.17** |
| **A3. Dual-Stream Network** *(Kết hợp Vi mô + Vĩ mô)* | **0.9182** | **0.9189** | **0.8379** | **0.8349** | **0.9008** | **14.17** |

- **Phân tích Bảng 2A:** Thay thế MLP thống kê toàn cục (A1) bằng *Element Transformer* (A2) tạo ra bước nhảy vọt **+5.98 điểm % Formula Macro-F1** (`0.7747` $\rightarrow$ `0.8345`) và giảm mạnh sai số $T_c$ MAE **-1.56 K** (`15.73` $\rightarrow$ `14.17 K`), chứng minh các mẫu tương tác cặp nguyên tố cục bộ là chìa khóa nhận dạng họ siêu dẫn. Kết hợp cả hai luồng (A3) tiếp tục nâng đồng loạt cả 4 chỉ số F1 và giảm sâu $\ln(1+T_c)$ RMSE từ `0.9338` xuống **`0.9008`**.

---

#### 6.2. Ma trận Đối chứng Nhân tố $2 \times 2$ Công bằng: Tách bạch DFT Pretrain & Pairwise $\Delta P$ Loss

#### Bảng 2B: Kết quả đối chứng nhân tố $2 \times 2$ trên kiến trúc `Dual-Stream` (đồng nhất tuyệt đối siêu tham số `batch=512, 120 epochs, lr=4e-4`, ngưỡng 0.50)
| Mã | Tổ hợp nhân tố ($2 \times 2$) | Record Macro-F1 | Record Micro-F1 | Formula Macro-F1 | Formula Micro-F1 | $\ln(1+T_c)$ RMSE | $T_c$ MAE (K) | Phản ứng $\Delta P$ (%) | Đúng chiều $\Delta P$ (%) | Pearson $r(\Delta T_c)$ |
| :-: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **F1** | Không Pretrain \| Không $\Delta P$ Loss | 0.9137 | 0.9158 | **0.8365** | **0.8324** | 0.9079 | 14.55 | 68.60% | 52.11% | 0.2011 |
| **F2** | Không Pretrain \| **+ Pairwise $\Delta P$ Loss** | **0.9160** | **0.9191** | 0.8333 | 0.8301 | 0.9225 | 15.02 | **90.66%** | 56.18% | 0.3190 |
| **F3** | **+ DFT Pretrain** \| Không $\Delta P$ Loss | 0.9108 | 0.9104 | 0.8338 | 0.8310 | **0.9066** | **14.28** | 70.76% | 46.11% | 0.1136 |
| **F4** | **+ DFT Pretrain \| + Pairwise $\Delta P$ Loss** *(Full V2 — Triển khai)* | 0.9115 | 0.9158 | 0.8308 | 0.8285 | 0.9738 | 15.39 | 88.50% | **57.59%** | **0.4193** |
| *F4-OOF* | *Full V2 + Dò ngưỡng Nested OOF (Đối chiếu)* | *0.9040* | *0.9091* | *0.7736* | *0.8229* | *0.9594\** | *15.27\** | *88.50%* | *57.59%* | *0.4193* |

*(\*Ghi chú: Hàng F4-OOF tính trung bình chỉ số qua từng Fold thay vì gộp toàn cục OOF).*

- **Ba phát hiện khoa học trọng tâm từ Ma trận Nhân tố $2 \times 2$ (Bảng 2B):**
  1. **Hiệu quả thực sự của Tiền huấn luyện DFT lên hồi quy $T_c$ tĩnh (`F1` vs. `F3`):** Khi kiểm soát đồng nhất siêu tham số và chưa áp ràng buộc đạo hàm áp suất, việc khởi tạo từ backbone DFT Pretrain (54.816 hợp chất) **giúp hạ sai số $T_c$ MAE từ `14.55 K` xuống mức thấp nhất toàn bảng là `14.28 K` (`-0.27 K`)** cùng $\ln(1+T_c)$ RMSE thấp nhất (**`0.9066`**). Trong khi đó, phân loại 12 họ vốn đã đạt ngưỡng bão hòa cao (`~0.911–0.916` Record F1, `~0.831–0.836` Formula F1) do giới hạn giao thoa hệ nguyên tố DFT–NIMS (`58.29%`).
  2. **Sự đánh đổi Pareto giữa Sai số Điểm tĩnh và Độ nhạy Vật lý Áp suất (`F1/F3` vs. `F2/F4`):** Khi không có `Pairwise` $\Delta P$ `Loss` (`F1`, `F3`), mô hình tối ưu hóa MAE trung bình trên 93.7% mẫu thiếu áp suất bằng cách ghi nhớ một mức $T_c$ phẳng theo công thức, dẫn đến độ chính xác đoán chiều biến thiên áp suất chỉ đạt `46.11%–52.11%` (tương đương đoán ngẫu nhiên 50%) và $r \le 0.2011$. Bổ sung `Pairwise` $\Delta P$ `Loss` buộc cổng Gated FiLM phải mở độ nhạy theo $P$ (tỷ lệ phản ứng đạt `88.50%–90.66%`), đổi lại mức tăng nhẹ `~0.47–1.11 K` trên MAE toàn cục.
  3. **Hiệu ứng cộng hưởng (Synergy) giữa Tri thức Cấu trúc DFT và Pairwise $\Delta P$ Loss (`F2` vs. `F4`):** Đáng chú ý nhất, khi kết hợp **đồng thời** DFT Pretrain và Pairwise $\Delta P$ Loss ở mô hình triển khai **F4 (Full V2)**, tương quan biến thiên áp suất **Pearson $r(\Delta T_c)$ tăng vọt lên `0.4193`** — cao hơn **+31.4%** so với chỉ dùng $\Delta P$ Loss không Pretrain (`0.3190`) và gấp **3.69 lần** so với chỉ Pretrain không $\Delta P$ Loss (`0.1136`), đồng thời đạt độ chính xác chiều cao nhất (**`57.59%`**). Về mặt vật lý, giai đoạn Pretrain DFT đã dạy mạng mã hóa **thể tích ô mạng, mật độ khối và độ dị hướng tinh thể ($\ln(c/a), \ln(b/a)$)** — những đại lượng quyết định trực tiếp **độ chịu nén cấu trúc (structural compressibility)**, tạo không gian đặc trưng nền lý tưởng để Gated FiLM học quy luật dịch chuyển $T_c(P)$.

---

#### 6.3. Hiệu năng phân loại chi tiết trên 12 họ siêu dẫn & Độ ổn định 5-Fold

#### Bảng 3: Hiệu năng phân loại từng họ của mô hình triển khai Full V2 (25.838 bản ghi / 4.872 công thức)
| Họ siêu dẫn | Số bản ghi | Số công thức duy nhất | Record F1 (Ngưỡng 0.50 — Triển khai) | Formula F1 (Ngưỡng 0.50 — Triển khai) | Ngưỡng OOF tham khảo | Record F1 (Nested OOF) |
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

- **Độ ổn định qua 5 Fold (Ngưỡng chuẩn 0.50):** Qua 5 Fold độc lập, mô hình đạt độ đồng đều cao với Record Macro-F1 **`0.9098 ± 0.0199`**, Record Micro-F1 **`0.9165 ± 0.0226`**, Formula Micro-F1 **`0.8281 ± 0.0168`** và sai số $T_c$ MAE **`15.27 ± 3.14 K`** (dao động từ `12.25 K` ở Fold 2 tới `21.03 K` ở Fold 0 — nơi gom cụm các hợp chất đo lặp lại dày đặc). Ngưỡng chuẩn `0.50` vượt trội rõ rệt so với ngưỡng dò Nested OOF trên Formula Macro-F1 (`0.8308` so với `0.7736`), do đó được chọn làm cấu hình mặc định khi triển khai.

---

#### 6.4. Kiểm định Vật lý: Bất biến Hoán vị, Chế độ Mặt nạ $m \in \{0, 1\}$ & Đường cong Áp suất

1. **Tính bất biến hoán vị nguyên tố tuyệt đối:** Kiểm thử xáo trộn ngẫu nhiên thứ tự nguyên tố trên **256 hợp chất đa nguyên tố**, sai lệch xác suất phân loại tối đa chỉ là **`1.5 × 10⁻⁷`** và sai lệch $\ln(1+T_c)$ tối đa là **`9.5 × 10⁻⁷`** (nhỏ hơn ngưỡng $10^{-4}$ hàng trăm lần).
2. **Kiểm chứng trên các chất siêu dẫn kinh điển — Vai trò quyết định của cờ mặt nạ $m \in \{0, 1\}$:**
   - Với vật liệu siêu dẫn **áp suất thường** (chế độ nền $m = 0$), tổ hợp 5-Fold V2 dự đoán sát giá trị thực nghiệm kinh điển và nhận dạng đúng toàn bộ tổ hợp đa họ phức tạp:

#### Bảng 4A: Kiểm chứng suy luận tổ hợp 5-Fold V2 trên các vật liệu siêu dẫn tiêu biểu
| Hợp chất kiểm thử | Điều kiện & Chế độ cổng FiLM | Họ siêu dẫn nhận dạng (Ngưỡng 0.50) | $T_c$ dự đoán (5-Fold $\mu \pm \sigma$) | Giá trị thực nghiệm tham chiếu |
| :--- | :--- | :--- | :---: | :---: |
| **$\text{MgB}_2$** | $0\text{ GPa}$, Nền áp suất thường ($m=0$) | `Alloys`, `Borides` | **38.48 ± 3.29 K** | ~39.0 K *(Nagamatsu et al., 2001)* |
| **$\text{LaFeAsO}_{1-x}\text{F}_x$** ($x=0.15$) | $0\text{ GPa}$, Nền áp suất thường ($m=0$) | `Oxides`, `Pnictides`, `Iron-pnictides`, `Fluorides` | **27.48 ± 1.48 K** | ~26.0 – 28.0 K *(Kamihara et al., 2008)* |
| **$\text{Nb}_3\text{Sn}$** | $0\text{ GPa}$, Nền áp suất thường ($m=0$) | `Alloys` | **20.03 ± 4.21 K** | ~18.3 K |
| **$\text{YBa}_2\text{Cu}_3\text{O}_7$** | $0\text{ GPa}$, Nền áp suất thường ($m=0$) | `Oxides`, `Cuprates` | **70.87 ± 8.71 K** | ~60 – 92 K *(tùy mức bão hòa $\text{O}_{7-\delta}$)* |
| **$\text{FeSe}$** | $0\text{ GPa}$ ($m=1$) $\rightarrow$ $10\text{ GPa}$ ($m=1$) | `Chalcogenides`, `Iron-chalcogenides` | **6.68 ± 0.75 K** $\rightarrow$ **19.62 ± 2.34 K** | ~8.5 K (0 GPa) $\rightarrow$ tăng mạnh khi nén |
| **$\text{LaH}_{10}$** | Xả áp $0\text{ GPa}$ ($m=1$) $\rightarrow$ $170\text{ GPa}$ ($m=1$) | `Alloys`, `Hydrides` | **1.58 ± 0.55 K** $\rightarrow$ **112.41 ± 21.27 K** | Mất siêu dẫn ở 0 GPa; $T_c$ cao ở >150 GPa |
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

#### 6.5. Giải thích Mô hình (Explainable AI) & Kiến trúc Phần mềm Client–Server V2
- **Giải thích mô hình hai cấp độ:** Trích xuất trực tiếp từ tổ hợp 5-Fold: (1) trọng số **Stoichiometric Attention Pooling** chỉ ra mức đóng góp của từng nguyên tố vào vector hợp chất, và (2) ma trận nhiệt **Element Self-Attention** ($L \times L$, trung bình trên 8 đầu $\times$ 5 Fold ở tầng Transformer cuối) làm nổi bật các cặp tương tác hóa học đặc trưng (như $\text{Cu–O}$, $\text{Fe–As}$, $\text{Fe–Se}$, mạng $\text{La–H}$).
- **Các chức năng mới của hệ thống triển khai V2 ([project_1_backend_api](file:///c:/Users/Akama%20Asumi/Documents/Nerissa%20Roventcroft/ai_prj/supercon_pattern-recognition/project_1_backend_api) & [project_2_frontend_ui](file:///c:/Users/Akama%20Asumi/Documents/Nerissa%20Roventcroft/ai_prj/supercon_pattern-recognition/project_2_frontend_ui)):**
  1. **FastAPI Backend V2 (`v2.0.0`):**
     - Quản lý vòng đời nạp sẵn 5 mô hình Fold V2 lên GPU/CPU qua `asynccontextmanager`; cung cấp 4 endpoints `/health`, `/metadata`, `/predict`, `/predict/batch`.
     - Tích hợp cờ **`is_pressure_explicitly_measured`** điều khiển mặt nạ $m$ của Gated FiLM tại $0\text{ GPa}$ và cơ chế phân giải ngưỡng 3 tầng ưu tiên (`Custom Override` $>$ `Nested OOF` $>$ `Default 0.50`).
     - Trả về đầy đủ độ lệch chuẩn bất định giữa 5 Fold cho cả xác suất 12 họ (`probability_std_across_folds`) lẫn $T_c$ (`predicted_tc_kelvin_std` & `fold_tc_kelvin_values`).
     - Suy luận lô vector hóa `512` mẫu/mini-batch (tối đa `5.000` hợp chất/request), cô lập lỗi phân tích cú pháp từng dòng mà không làm gián đoạn toàn bộ lô.
  2. **Streamlit Frontend V2 (3 phân hệ trực quan):**
     - *Tab 1 — Phân tích & Giải thích đơn hợp chất:* Tích hợp 8 preset vật liệu kinh điển, công tắc kích hoạt cổng Gated FiLM tại $0\text{ GPa}$, biểu đồ xác suất 12 họ kèm vạch ngưỡng cắt, biểu đồ độ đồng thuận $T_c$ qua 5 Fold, bảng trọng số Pooling và Heatmap Self-Attention.
     - *Tab 2 — Sàng lọc thông lượng cao (Batch Screening):* Hỗ trợ nhập danh sách văn bản hoặc tải tệp CSV quy mô lớn tới **100.000 dòng** (tự động nhận diện cột công thức, `variables`, áp suất và `pressure_known_mask`), tự động chia chunk `2.000` mẫu/request kèm thanh tiến trình và xuất báo cáo `superconductor_batch_predictions_v2.csv`.
     - *Tab 3 — Tổng quan kiến trúc & Siêu dữ liệu trực tiếp:* Đối chiếu bảng kết quả 5-Fold V2 và đồng bộ cấu hình thời gian thực từ `/metadata`.

---

### 7. Thảo luận & Phân tích Lỗi / Hạn chế (Discussion & Limitations)

1. **Khoảng cách Record-level vs. Formula-level (~8.1 điểm % Macro-F1):** Khoảng chênh lệch ổn định giữa Record Macro-F1 (`0.9115–0.9182`) và Formula Macro-F1 (`0.8308–0.8379`) là bằng chứng định lượng rõ ràng cho thấy đánh giá truyền thống không gom nhóm theo công thức sẽ đánh giá quá mức khả năng tổng quát hóa sang hệ vật liệu mới.
2. **Vì sao Ngưỡng chuẩn `0.50` vượt trội Ngưỡng dò OOF ở cấp công thức?** Do ràng buộc chống rò rỉ `GroupKFold`, toàn bộ `1.649` bản ghi $\text{MgB}_2$ (`Borides`) hoặc `1.086` bản ghi $\text{FeSe}$ (`Iron-chalcogenides`) tập trung vào một Fold duy nhất, làm phân phối tần suất lớp ở cấp bản ghi lệch khỏi phân phối đều ở cấp công thức duy nhất. Ngưỡng OOF tối ưu theo số dòng bản ghi bị kéo lệch (ví dụ `Chalcogenides` hạ xuống `0.258`, `Iron-pnictides` đẩy lên `0.760`), gây giảm Formula Macro-F1 khi đánh giá mỗi công thức một phiếu ngang nhau.
3. **Phân tích 10 mẫu sai số $T_c$ lớn nhất Out-of-Fold (Nhiễu trích xuất văn헌 trong NIMS SuperCon2):**
   - Kiểm tra trực tiếp 10 bản ghi có sai số tuyệt đối lớn nhất (`verify_model_v2_stability.ipynb`, sai số `321–339 K`) cho thấy **toàn bộ 10 mẫu đều là các bản ghi khuyết áp suất có nhãn gốc ghi $T_c \in [330, 350]\text{ K}$ cho các chất không siêu dẫn ở nhiệt độ phòng** như $\text{TiO}_2$ (`340 K`, mô hình dự đoán `1.25 K`), $\text{Ni}$ nguyên chất (`335 K`, mô hình dự đoán `7.37 K`), $\text{Co}_{0.05}\text{Cu}_{0.95}$ (`350 K`), $\text{BeF}_2$ (`343 K`). Đây thực chất là **nhiệt độ chuyển pha từ tính Curie/Néel hoặc chuyển pha cấu trúc** bị công cụ NLP của bộ dữ liệu gốc SuperCon2 trích nhầm thành $T_c$. Việc mô hình dự đoán $T_c$ thấp cho các mẫu này phản ánh mô hình đã học đúng quy luật vật lý thay vì học nhiễu, đồng thời giải thích một phần đáng kể phần nền của chỉ số MAE ~14–15 K.
4. **Các giới hạn kỹ thuật cố hữu:**
   - *Mù cấu trúc hình học không gian 3D (Polymorphism Blindness):* Không phân biệt được hai pha tinh thể đa hình có cùng công thức hóa học, và giảm biên độ cực đại của các siêu hydride như $\text{LaH}_{10}$ (~118 K dự đoán so với ~250 K thực nghiệm ở pha lập phương tâm mặt $Fm\bar{3}m$ trên 170 GPa) do trong tập dữ liệu tồn tại nhiều pha hydride áp suất thấp hơn có cùng hệ nguyên tố.
   - *Độ lệch miền DFT ($0\text{ K}$) – Thực nghiệm:* Chỉ 58.29% hệ nguyên tố giao nhau và thiếu các đặc trưng động lực học mạng tinh thể (phổ phonon, mật độ trạng thái mức Fermi $N(E_F)$).
   - *Độ thưa dữ liệu điều chế:* 93.71% mẫu thiếu áp suất và 4.231 dòng biến pha tạp không ghi trị số cụ thể phải dùng hằng số đại diện $x = 0.05$.

---

### 8. Kết luận & Hướng phát triển (Conclusion & Future Work)
- Bài báo đã xây dựng trọn vẹn khung nhận dạng mẫu vật liệu siêu dẫn chống rò rỉ dữ liệu từ công thức hóa học: từ kiểm toán và khử nhiễm độc nhãn dữ liệu V2, thiết kế mạng hai luồng bất biến hoán vị tích hợp điều chế áp suất Gated FiLM + Pairwise $\Delta P$ Loss, kiểm chứng chặt chẽ bằng ma trận đối chứng nhân tố $2 \times 2$ trên GPU NVIDIA B200, cho tới triển khai hệ thống phần mềm Client–Server V2 hoàn chỉnh.
- **Hướng phát triển:** (1) Tích hợp biểu diễn đồ thị tinh thể 3D (*CGCNN / ALIGNN*) cho giai đoạn sàng lọc tinh; (2) Tiền huấn luyện trên cơ sở dữ liệu hằng số ghép nối electron–phonon ($\lambda_{\text{ep}}, \omega_{\log}$); (3) Lọc bán tự động nhiễu nhãn chuyển pha từ tính >300 K trong SuperCon2 và hiệu chỉnh khoảng tin cậy (*Conformal Prediction*) trên độ lệch chuẩn 5-Fold.

---

### Danh mục Hình & Bảng chuẩn bị cho Paper
- **Hình 1:** Tổng quan phân phối dữ liệu hai giai đoạn DFT & NIMS (`src/eda_two_stage_overview.png` — *đã có*).
- **Hình 2:** Chẩn đoán chuyên sâu & Kiểm định hậu tiền xử lý V2 (`data/final_data/deep_diagnostic_eda_overview.png` & `data/final_data/v2/audit_cleaned_datasets_v2.png` — *đã có*).
- **Hình 3:** Sơ đồ kiến trúc `DualStreamSuperconductorNetwork` + `GatedPressureConditioningFiLM` *(vẽ từ sơ đồ Mermaid mục 4)*.
- **Hình 4:** Đường cong hội tụ quá trình Pretrain DFT 220 epochs (`src/train/01_pretrain_b200.ipynb` — *đã có output trong notebook*).
- **Hình 5:** Biểu đồ so sánh Ma trận đối chứng $2 \times 2$ (đánh đổi $T_c$ MAE vs. Pearson $r(\Delta T_c)$) và F1-score 12 họ siêu dẫn *(vẽ từ số liệu Bảng 2B & Bảng 3)*.
- **Hình 6:** Bản đồ nhiệt Element Self-Attention (`src/train/04_evaluation_and_plots_local.ipynb`) và Đường cong quét áp suất $T_c(P) \pm 1\sigma$ (Bảng 4B).
- **Hình 7:** Giao diện hệ thống sàng lọc và giải thích mô hình Streamlit V2 (`ui_image/Screenshot_20261129_200719.png` — *đã có*).

---
---

## PHẦN II: KHUNG SƯỜN 18 SLIDE BÁO CÁO (15–20 PHÚT — ĐÃ ĐIỀN SỐ LIỆU V2 & 2×2)

---

### Slide 1 — Trang bìa
- **Trên slide:**
  - **Hệ Thống Nhận Dạng Mẫu Họ Vật Liệu Siêu Dẫn & Dự Đoán Nhiệt Độ Tới Hạn ($T_c$)**
  - *Kiến trúc Mạng Hai Luồng (Dual-Stream Transformer) Kết Hợp Điều Chế Áp Suất Gated FiLM*
  - Môn học: Nhận dạng mẫu (Pattern Recognition) | Nhóm thực hiện: `[Tên các thành viên]` | GVHD: `[Tên giảng viên]`
- **Lời dẫn:** Giới thiệu đề tài nhận dạng mẫu học sâu trên dữ liệu vật liệu lượng tử DFT và thực nghiệm NIMS SuperCon2 nhằm phân loại đa nhãn 12 họ siêu dẫn và dự đoán nhiệt độ tới hạn $T_c$ có điều kiện áp suất.

### Slide 2 — Động lực & Bài toán thực tế
- **Trên slide:**
  - **Đầu vào:** Công thức hóa học bất kỳ (kèm biến pha tạp $x, y, \delta$) + Áp suất thí nghiệm $P$ (`0 – 500 GPa`).
  - **Đầu ra đa nhiệm (Multi-task):**
    1. Phân loại **đa nhãn 12 họ siêu dẫn** (`Cuprates`, `Iron-pnictides`, `Hydrides`, `Borides`...).
    2. Hồi quy **nhiệt độ tới hạn $T_c$ (Kelvin)** kèm khoảng bất định $\mu \pm \sigma$ qua 5 Fold.
  - **Mục tiêu:** Sàng lọc thông lượng cao hàng chục nghìn công thức ứng viên trước khi tổng hợp thực nghiệm đắt đỏ.
- **Bố cục:** Trái: Sơ đồ Input $\rightarrow$ Dual-Stream AI $\rightarrow$ 2 Outputs. Phải: Ví dụ dự đoán thực tế của hệ thống cho $\text{MgB}_2$ (`38.48 K` vs thực tế `39 K`) và $\text{LaFeAsO}_{0.85}\text{F}_{0.15}$ (`27.48 K` vs thực tế `26–28 K`).

### Slide 3 — Ba thách thức cốt lõi dưới góc nhìn Nhận dạng mẫu
- **Trên slide:**
  1. **Tập hợp bất biến hoán vị & Tỷ lượng liên tục:** $\text{YBa}_2\text{Cu}_3\text{O}_7 \equiv \text{O}_7\text{Cu}_3\text{Ba}_2\text{Y}$ — tập hợp có trọng số mol, không phải chuỗi từ tuần tự.
  2. **Đa nhãn lồng nhau & Hiệu ứng áp suất thưa:** `Cuprates` $\subset$ `Oxides` (100%); $T_c$ biến thiên mạnh theo $P$ nhưng **93.71% dữ liệu lịch sử khuyết $P$**.
  3. **Bẫy rò rỉ dữ liệu cấp công thức (Formula-Level Leakage):** Riêng $\text{MgB}_2$ lặp lại **1.649 lần (6.25%)**, $\text{FeSe}$ **1.086 lần** — chia ngẫu nhiên theo dòng sẽ dẫn tới "học vẹt".

### Slide 4 — Tổng quan nguồn dữ liệu hai giai đoạn
- **Trên slide:**
  - **Stage 1 (Pretrain — Lý thuyết lượng tử DFT):** Materials Project — `72.640` $\rightarrow$ **`54.816`** hợp chất đơn trị (5 mục tiêu năng lượng & cấu trúc ô mạng).
  - **Stage 2 (Fine-tune — Thực nghiệm):** NIMS SuperCon2 — `40.324` $\rightarrow$ **`25.838`** bản ghi sạch (**`4.872`** công thức chuẩn hóa duy nhất, **`2.351`** hệ nguyên tố).
- **Bố cục:** Đặt hình `eda_two_stage_overview.png` chiếm 65% diện tích slide.

### Slide 5 — Chẩn đoán dữ liệu chuyên sâu: Phát hiện "Nhiễm độc nhãn"
- **Trên slide:**
  - **Phát hiện 1 — Nhiễm độc 0 GPa ở Hydrides:** **249 mẫu Hydrides** có $T_c \ge 50\text{ K}$ (lên tới `326 K` như $\text{YH}_{10}, \text{LaH}_{10}$) nhưng thiếu áp suất $\rightarrow$ Gán mặc định $P=0$ sẽ dạy sai vật lý!
  - **Phát hiện 2 — Mâu thuẫn & Nhiễu văn헌:** **318 công thức** mâu thuẫn nhãn họ giữa các bài báo; một số bản ghi bị công cụ NLP gốc trích nhầm nhiệt độ Curie từ tính (`330–350 K` của $\text{Ni}, \text{TiO}_2$) thành $T_c$.
  - **Phát hiện 3 — Khoảng cách miền (Domain Gap):** **58.29%** hệ nguyên tố thực nghiệm NIMS xuất hiện trong tập DFT ($Z \le 94$).
- **Bố cục:** Hình `deep_diagnostic_eda_overview.png` bên phải + 3 hộp điểm nhấn bên trái.

### Slide 6 — Quy trình Tiền xử lý V2 & Kiểm định Zero-Leakage
- **Trên slide:**
  - **Unified Formula Parser V2:** Bung ngoặc đệ quy, sửa `115` lỗi nhân ngầm (`1-2x`), chuẩn hóa tổng mol $= 1.0$ ($Z \le 94, L_{\max} = 10$).
  - **Chuẩn hóa vật lý V2:** Khử đa hình DFT theo $\min E_{\text{form}}$; dùng log đối xứng cắt phân vị cho $\ln(c/a), \ln(b/a)$ (giảm Z-score cực đại từ `16.74` $\rightarrow$ `4.83`); khóa mặt nạ `tc_pressure_safe_mask` (**24.918** mẫu an toàn).
  - **5-Fold StratifiedGroupKFold:** Gom nhóm cứng theo `canonical_formula` $\rightarrow$ **0 công thức rò rỉ chéo Fold**, trích xuất **2.035 cặp đa áp suất**.
- **Bố cục:** Đặt hình `audit_cleaned_datasets_v2.png`.

### Slide 7 — Kiến trúc tổng thể: `DualStreamSuperconductorNetwork` (V2)
- **Trên slide:**
  - Hợp nhất **tương tác cặp nguyên tố cục bộ (Vi mô)** và **thống kê hóa lý toàn hợp chất (Vĩ mô)**.
  - **Tách nhánh có chủ đích vật lý:**
    - **Phân loại 12 họ** $\leftarrow$ Biểu diễn hóa học **bất biến áp suất** $\mathbf{h}$.
    - **Hồi quy $\ln(1+T_c)$** $\leftarrow$ Biểu diễn **điều chế áp suất Gated FiLM** $\tilde{\mathbf{h}}$.
- **Bố cục:** Sơ đồ kiến trúc lớn toàn màn hình (từ Mermaid mục 4).

### Slide 8 — Luồng Vi mô (Element Transformer) & Luồng Vĩ mô (Global Residual)
- **Trên slide:**
  - **Tự cài đặt tường minh từ đầu bằng PyTorch (`superconductor_architecture.py`):**
    - *Token nguyên tố ($d=256$):* Embedding $Z$ + 11 thuộc tính bảng tuần hoàn (Z-score) + Tỷ lượng kép $[f_i, \ln(1+100f_i)]$.
    - *Luồng Vi mô:* 6 tầng Pre-LN Multi-Head Self-Attention (8 đầu, không Positional Encoding, mask đệm 2 chiều) + **Stoichiometric Attention Pooling** ($+0.5\ln f_i$).
    - *Luồng Vĩ mô:* 22 đặc trưng thống kê (11 trung bình + 11 độ lệch chuẩn trọng số mol) qua 2 khối Residual MLP.

### Slide 9 — Khối Điều chế Áp suất Gated FiLM & Pairwise $\Delta P$ Loss
- **Trên slide:**
  - **Gated FiLM có mặt nạ trạng thái $m \in \{0, 1\}$ và cổng nhạy hợp chất $\mathbf{g}(\mathbf{h})$:**
    $$\tilde{\mathbf{h}} = \mathbf{h} \odot \big(1 + m \cdot \mathbf{g}(\mathbf{h}) \odot \tanh(\boldsymbol{\gamma}(P))\big) + m \cdot \mathbf{g}(\mathbf{h}) \odot \boldsymbol{\beta}(P)$$
  - Khi mẫu khuyết áp suất / ở nền áp suất thường ($m = 0$) $\Rightarrow \tilde{\mathbf{h}} \equiv \mathbf{h}$ bảo toàn nguyên vẹn.
  - **Pairwise $\Delta P$ Loss** trên **2.035 cặp** cùng công thức khác áp suất ($\Delta P \ge 0.5\text{ GPa}$): ép mô hình học trực tiếp độ chênh $\Delta T_c = T_c(P_b) - T_c(P_a)$ thay vì học đường tắt từ tên công thức.

### Slide 10 — Huấn luyện Hai Giai đoạn & Khai thác GPU NVIDIA B200
- **Trên slide:**
  - **Stage 1 — Pretrain DFT (54.816 chất, 220 epochs):** Smooth-L1 5 thuộc tính lượng tử + **Masked Element Modeling** (Val Loss `0.2002` trong **172s** trên B200).
  - **Stage 2 — Fine-tune 5-Fold NIMS (120 epochs):** $\mathcal{L}_{\text{cls}} + 0.35\mathcal{L}_{T_c} + 0.50\mathcal{L}_{\Delta P}$, trọng số chống học tủ $w_n \propto 1/\sqrt{N(c_n)}$, tốc độ học nhánh áp suất $\times 2.0$.
  - **Hiệu năng NVIDIA B200 (BF16 Tensor Core):** Nạp trọn bộ tensor lên VRAM, chạy trọn vẹn **2 đời V1–V2 (2 lần Pretrain DFT + 11 cấu hình 5-Fold = 55 model con)** qua 4 cụm thí nghiệm với tổng chi phí chỉ **\$7.06 USD**.

### Slide 11 — Thí nghiệm 1: Đối chứng Thành phần Kiến trúc (Vi mô vs. Vĩ mô)
- **Trên slide:**
  - **Bảng đối chứng 3 luồng kiến trúc (5-Fold GroupKFold, ngưỡng 0.50):**
    - `1. Global Composition MLP`: Rec Macro-F1 `0.8734` | **Form Macro-F1 `0.7747`** | $T_c$ MAE `15.73 K`
    - `2. Element Transformer`: Rec Macro-F1 `0.9164` | **Form Macro-F1 `0.8345` (+5.98%)** | $T_c$ MAE `14.17 K`
    - `3. Dual-Stream Network`: **Rec Macro-F1 `0.9182`** | **Form Macro-F1 `0.8379`** | **RMSE `0.9008`** | **$T_c$ MAE `14.17 K`**
  - **Thông điệp:** Tương tác cặp nguyên tố qua Self-Attention tạo bước nhảy quyết định (+6% Formula F1, -1.56 K MAE); gộp hai luồng đạt biểu diễn hóa học tối ưu nhất.

### Slide 12 — Thí nghiệm 2: Ma trận Đối chứng Nhân tố $2 \times 2$ Công bằng
- **Trên slide:**
  - **Đồng nhất tuyệt đối siêu tham số (`batch=512, 120 epochs, lr=4e-4`):**
    | Tổ hợp $2 \times 2$ (`Dual-Stream`) | Form Macro-F1 | $T_c$ MAE (K) | Đúng chiều $\Delta P$ | Pearson $r(\Delta T_c)$ |
    | :--- | :---: | :---: | :---: | :---: |
    | **F1.** Không Pretrain \| Không $\Delta P$ | **0.8365** | 14.55 | 52.11% *(ngẫu nhiên)* | 0.2011 |
    | **F2.** Không Pretrain \| **+ $\Delta P$ Loss** | 0.8333 | 15.02 | 56.18% | 0.3190 |
    | **F3.** **+ DFT Pretrain** \| Không $\Delta P$ | 0.8338 | **14.28 (Tốt nhất)** | 46.11% | 0.1136 |
    | **F4.** **+ DFT Pretrain \| + $\Delta P$ (Full V2)** | 0.8308 | 15.39 | **57.59% (Cao nhất)** | **0.4193 (Cao nhất)** |
  - **3 Kết luận sắc bén:**
    1. **DFT Pretrain độc lập** hạ $T_c$ MAE tĩnh xuống thấp nhất (**`14.28 K`**).
    2. **Pairwise $\Delta P$ Loss** đổi nhẹ ~0.5–1.1 K MAE tĩnh để mở khóa độ nhạy áp suất (`88.5%–90.7%` cặp phản ứng).
    3. **Cộng hưởng DFT + $\Delta P$:** Tri thức thể tích/ô mạng từ DFT giúp Gated FiLM đẩy **Pearson $r(\Delta T_c)$ vọt lên `0.4193`** (+31.4% so với không Pretrain!).

### Slide 13 — Hiệu năng trên 12 Họ Siêu dẫn & Độ ổn định 5-Fold
- **Trên slide:**
  - Biểu đồ cột ngang Record F1 & Formula F1 của 12 họ (ngưỡng khuyến nghị `0.50` đạt Macro-F1 **`0.9115`** Record / **`0.8308`** Formula; ổn định 5-Fold: **`0.9098 ± 0.0199`**).
  - **Nhóm dẫn đầu (Record F1 > 0.96):** `Borides` (**`0.9806`**), `Iron-pnictides` (**`0.9616`**), `Pnictides` (**`0.9611`**).
  - **Nhóm khó nhất:** `Cuprates` (`0.7759` Record / `0.7554` Formula) do nằm lồng 100% trong `Oxides` và biến thiên oxy $\text{O}_{7-\delta}$.

### Slide 14 — Thí nghiệm 3: Bộ 5 Kiểm định Vật lý & Bất biến Hoán vị
- **Trên slide:**
  - **Bất biến hoán vị (256 chất xáo trộn):** Sai lệch tối đa **`1.5 × 10⁻⁷`** xác suất & **`9.5 × 10⁻⁷`** $\ln(1+T_c)$ (**Pass tuyệt đối**).
  - **Dự đoán chính xác các chất kinh điển ở nền áp suất thường ($m = 0$):**
    - $\text{MgB}_2$: **`38.48 ± 3.29 K`** *(thực nghiệm: 39.0 K)* — `Alloys, Borides`
    - $\text{LaFeAsO}_{0.85}\text{F}_{0.15}$: **`27.48 ± 1.48 K`** *(thực nghiệm: 26–28 K)* — `Oxides, Pnictides, Iron-pnictides, Fluorides`
    - $\text{Nb}_3\text{Sn}$: **`20.03 ± 4.21 K`** *(thực nghiệm: 18.3 K)* — `Alloys`
    - $\text{YBa}_2\text{Cu}_3\text{O}_7$: **`70.87 ± 8.71 K`** *(dải thực nghiệm $\text{O}_{6.5..7}$: 60–92 K)* — `Oxides, Cuprates`
  - **Đường cong quét áp suất Gated FiLM ($m = 1$, $0 \rightarrow 200\text{ GPa}$):** $\text{LaH}_{10}$ (`1.6 K` $\rightarrow$ **`118.1 K`**), $\text{YH}_6$ (`2.7 K` $\rightarrow$ **`95.3 K`**), $\text{H}_3\text{S}$ (`5.5 K` $\rightarrow$ **`83.3 K`**), $\text{FeSe}$ (`6.7 K` $\rightarrow$ **`33.7 K`**).

### Slide 15 — Giải thích Mô hình (Explainable AI): Bản đồ Nhiệt Tự chú ý Nguyên tố
- **Trên slide:**
  - Hình **Element Self-Attention Heatmap** ($L \times L$, trung bình 8 đầu $\times$ 5 Fold) & trọng số **Stoichiometric Attention Pooling**.
  - Mô hình tự động hội tụ sự chú ý vào các cặp liên kết quyết định cơ chế siêu dẫn (mặt phẳng $\text{Cu–O}$, lớp tứ diện $\text{Fe–As}$ / $\text{Fe–Se}$, khung lồng $\text{La–H}$) mà không cần lập trình luật hóa học cứng.

### Slide 16 — Hệ thống Triển khai Client–Server V2 (FastAPI + Streamlit)
- **Trên slide:**
  - **Project 1 — `FastAPI Backend V2`:** Suy luận tổ hợp 5-Fold, trả về bất định $\mu \pm \sigma$, công tắc điều khiển cổng Gated FiLM tại $0\text{ GPa}$ (`is_pressure_explicitly_measured`), 3 chế độ ngưỡng cắt & endpoint `/predict/batch` vector hóa (512 mẫu/mini-batch).
  - **Project 2 — `Streamlit UI V2` (3 Tab):**
    1. *Phân tích đơn chất:* 8 preset kinh điển, biểu đồ xác suất 12 họ, phân bố $T_c$ 5-Fold & Heatmap Attention.
    2. *Sàng lọc hàng loạt:* Tải tệp CSV tới **100.000 dòng**, tự động chia lô 2.000 mẫu/request & xuất CSV.
    3. *Kiến trúc & Siêu dữ liệu:* Đồng bộ trực tiếp với `/metadata`.
- **Bố cục:** Ảnh giao diện `ui_screenshot.png` + sơ đồ luồng HTTP REST.

### Slide 17 — Phân tích Lỗi Thực tế & Hạn chế Kỹ thuật (Limitations)
- **Trên slide:**
  1. **Phát hiện nhiễu nhãn gốc qua Top-10 lỗi lớn nhất:** Các điểm sai số >320 K thực chất là bản ghi nhiễu trong NIMS ($\text{Ni}, \text{TiO}_2$ bị trích nhầm nhiệt độ Curie `335–350 K` thành $T_c$, trong khi mô hình dự đoán hợp lý `1.25–7.37 K`).
  2. **Mù cấu trúc tinh thể 3D (Đa hình):** Chỉ đọc công thức nên chưa phân biệt được các pha tinh thể khác nhau (làm biên độ dự đoán $\text{LaH}_{10}$ dừng ở ~118 K thay vì đỉnh 250 K của riêng pha $Fm\bar{3}m$).
  3. **Domain Gap DFT ($0\text{ K}$) $\leftrightarrow$ Thực nghiệm:** Độ phủ hệ nguyên tố 58.29%; thiếu đặc trưng phổ phonon trực tiếp.
  4. **Khoảng cách Record F1 vs. Formula F1 (~8%):** Phản ánh độ khó thật khi ngoại suy sang hệ hợp chất chưa từng gặp.

### Slide 18 — Kết luận & Hướng phát triển
- **Trên slide:**
  - **Kết luận:** Hoàn thiện quy trình Nhận dạng mẫu vật liệu siêu dẫn từ kiểm toán dữ liệu chống rò rỉ, tự thiết kế mạng hai luồng bất biến hoán vị + Gated FiLM, chứng minh hiệu ứng cộng hưởng DFT + $\Delta P$ qua đối chứng nhân tố $2 \times 2$, tới triển khai ứng dụng sàng lọc hoàn chỉnh.
  - **Hướng phát triển:**
    - Kết hợp Graph Neural Networks 3D (*CGCNN / ALIGNN*) cho giai đoạn sàng lọc tinh có cấu trúc tinh thể.
    - Tiền huấn luyện trên dữ liệu tương tác electron–phonon ($\lambda_{\text{ep}}, \omega_{\log}$).
    - Lọc tự động nhiễu nhiệt độ Curie >300 K và hiệu chỉnh khoảng tin cậy (*Conformal Prediction*).
  - *Cảm ơn Thầy/Cô và các bạn đã lắng nghe! — Q&A.*

---

## PHẦN III: GHI CHÚ ĐỒNG BỘ MÃ NGUỒN NHỎ CHO NHÓM TRƯỚC KHI NỘP ĐỒ ÁN

1. **Cập nhật [README.md](file:///c:/Users/Akama%20Asumi/Documents/Nerissa%20Roventcroft/ai_prj/supercon_pattern-recognition/README.md) ở thư mục gốc:** Tệp `README.md` hiện vẫn đang hiển thị số liệu của bản V1 cũ (`26.371` bản ghi, Macro-F1 `0.8733`, MAE `14.73 K`). Nhóm nên chép Bảng 1, Bảng 2A và Bảng 2B ở trên sang `README.md` để đồng bộ 100% với code V2 và bài báo.
2. **Xuất sẵn tệp ảnh độ phân giải cao (300 DPI) cho Paper/Slide:** Thêm lệnh `plt.savefig(..., dpi=300, bbox_inches="tight")` vào:
   - Cell 4 của [01_pretrain_b200.ipynb](file:///c:/Users/Akama%20Asumi/Documents/Nerissa%20Roventcroft/ai_prj/supercon_pattern-recognition/src/train/01_pretrain_b200.ipynb) (đồ thị hội tụ Pretrain).
   - Cell 3 của [04_evaluation_and_plots_local.ipynb](file:///c:/Users/Akama%20Asumi/Documents/Nerissa%20Roventcroft/ai_prj/supercon_pattern-recognition/src/train/04_evaluation_and_plots_local.ipynb) (bản đồ nhiệt Element Self-Attention).
   - Biểu đồ đường cong áp suất $T_c(P) \pm 1\sigma$ từ số liệu Bảng 4B và biểu đồ đánh đổi $2 \times 2$ từ [factorial_ablation_2x2_summary.csv](file:///c:/Users/Akama%20Asumi/Documents/Nerissa%20Roventcroft/ai_prj/supercon_pattern-recognition/data/final_data/v2/modal_outputs/factorial_ablation_2x2_summary.csv).
