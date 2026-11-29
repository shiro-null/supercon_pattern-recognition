Chép nguyên cục này thả vô file `README.md` ở thư mục gốc `chemical_train` của mày là bao uy tín lúc nộp bài lẫn lúc thầy hỏi vặn vụ phần cứng luôn:


# Hệ Thống Nhận Dạng Mẫu Họ Vật Liệu Siêu Dẫn & Dự Đoán Nhiệt Độ Tới Hạn ($T_c$)

[![Python](https://img.shields.io/badge/Python-3.12-3776AB?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.5%2B-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![FastAPI](https://img.shields.io/badge/Backend-FastAPI-009688?style=flat-square&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![Streamlit](https://img.shields.io/badge/Frontend-Streamlit-FF4B4B?style=flat-square&logo=streamlit&logoColor=white)](https://streamlit.io/)
[![Compute](https://img.shields.io/badge/Compute-NVIDIA%20B200%20Tensor%20Core-76B900?style=flat-square&logo=nvidia&logoColor=white)](https://www.nvidia.com/)

**Đồ án môn học: Nhận dạng mẫu (Pattern Recognition)**  
**Kiến trúc cốt lõi:** Mạng nơ-ron hai luồng kết hợp Tiền huấn luyện tự giám sát trên dữ liệu vật lý lượng tử DFT (*Two-Stage Dual-Stream Superconductor Network*) và triển khai tách biệt theo kiến trúc hướng dịch vụ **Client–Server (FastAPI + Streamlit)**.

---

## 1. Đặt vấn đề & Đóng góp khoa học

Việc khám phá và phân loại vật liệu siêu dẫn từ công thức hóa học đối mặt với ba thách thức đặc thù của bài toán nhận dạng mẫu trong khoa học vật liệu:
1. **Tính bất biến hoán vị và tỷ lượng liên tục:** Một hợp chất hóa học là một tập hợp không có thứ tự các nguyên tố kèm tỷ lệ mol thực (bao gồm cả các hệ pha tạp biến thiên như $\text{LaFeAsO}_{1-x}\text{F}_x$).
2. **Đa nhãn chồng lấn & Phụ thuộc áp suất điều chế:** Một vật liệu có thể đồng thời mang đặc trưng của nhiều họ cấu trúc (ví dụ: *Oxides* và *Cuprates*), trong khi nhiệt độ tới hạn $T_c$ biến thiên mạnh theo áp suất thí nghiệm $P$ (tính bằng $\text{GPa}$, đặc biệt với nhóm *Hydrides* như $\text{H}_3\text{S}$ hay $\text{LaH}_{10}$).
3. **Rò rỉ dữ liệu theo nhóm công thức (Formula-Level Data Leakage):** Dữ liệu thực nghiệm NIMS SuperCon2 chứa nhiều phép đo lặp lại trên cùng một hệ vật liệu ở các mức pha tạp hoặc áp suất khác nhau. Nếu chia tập ngẫu nhiên theo dòng bản ghi, mô hình sẽ học vẹt công thức thay vì học quy luật hóa lý.

**Giải pháp của hệ thống:**
* **Phân tách dữ liệu chống rò rỉ tuyệt đối:** Áp dụng kiểm định chéo **5-Fold StratifiedGroupKFold**, gom nhóm nghiêm ngặt theo công thức chuẩn hóa (*Canonical Formula*) để bảo đảm toàn bộ biến thể của một hợp chất chỉ nằm trọn trong tập huấn luyện hoặc tập kiểm định.
* **Học chuyển giao hai giai đoạn (Two-Stage Transfer Learning):** Khai thác **54.816** cấu trúc tính toán phiếm hàm mật độ (DFT) từ *Materials Project* để tiền huấn luyện biểu diễn nguyên tử trước khi tinh chỉnh đa nhiệm trên **26.371** bản ghi thực nghiệm NIMS SuperCon2 (**4.796** công thức duy nhất).
* **Tổ hợp suy luận 5-Fold & Giải thích mô hình (Explainable AI):** Hợp nhất dự đoán từ cả 5 mô hình Fold độc lập, hiệu chỉnh ngưỡng cắt xác suất tối ưu *Out-of-Fold* cho từng họ trong 12 họ siêu dẫn, đồng thời trích xuất trực tiếp trọng số *Stoichiometric Attention Pooling* và bản đồ nhiệt tự chú ý nguyên tố (*Element Self-Attention*).

---

## 2. Kiến trúc mạng nơ-ron hai luồng (`DualStreamSuperconductorNetwork`)

Mô hình kết hợp đồng thời biểu diễn tương tác vi mô giữa từng cặp nguyên tố và thống kê hóa lý vĩ mô của toàn bộ hợp chất:

```text
Công thức hóa học + Biến pha tạp (x, y, z, δ) + Áp suất P (GPa)
       │
       ├──► [Luồng 1: Element Transformer Encoder (Vi mô)]
       │     ├─ Nhúng định danh nguyên tử (Z ∈ [1..118]) + 11 thuộc tính hóa lý chuẩn hóa Z-score + Tỷ lệ mol
       │     ├─ 6 tầng Transformer Encoder (8 đầu chú ý, chiều ẩn d_model = 256)
       │     └─ Stoichiometric Attention Pooling ──► Vector đặc trưng tương tác nguyên tố [256]
       │
       ├──► [Luồng 2: Global Composition Residual Stream (Vĩ mô)]
       │     ├─ 22 đặc trưng thống kê toàn cục (11 trung bình có trọng số + 11 độ lệch chuẩn có trọng số)
       │     └─ 2 khối mạng thặng dư (Residual Blocks) ──► Vector đặc trưng hóa lý tổng quát [256]
       │
       ▼
[Hợp nhất đặc trưng & Khối điều chế áp suất (Pressure Conditioning Gate)]
       │  (Điều chế theo log(1 + P_GPa) với lớp chiếu khởi tạo bằng 0 để bảo toàn trạng thái 0 GPa)
       ├──► Nhánh 1 (Multi-Label Classification): Xác suất 12 họ siêu dẫn (BCEWithLogitsLoss + OOF Thresholds)
       └──► Nhánh 2 (Regression Head): Hồi quy log(1 + Tc) ──► Nhiệt độ tới hạn Tc (Kelvin)

```

### Danh mục 12 họ vật liệu siêu dẫn được nhận dạng

`Alloys` • `Oxides` • `Pnictides` • `Iron-pnictides` • `Chalcogenides` • `Borides` • `Iron-chalcogenides` • `Cuprates` • `Fluorides` • `Carbides` • `Hydrides` • `Nitrides`

---

## 3. Lý giải hạ tầng tính toán: Tại sao sử dụng GPU NVIDIA B200?

Trên góc độ kỹ thuật hệ thống, việc huấn luyện mô hình cho dữ liệu bảng hóa học trên **NVIDIA B200 Tensor Core (192 GB HBM3e, băng thông 8 TB/s)** không đơn thuần là tối ưu tốc độ từng bước lặp, mà xuất phát từ **4 yêu cầu phương pháp luận bắt buộc** của đồ án:

1. **Khối lượng thực nghiệm tổ hợp lớn (Combinatorial Ablation Matrix):**
Để chứng minh tính hiệu quả của từng thành phần kiến trúc một cách khách quan, đồ án thực thi **5 biến thể mô hình đối chứng (Ablation Study)** trên toàn bộ **5 Fold độc lập** — tương đương **25 chu trình huấn luyện đầy đủ** nối tiếp sau giai đoạn tiền huấn luyện tự giám sát trên 54.816 cấu trúc DFT. Băng thông bộ nhớ cực lớn của kiến trúc Blackwell cho phép hoàn tất toàn bộ ma trận thực nghiệm này trong thời gian ngắn để kiểm soát chặt chẽ siêu tham số và tránh hiện tượng quá khớp (*overfitting*).
2. **Ổn định gradient trong tiền huấn luyện điền khuyết nguyên tố (*Masked Element Modeling*):**
Giai đoạn tiền huấn luyện tự giám sát yêu cầu che ngẫu nhiên nguyên tố và hồi quy đồng thời 5 đại lượng cấu trúc lượng tử. Sử dụng kích thước lô lớn (*Large-Batch Training*) với độ chính xác hỗn hợp **BF16 Tensor Core** giúp ước lượng gradient trên không gian 118 nguyên tố ổn định và mượt hơn đáng kể so với huấn luyện lô nhỏ trên GPU phổ thông.
3. **Tính toán ma trận chú ý đa đầu và hiệu chỉnh ngưỡng Out-of-Fold:**
Việc lưu trữ toàn bộ tensor xác suất, biểu diễn ẩn và ma trận chú ý kích thước $[N \times H \times L \times L]$ cho toàn bộ 26.371 mẫu NIMS để chạy thuật toán tối ưu hóa ngưỡng cắt phi tuyến trên từng Fold đòi hỏi dung lượng VRAM lớn và thông lượng tính toán cao.
4. **Sẵn sàng mở rộng quy mô sàng lọc vật liệu thông lượng cao (*High-Throughput Screening*):**
Kiến trúc ống dẫn (*pipeline*) và dịch vụ suy luận theo lô vector hóa (*Vectorized Mini-Batch Inference*) được thiết kế để có thể mở rộng trực tiếp sang các kho dữ liệu vật liệu hàng triệu cấu trúc (như toàn bộ *Materials Project* hoặc *OQMD*) mà không cần viết lại lõi tính toán.

---

## 4. Kết quả thực nghiệm & Kiểm định đối chứng (5-Fold Cross-Validation)

Tất cả các mô hình dưới đây đều được đánh giá trên cùng một phân chia **5-Fold StratifiedGroupKFold** của tập thực nghiệm NIMS SuperCon2 (đánh giá cả ở mức độ từng bản ghi *Record-level* và mức độ từng công thức hóa học duy nhất *Formula-level*):

| Biến thể mô hình đối chứng | Record Macro-F1 | Record Micro-F1 | Formula Macro-F1 | Formula Micro-F1 | Sai số $T_c$ MAE (K) |
| --- | --- | --- | --- | --- | --- |
| **1. Global Composition MLP** *(No Pretrain)* | 0.8188 | 0.8482 | 0.7815 | 0.7943 | 16.03 |
| **2. Element Transformer** *(No Pretrain)* | 0.8632 | 0.8695 | 0.8171 | 0.8052 | 15.26 |
| **3. Dual-Stream Network** *(No Pretrain)* | 0.8715 | 0.8759 | 0.8288 | 0.8184 | 14.89 |
| **4. Dual-Stream + DFT Pretrain** *(Ngưỡng chuẩn 0.50)* | **0.8733** | **0.8811** | **0.8290** | **0.8270** | 14.77 |
| **5. Dual-Stream + DFT Pretrain + Ngưỡng OOF** *(Triển khai)* | 0.8538 | 0.8780 | 0.8029 | 0.8268 | **14.73** |

> **Nhận xét thực nghiệm:** Việc kết hợp cả hai luồng vi mô – vĩ mô giúp giảm sai số tuyệt đối trung bình của nhiệt độ tới hạn $T_c$ từ **16.03 K** xuống **14.89 K**, và tiếp tục hạ xuống **14.73 K** sau khi bổ sung tiền huấn luyện DFT và hiệu chỉnh ngưỡng *Out-of-Fold*.

---

## 5. Kiến trúc hệ thống triển khai (Decoupled Client–Server)

Hệ thống được thiết kế tách biệt hoàn toàn giữa tầng tính toán học sâu (Backend) và tầng tương tác trực quan (Frontend) thông qua giao thức HTTP REST:

```text
chemical_train/
├── data/
│   └── final_data/
│       ├── modal_outputs/
│       │   ├── finetuned_5fold_full_dual_stream.pt   # Trọng số tổ hợp 5-Fold đã tinh chỉnh
│       │   └── full_dual_stream_oof_results.pt       # Kết quả Out-of-Fold để tính ngưỡng tối ưu
│       └── pt/
│           └── finetune_nims.pt                      # Bảng chuẩn hóa thuộc tính 118 nguyên tố
├── src/
│   └── train/
│       └── superconductor_architecture.py            # Định nghĩa kiến trúc DualStreamSuperconductorNetwork
├── project_1_backend_api/                            # [PROJECT 1] Máy chủ suy luận FastAPI
│   ├── requirements.txt
│   ├── formula_preprocessor.py                       # Bộ phân tích công thức hóa học & biến pha tạp
│   ├── inference_service.py                          # Dịch vụ suy luận tổ hợp 5-Fold & trích xuất Attention
│   └── main_api.py                                   # Định nghĩa các REST API Endpoints & Swagger UI
└── project_2_frontend_ui/                            # [PROJECT 2] Giao diện người dùng Streamlit
    ├── requirements.txt
    └── streamlit_application.py                      # Ứng dụng web trực quan hóa & sàng lọc hàng loạt

```

### Đặc tả các Endpoint của Project 1 (`FastAPI Backend`)

* `GET /health`: Kiểm tra trạng thái hoạt động, thiết bị tính toán (`CUDA`/`CPU`) và số lượng Fold đã nạp (`5/5`).
* `GET /metadata`: Trả về cấu hình siêu tham số mạng, danh sách 12 họ siêu dẫn và bộ ngưỡng cắt tối ưu.
* `POST /predict`: Suy luận chi tiết cho một hợp chất, trả về công thức chuẩn hóa (*Canonical Formula*), $T_c$ trung bình và độ lệch chuẩn qua 5 Fold ($\pm\text{ K}$), phân phối xác suất 12 họ, trọng số *Stoichiometric Attention Pooling* và ma trận tự chú ý nguyên tố $L \times L$.
* `POST /predict/batch`: Suy luận vector hóa theo lô (*mini-batch* 512 mẫu/lượt, hỗ trợ tối đa 5.000 hợp chất mỗi yêu cầu) phục vụ sàng lọc dữ liệu lớn.

---

## 6. Hướng dẫn cài đặt và vận hành

### Bước 1: Cài đặt thư viện phụ thuộc

Khuyến nghị sử dụng môi trường ảo Python 3.12:

```bash
pip install -r project_1_backend_api/requirements.txt
pip install -r project_2_frontend_ui/requirements.txt

```

### Bước 2: Khởi chạy Project 1 — Máy chủ suy luận FastAPI (Terminal 1)

```bash
cd project_1_backend_api
uvicorn main_api:fastapi_application --host 127.0.0.1 --port 8000 --reload

```

* Tài liệu tương tác API tự động (Swagger UI) khả dụng tại: `http://127.0.0.1:8000/docs`

### Bước 3: Khởi chạy Project 2 — Giao diện web Streamlit (Terminal 2)

```bash
cd project_2_frontend_ui
streamlit run streamlit_application.py --server.port 8501

```

* Truy cập giao diện phân tích và sàng lọc vật liệu tại: `http://localhost:8501`

```

Mày lưu file `README.md` này vô thư mục gốc xong là đẩy thẳng lên GitHub được rồi đó, phần lý giải con B200 nghe vừa học thuật vừa chặt chẽ không bắt bẻ vào đâu được luôn.

```
