"""
Giao diện web Streamlit phiên bản 2 phục vụ trình diễn đồ án Nhận dạng mẫu:
Nhận dạng mẫu họ vật liệu siêu dẫn và dự đoán nhiệt độ tới hạn Tc
bằng mạng nơ-ron hai luồng (Dual-Stream Neural Network + Gated FiLM).
Giao tiếp hoàn toàn với máy chủ suy luận FastAPI qua giao thức HTTP REST.
"""

import io as input_output
import matplotlib.pyplot as matplotlib_pyplot
from matplotlib.axes import Axes
from matplotlib.figure import Figure
import numpy
import pandas
import requests
import streamlit


DEFAULT_BACKEND_API_ADDRESS: str = "http://127.0.0.1:8000"
HTTP_REQUEST_TIMEOUT_SECONDS: int = 60
MINIMUM_PRESSURE_GIGAPASCALS: float = 0.0
MAXIMUM_PRESSURE_GIGAPASCALS: float = 500.0
MAXIMUM_CSV_BATCH_ROWS: int = 100000
CHUNK_SIZE_PER_REQUEST: int = 2000
DISPLAY_TABLE_ROW_LIMIT: int = 1000
DEFAULT_CSV_PREVIEW_ROWS: int = 100

CHART_FIGURE_BACKGROUND_COLOR: str = "#161b22"
CHART_AXES_BACKGROUND_COLOR: str = "#1c222b"
CHART_PRIMARY_TEXT_COLOR: str = "#f1f5f9"
CHART_SECONDARY_TEXT_COLOR: str = "#cbd5e1"
CHART_GRID_LINE_COLOR: str = "#334155"

CANDIDATE_FORMULA_COLUMN_NAMES: list[str] = [
    "formula",
    "original_formula",
    "canonical_formula",
]
CANDIDATE_PRESSURE_COLUMN_NAMES: list[str] = [
    "applied_pressure_gigapascals",
    "applied_pressure_gpa",
    "appliedPressure",
]

EXAMPLE_SUPERCONDUCTOR_PRESETS: dict[str, dict[str, str | float | bool]] = {
    "YBCO (Cuprate - YBa2Cu3O7, áp suất thường)": {
        "formula": "YBa2Cu3O7",
        "variables": "",
        "pressure_gigapascals": 0.0,
        "explicit_zero_pressure": False,
    },
    "Magnesium Diboride (Boride - MgB2, áp suất thường)": {
        "formula": "MgB2",
        "variables": "",
        "pressure_gigapascals": 0.0,
        "explicit_zero_pressure": False,
    },
    "Sắt-Pnictide pha tạp Flo (LaFeAsO1-xFx, x=0.15)": {
        "formula": "LaFeAsO1-xFx",
        "variables": "x=0.15",
        "pressure_gigapascals": 0.0,
        "explicit_zero_pressure": False,
    },
    "Sắt-Chalcogenide (FeSe tại 0 GPa)": {
        "formula": "FeSe",
        "variables": "",
        "pressure_gigapascals": 0.0,
        "explicit_zero_pressure": True,
    },
    "Siêu Hydride (LaH10 tại 170 GPa)": {
        "formula": "LaH10",
        "variables": "",
        "pressure_gigapascals": 170.0,
        "explicit_zero_pressure": True,
    },
    "Siêu Hydride (LaH10 thử nghiệm tại 0 GPa - kích hoạt FiLM)": {
        "formula": "LaH10",
        "variables": "",
        "pressure_gigapascals": 0.0,
        "explicit_zero_pressure": True,
    },
    "Hydride áp suất cao (H3S tại 150 GPa)": {
        "formula": "H3S",
        "variables": "",
        "pressure_gigapascals": 150.0,
        "explicit_zero_pressure": True,
    },
    "Hợp kim liên kim loại (Nb3Sn)": {
        "formula": "Nb3Sn",
        "variables": "",
        "pressure_gigapascals": 0.0,
        "explicit_zero_pressure": False,
    },
}


def format_backend_error_detail(response_data: dict) -> str:
    """Chuyển đổi nội dung lỗi từ FastAPI (chuỗi hoặc danh sách lỗi Pydantic) thành văn bản dễ đọc."""
    raw_detail = response_data.get("detail", "Yêu cầu không hợp lệ.")
    if isinstance(raw_detail, list):
        formatted_messages: list[str] = []
        for error_item in raw_detail[:5]:
            if isinstance(error_item, dict):
                location_path = " -> ".join(
                    str(part) for part in error_item.get("loc", [])
                )
                message_text = str(error_item.get("msg", "Lỗi dữ liệu"))
                formatted_messages.append(f"[{location_path}]: {message_text}")
            else:
                formatted_messages.append(str(error_item))
        return "; ".join(formatted_messages)
    return str(raw_detail)


def configure_page_layout() -> None:
    """Thiết lập cấu hình trang và kiểu hiển thị tương thích tốt với cả giao diện tối và sáng."""
    streamlit.set_page_config(
        page_title="Nhận Dạng Mẫu Vật Liệu Siêu Dẫn V2 - Dual-Stream AI",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    streamlit.markdown(
        """
        <style>
            .block-container {
                padding-top: 1.5rem;
                padding-bottom: 2rem;
            }
            div[data-testid="stMetric"] {
                background-color: var(--secondary-background-color);
                border: 1px solid rgba(148, 163, 184, 0.28);
                padding: 0.9rem 1.05rem;
                border-radius: 0.55rem;
            }
            div[data-testid="stMetricValue"] > div {
                font-size: 1.35rem;
            }
        </style>
        """,
        unsafe_allow_html=True,
    )


def fetch_backend_health(backend_base_address: str) -> tuple[bool, dict | str]:
    """Gửi yêu cầu kiểm tra trạng thái kết nối tới máy chủ FastAPI."""
    endpoint_address = f"{backend_base_address.rstrip('/')}/health"
    try:
        http_response = requests.get(
            endpoint_address,
            timeout=HTTP_REQUEST_TIMEOUT_SECONDS,
        )
        if http_response.status_code == 200:
            return True, http_response.json()
        return False, f"Máy chủ phản hồi mã lỗi HTTP {http_response.status_code}"
    except requests.exceptions.RequestException as connection_error:
        return False, f"Không thể kết nối tới API Backend: {connection_error}"


def fetch_backend_metadata(backend_base_address: str) -> dict | None:
    """Lấy thông số cấu hình kiến trúc và ngưỡng cắt tối ưu từ máy chủ FastAPI."""
    endpoint_address = f"{backend_base_address.rstrip('/')}/metadata"
    try:
        http_response = requests.get(
            endpoint_address,
            timeout=HTTP_REQUEST_TIMEOUT_SECONDS,
        )
        if http_response.status_code == 200:
            return http_response.json()
        return None
    except requests.exceptions.RequestException:
        return None


def request_single_prediction(
    backend_base_address: str,
    formula_text: str,
    variables_text: str,
    applied_pressure_gigapascals: float,
    is_pressure_explicitly_measured: bool,
    use_out_of_fold_thresholds: bool,
    custom_threshold_override: float | None,
) -> tuple[bool, dict | str]:
    """Gửi yêu cầu dự đoán một hợp chất hóa học tới endpoint POST /predict."""
    endpoint_address = f"{backend_base_address.rstrip('/')}/predict"
    request_payload = {
        "formula": formula_text.strip(),
        "variables": variables_text.strip() if variables_text.strip() != "" else None,
        "applied_pressure_gigapascals": float(applied_pressure_gigapascals),
        "is_pressure_explicitly_measured": bool(is_pressure_explicitly_measured),
        "use_out_of_fold_thresholds": bool(use_out_of_fold_thresholds),
        "custom_threshold_override": custom_threshold_override,
    }
    try:
        http_response = requests.post(
            endpoint_address,
            json=request_payload,
            timeout=HTTP_REQUEST_TIMEOUT_SECONDS,
        )
        response_data = http_response.json()
        if http_response.status_code == 200:
            return True, response_data
        return False, format_backend_error_detail(response_data)
    except requests.exceptions.RequestException as connection_error:
        return False, f"Lỗi kết nối tới máy chủ API: {connection_error}"


def request_batch_prediction(
    backend_base_address: str,
    compound_records: list[dict],
    use_out_of_fold_thresholds: bool,
    custom_threshold_override: float | None,
) -> tuple[bool, dict | str]:
    """Gửi yêu cầu dự đoán hàng loạt tới endpoint POST /predict/batch."""
    endpoint_address = f"{backend_base_address.rstrip('/')}/predict/batch"
    request_payload = {
        "compounds": compound_records,
        "use_out_of_fold_thresholds": bool(use_out_of_fold_thresholds),
        "custom_threshold_override": custom_threshold_override,
    }
    try:
        http_response = requests.post(
            endpoint_address,
            json=request_payload,
            timeout=HTTP_REQUEST_TIMEOUT_SECONDS,
        )
        response_data = http_response.json()
        if http_response.status_code == 200:
            return True, response_data
        return False, format_backend_error_detail(response_data)
    except requests.exceptions.RequestException as connection_error:
        return False, f"Lỗi kết nối tới máy chủ API: {connection_error}"


def apply_dark_scientific_chart_style(
    figure: Figure,
    axis: Axes,
) -> None:
    """Áp dụng bảng màu nền tối dịu mắt, tương phản cao cho biểu đồ Matplotlib."""
    figure.patch.set_facecolor(CHART_FIGURE_BACKGROUND_COLOR)
    axis.set_facecolor(CHART_AXES_BACKGROUND_COLOR)
    axis.tick_params(colors=CHART_SECONDARY_TEXT_COLOR, labelsize=9.0)
    axis.xaxis.label.set_color(CHART_PRIMARY_TEXT_COLOR)
    axis.yaxis.label.set_color(CHART_PRIMARY_TEXT_COLOR)
    axis.title.set_color(CHART_PRIMARY_TEXT_COLOR)
    axis.spines["bottom"].set_color(CHART_GRID_LINE_COLOR)
    axis.spines["left"].set_color(CHART_GRID_LINE_COLOR)
    axis.spines["top"].set_visible(False)
    axis.spines["right"].set_visible(False)


def render_family_probability_chart(family_predictions: list[dict]) -> Figure:
    """Vẽ biểu đồ thanh ngang xác suất dự đoán 12 họ siêu dẫn kèm vạch ngưỡng cắt."""
    ordered_records = list(reversed(family_predictions))
    class_names = [record["class_name"] for record in ordered_records]
    probabilities = [record["probability"] for record in ordered_records]
    thresholds = [record["optimal_threshold"] for record in ordered_records]
    bar_colors = [
        "#38bdf8" if record["is_predicted_positive"] else "#64748b"
        for record in ordered_records
    ]

    figure, axis = matplotlib_pyplot.subplots(figsize=(8.2, 4.9))
    apply_dark_scientific_chart_style(figure=figure, axis=axis)
    y_positions = numpy.arange(len(class_names))

    axis.barh(
        y_positions,
        probabilities,
        color=bar_colors,
        height=0.62,
        label="Xác suất dự đoán trung bình 5-Fold",
    )
    axis.scatter(
        thresholds,
        y_positions,
        color="#f87171",
        marker="|",
        s=190,
        linewidths=2.4,
        zorder=4,
        label="Ngưỡng cắt phân loại đang áp dụng",
    )

    for row_index, (probability_value, threshold_value) in enumerate(
        zip(probabilities, thresholds)
    ):
        axis.text(
            min(probability_value + 0.018, 0.96),
            row_index,
            f"{probability_value:.3f} (ngưỡng {threshold_value:.2f})",
            va="center",
            fontsize=8.5,
            color=CHART_PRIMARY_TEXT_COLOR,
        )

    axis.set_yticks(y_positions)
    axis.set_yticklabels(class_names, fontsize=9.5, color=CHART_PRIMARY_TEXT_COLOR)
    axis.set_xlim(0.0, 1.24)
    axis.set_xlabel("Xác suất phân loại", fontsize=9.5)
    axis.set_title(
        "Phân phối xác suất 12 họ siêu dẫn so với ngưỡng cắt",
        fontsize=10.5,
        fontweight="bold",
        pad=10,
    )
    axis.grid(axis="x", linestyle="--", color=CHART_GRID_LINE_COLOR, alpha=0.55)

    legend = axis.legend(
        loc="lower right",
        fontsize=8.5,
        facecolor=CHART_FIGURE_BACKGROUND_COLOR,
        edgecolor=CHART_GRID_LINE_COLOR,
    )
    for legend_text in legend.get_texts():
        legend_text.set_color(CHART_PRIMARY_TEXT_COLOR)

    figure.tight_layout()
    return figure


def render_element_attention_heatmap(
    element_symbols: list[str],
    attention_matrix: list[list[float]],
    canonical_formula: str,
) -> Figure:
    """Vẽ bản đồ nhiệt ma trận tự chú ý giữa các cặp nguyên tố ở tầng Transformer cuối."""
    matrix_array = numpy.array(attention_matrix, dtype=numpy.float32)
    element_count = len(element_symbols)

    figure, axis = matplotlib_pyplot.subplots(figsize=(5.3, 4.5))
    apply_dark_scientific_chart_style(figure=figure, axis=axis)
    heatmap_image = axis.imshow(matrix_array, cmap="viridis", vmin=0.0)

    axis.set_xticks(range(element_count))
    axis.set_yticks(range(element_count))
    axis.set_xticklabels(
        element_symbols,
        fontsize=10,
        fontweight="bold",
        color=CHART_PRIMARY_TEXT_COLOR,
    )
    axis.set_yticklabels(
        element_symbols,
        fontsize=10,
        fontweight="bold",
        color=CHART_PRIMARY_TEXT_COLOR,
    )

    maximum_value = float(matrix_array.max()) if matrix_array.size > 0 else 1.0
    for row_index in range(element_count):
        for column_index in range(element_count):
            cell_value = matrix_array[row_index, column_index]
            text_color = "#0f172a" if cell_value > maximum_value * 0.6 else "#f8fafc"
            axis.text(
                column_index,
                row_index,
                f"{cell_value:.2f}",
                ha="center",
                va="center",
                color=text_color,
                fontsize=8.8,
                fontweight="bold",
            )

    axis.set_title(
        f"Bản đồ tự chú ý nguyên tố (Tầng 6)\n{canonical_formula}",
        fontsize=9.8,
        fontweight="bold",
        pad=10,
    )
    colorbar = figure.colorbar(heatmap_image, ax=axis, fraction=0.046, pad=0.04)
    colorbar.ax.yaxis.set_tick_params(color=CHART_SECONDARY_TEXT_COLOR)
    matplotlib_pyplot.setp(
        matplotlib_pyplot.getp(colorbar.ax.axes, "yticklabels"),
        color=CHART_SECONDARY_TEXT_COLOR,
    )
    figure.tight_layout()
    return figure


def render_fold_temperature_chart(
    fold_temperature_values: list[float],
    mean_temperature_kelvin: float,
) -> Figure:
    """Vẽ biểu đồ so sánh dự đoán nhiệt độ tới hạn Tc giữa 5 Fold độc lập."""
    fold_labels = [f"Fold {index}" for index in range(len(fold_temperature_values))]
    figure, axis = matplotlib_pyplot.subplots(figsize=(5.3, 3.6))
    apply_dark_scientific_chart_style(figure=figure, axis=axis)

    bars = axis.bar(
        fold_labels,
        fold_temperature_values,
        color="#2dd4bf",
        width=0.50,
    )
    axis.axhline(
        mean_temperature_kelvin,
        color="#f87171",
        linestyle="--",
        linewidth=1.6,
        label=f"Trung bình tổ hợp: {mean_temperature_kelvin:.2f} K",
    )

    for bar_patch, value in zip(bars, fold_temperature_values):
        axis.text(
            bar_patch.get_x() + bar_patch.get_width() / 2.0,
            value + max(mean_temperature_kelvin * 0.025, 0.35),
            f"{value:.2f} K",
            ha="center",
            va="bottom",
            fontsize=8.5,
            color=CHART_PRIMARY_TEXT_COLOR,
        )

    upper_limit = max(max(fold_temperature_values) * 1.24, 5.0)
    axis.set_ylim(0.0, upper_limit)
    axis.set_ylabel("Nhiệt độ tới hạn Tc (Kelvin)", fontsize=9.0)
    axis.set_title(
        "Độ ổn định dự đoán Tc qua 5 mô hình Fold",
        fontsize=10.0,
        fontweight="bold",
        pad=10,
    )
    axis.grid(axis="y", linestyle="--", color=CHART_GRID_LINE_COLOR, alpha=0.55)

    legend = axis.legend(
        loc="upper right",
        fontsize=8.5,
        facecolor=CHART_FIGURE_BACKGROUND_COLOR,
        edgecolor=CHART_GRID_LINE_COLOR,
    )
    for legend_text in legend.get_texts():
        legend_text.set_color(CHART_PRIMARY_TEXT_COLOR)

    figure.tight_layout()
    return figure


def render_sidebar_configuration() -> tuple[str, bool, float | None]:
    """Hiển thị thanh cấu hình kết nối API và tùy chọn ngưỡng phân loại V2."""
    with streamlit.sidebar:
        streamlit.header("Cấu hình hệ thống V2")
        backend_base_address = streamlit.text_input(
            "Địa chỉ máy chủ FastAPI",
            value=DEFAULT_BACKEND_API_ADDRESS,
            help="Đường dẫn gốc của máy chủ suy luận FastAPI Backend.",
        )

        is_healthy, health_payload = fetch_backend_health(backend_base_address)
        if is_healthy and isinstance(health_payload, dict):
            streamlit.success(
                f"Đã kết nối API ({str(health_payload.get('model_version', 'v2')).upper()}) | "
                f"Đã nạp {health_payload.get('loaded_ensemble_folds', 0)}/5 Fold "
                f"({str(health_payload.get('compute_device', 'cpu')).upper()})"
            )
        else:
            streamlit.error(str(health_payload))

        streamlit.divider()
        streamlit.subheader("Thiết lập ngưỡng phân loại")
        threshold_mode = streamlit.radio(
            "Chế độ ngưỡng cắt xác suất",
            options=[
                "Ngưỡng mặc định 0.50 (Khuyến nghị V2 - Macro-F1 cao nhất)",
                "Ngưỡng tối ưu Out-of-Fold theo từng họ",
                "Ngưỡng cố định tùy chỉnh",
            ],
            index=0,
        )

        use_out_of_fold_thresholds: bool = (
            threshold_mode == "Ngưỡng tối ưu Out-of-Fold theo từng họ"
        )
        custom_threshold_override: float | None = None
        if threshold_mode == "Ngưỡng cố định tùy chỉnh":
            custom_threshold_override = streamlit.slider(
                "Giá trị ngưỡng xác suất",
                min_value=0.10,
                max_value=0.90,
                value=0.50,
                step=0.05,
            )

        streamlit.divider()
        streamlit.caption(
            "Đồ án môn Nhận dạng mẫu (V2): Kiến trúc mạng nơ-ron hai luồng "
            "(Element Transformer + Global Composition Residual Stream + Gated FiLM)."
        )

    return backend_base_address, use_out_of_fold_thresholds, custom_threshold_override


def render_single_prediction_tab(
    backend_base_address: str,
    use_out_of_fold_thresholds: bool,
    custom_threshold_override: float | None,
) -> None:
    """Hiển thị giao diện phân tích và giải thích cho một hợp chất siêu dẫn."""
    if "formula_input_value" not in streamlit.session_state:
        streamlit.session_state["formula_input_value"] = "YBa2Cu3O7"
    if "variables_input_value" not in streamlit.session_state:
        streamlit.session_state["variables_input_value"] = ""
    if "pressure_input_value" not in streamlit.session_state:
        streamlit.session_state["pressure_input_value"] = 0.0
    if "explicit_zero_pressure_value" not in streamlit.session_state:
        streamlit.session_state["explicit_zero_pressure_value"] = False

    streamlit.subheader("1. Nhập thông tin hợp chất hóa học và điều kiện áp suất")

    selected_preset_label = streamlit.selectbox(
        "Chọn nhanh hợp chất mẫu tiêu biểu (hoặc tự nhập công thức bên dưới):",
        options=["-- Giữ nguyên dữ liệu đang nhập --"]
        + list(EXAMPLE_SUPERCONDUCTOR_PRESETS.keys()),
    )
    if selected_preset_label in EXAMPLE_SUPERCONDUCTOR_PRESETS:
        preset_data = EXAMPLE_SUPERCONDUCTOR_PRESETS[selected_preset_label]
        streamlit.session_state["formula_input_value"] = str(preset_data["formula"])
        streamlit.session_state["variables_input_value"] = str(preset_data["variables"])
        streamlit.session_state["pressure_input_value"] = float(
            preset_data["pressure_gigapascals"]
        )
        streamlit.session_state["explicit_zero_pressure_value"] = bool(
            preset_data["explicit_zero_pressure"]
        )

    with streamlit.form(key="single_compound_prediction_form"):
        column_formula, column_variables, column_pressure = streamlit.columns([2.2, 1.3, 1.5])
        with column_formula:
            formula_text = streamlit.text_input(
                "Công thức hóa học",
                value=streamlit.session_state["formula_input_value"],
                placeholder="Ví dụ: YBa2Cu3O7, MgB2, LaFeAsO1-xFx, LaH10, H3S",
            )
        with column_variables:
            variables_text = streamlit.text_input(
                "Biến pha tạp (tùy chọn)",
                value=streamlit.session_state["variables_input_value"],
                placeholder="Ví dụ: x=0.15, y=0.05",
            )
        with column_pressure:
            applied_pressure_gigapascals = streamlit.number_input(
                "Áp suất thí nghiệm (GPa)",
                min_value=MINIMUM_PRESSURE_GIGAPASCALS,
                max_value=MAXIMUM_PRESSURE_GIGAPASCALS,
                value=float(streamlit.session_state["pressure_input_value"]),
                step=5.0,
            )

        is_pressure_explicitly_measured = streamlit.checkbox(
            "Kích hoạt cổng Gated FiLM tại 0 GPa (xác nhận phép đo áp suất thực nghiệm rõ ràng)",
            value=bool(streamlit.session_state["explicit_zero_pressure_value"]),
            help=(
                "Khi áp suất > 0 GPa, cổng điều chế Gated FiLM luôn tự động kích hoạt. "
                "Tại 0 GPa, bỏ chọn để dùng nền áp suất thường cho vật liệu thông thường (YBCO, MgB2), "
                "hoặc chọn khi muốn khảo sát rõ hiệu ứng giảm áp về 0 GPa cho siêu hydride (LaH10, H3S)."
            ),
        )

        submit_button = streamlit.form_submit_button(
            label="Phân tích hợp chất và dự đoán Tc",
            type="primary",
        )

    if submit_button:
        formula_text = formula_text or ""
        variables_text = variables_text or ""

        streamlit.session_state["formula_input_value"] = formula_text
        streamlit.session_state["variables_input_value"] = variables_text
        streamlit.session_state["pressure_input_value"] = applied_pressure_gigapascals
        streamlit.session_state["explicit_zero_pressure_value"] = (
            is_pressure_explicitly_measured
        )

        is_success, prediction_or_error = request_single_prediction(
            backend_base_address=backend_base_address,
            formula_text=formula_text,
            variables_text=variables_text,
            applied_pressure_gigapascals=applied_pressure_gigapascals,
            is_pressure_explicitly_measured=is_pressure_explicitly_measured,
            use_out_of_fold_thresholds=use_out_of_fold_thresholds,
            custom_threshold_override=custom_threshold_override,
        )
        if is_success and isinstance(prediction_or_error, dict):
            streamlit.session_state["latest_single_prediction"] = prediction_or_error
        else:
            streamlit.error(str(prediction_or_error))

    prediction_result = streamlit.session_state.get("latest_single_prediction")
    if prediction_result is None:
        streamlit.info(
            "Nhấn nút 'Phân tích hợp chất và dự đoán Tc' để gửi dữ liệu sang API Backend."
        )
        return

    streamlit.divider()
    streamlit.subheader("2. Kết quả nhận dạng mẫu và hồi quy nhiệt độ tới hạn")

    temperature_block = prediction_result["critical_temperature_prediction"]
    detected_families = prediction_result["detected_superconductor_families"]
    detected_families_text = (
        ", ".join(detected_families)
        if len(detected_families) > 0
        else f"Chưa vượt ngưỡng (Gần nhất: {prediction_result['top_candidate_family']})"
    )
    film_status_text = (
        "Gated FiLM: Bật"
        if prediction_result.get("pressure_conditioning_active", False)
        else "Nền áp suất thường"
    )

    metric_column_1, metric_column_2, metric_column_3, metric_column_4 = streamlit.columns(
        [1.9, 1.1, 1.1, 1.6]
    )
    with metric_column_1:
        streamlit.metric(
            label="Hợp chất đầu vào",
            value=prediction_result["input_formula"],
            delta=f"Chuẩn hóa: {prediction_result['canonical_formula']}",
            delta_color="off",
        )
    with metric_column_2:
        streamlit.metric(
            label="Nhiệt độ tới hạn Tc",
            value=f"{temperature_block['predicted_tc_kelvin_mean']:.2f} K",
            delta=f"± {temperature_block['predicted_tc_kelvin_std']:.2f} K (5-Fold)",
            delta_color="off",
        )
    with metric_column_3:
        streamlit.metric(
            label="Áp suất điều chế",
            value=f"{prediction_result['applied_pressure_gigapascals']:.1f} GPa",
            delta=f"{film_status_text} | {prediction_result['unique_element_count']} nguyên tố",
            delta_color="off",
        )
    with metric_column_4:
        streamlit.metric(
            label="Họ siêu dẫn nhận dạng",
            value=detected_families_text,
            delta=f"Ứng viên cao nhất: {prediction_result['top_candidate_family']}",
            delta_color="off",
        )

    chart_column_left, chart_column_right = streamlit.columns([1.35, 1.0])
    with chart_column_left:
        probability_figure = render_family_probability_chart(
            prediction_result["family_predictions"]
        )
        streamlit.pyplot(probability_figure)
        matplotlib_pyplot.close(probability_figure)

    with chart_column_right:
        fold_temperature_figure = render_fold_temperature_chart(
            fold_temperature_values=temperature_block["fold_tc_kelvin_values"],
            mean_temperature_kelvin=temperature_block["predicted_tc_kelvin_mean"],
        )
        streamlit.pyplot(fold_temperature_figure)
        matplotlib_pyplot.close(fold_temperature_figure)

        family_dataframe = pandas.DataFrame(prediction_result["family_predictions"])
        family_dataframe = family_dataframe.rename(
            columns={
                "class_name": "Họ siêu dẫn",
                "probability": "Xác suất",
                "optimal_threshold": "Ngưỡng cắt",
                "is_predicted_positive": "Nhận dạng",
            }
        )[["Họ siêu dẫn", "Xác suất", "Ngưỡng cắt", "Nhận dạng"]]
        streamlit.dataframe(
            family_dataframe,
            use_container_width=True,
            hide_index=True,
            height=225,
        )

    streamlit.divider()
    streamlit.subheader("3. Giải thích cơ chế chú ý nguyên tố (Model Explainability)")

    explain_column_left, explain_column_right = streamlit.columns([1.15, 1.0])
    with explain_column_left:
        element_dataframe = pandas.DataFrame(prediction_result["elements"]).rename(
            columns={
                "symbol": "Ký hiệu",
                "atomic_number": "Số hiệu Z",
                "molar_fraction": "Tỷ lệ mol",
                "molar_percentage": "Phần trăm (%)",
                "stoichiometric_pooling_weight": "Trọng số chú ý gộp (Pooling)",
            }
        )
        streamlit.markdown(
            "**Phân rã thành phần nguyên tố & Trọng số Stoichiometric Attention Pooling:**"
        )
        streamlit.dataframe(
            element_dataframe,
            use_container_width=True,
            hide_index=True,
        )
        streamlit.caption(
            "Trọng số Stoichiometric Attention Pooling phản ánh mức độ đóng góp của từng nguyên tố "
            "khi tổng hợp biểu diễn đặc trưng của toàn bộ hợp chất."
        )

    with explain_column_right:
        explainability_block = prediction_result["explainability"]
        attention_figure = render_element_attention_heatmap(
            element_symbols=explainability_block["element_symbols"],
            attention_matrix=explainability_block["self_attention_matrix"],
            canonical_formula=prediction_result["canonical_formula"],
        )
        streamlit.pyplot(attention_figure)
        matplotlib_pyplot.close(attention_figure)


def render_batch_screening_tab(
    backend_base_address: str,
    use_out_of_fold_thresholds: bool,
    custom_threshold_override: float | None,
) -> None:
    """Hiển thị giao diện sàng lọc hàng loạt công thức qua endpoint POST /predict/batch."""
    streamlit.subheader("Sàng lọc hàng loạt công thức vật liệu")
    streamlit.markdown(
        "Nhập danh sách các công thức (mỗi dòng một công thức, có thể kèm biến pha tạp và áp suất GPa "
        "ngăn cách bởi dấu phẩy: `công_thức, biến_pha_tạp, áp_suất_GPa`) hoặc tải lên tệp CSV "
        "(hỗ trợ tự động các cột `formula`, `original_formula`, hoặc `canonical_formula`)."
    )

    default_multiline_text = (
        "YBa2Cu3O7, , 0.0\n"
        "Bi2Sr2Ca2Cu3O10, , 0.0\n"
        "MgB2, , 0.0\n"
        "LaFeAsO1-xFx, x=0.15, 0.0\n"
        "Ba1-xKxFe2As2, x=0.40, 0.0\n"
        "FeSe0.5Te0.5, , 0.0\n"
        "Nb3Ge, , 0.0\n"
        "LaH10, , 170.0\n"
        "H3S, , 150.0"
    )

    uploaded_csv_file = streamlit.file_uploader(
        "Tải lên tệp CSV dữ liệu vật liệu",
        type=["csv"],
    )

    compound_records_to_query: list[dict] = []

    if uploaded_csv_file is not None:
        uploaded_dataframe = pandas.read_csv(uploaded_csv_file)
        total_csv_rows = len(uploaded_dataframe)

        available_formula_columns = [
            column_name
            for column_name in CANDIDATE_FORMULA_COLUMN_NAMES
            if column_name in uploaded_dataframe.columns
        ]
        if len(available_formula_columns) == 0:
            streamlit.error(
                "Tệp CSV tải lên phải có ít nhất một cột công thức tên là: "
                "'formula', 'original_formula' hoặc 'canonical_formula'."
            )
            return

        detected_pressure_column = next(
            (
                column_name
                for column_name in CANDIDATE_PRESSURE_COLUMN_NAMES
                if column_name in uploaded_dataframe.columns
            ),
            None,
        )

        column_select_formula, column_start_row, column_row_count = streamlit.columns(
            [1.4, 1.0, 1.0]
        )
        with column_select_formula:
            selected_formula_column = streamlit.selectbox(
                "Cột chứa công thức hóa học",
                options=available_formula_columns,
                index=0,
            )
        with column_start_row:
            start_row_index = int(
                streamlit.number_input(
                    "Bắt đầu từ dòng số",
                    min_value=0,
                    max_value=max(total_csv_rows - 1, 0),
                    value=0,
                    step=100,
                )
            )
        with column_row_count:
            rows_to_process_count = int(
                streamlit.number_input(
                    f"Số dòng cần sàng lọc (tối đa {MAXIMUM_CSV_BATCH_ROWS})",
                    min_value=1,
                    max_value=min(MAXIMUM_CSV_BATCH_ROWS, max(total_csv_rows - start_row_index, 1)),
                    value=min(DEFAULT_CSV_PREVIEW_ROWS, max(total_csv_rows - start_row_index, 1)),
                    step=50,
                )
            )

        sliced_dataframe = uploaded_dataframe.iloc[
            start_row_index : start_row_index + rows_to_process_count
        ]

        for _, dataframe_row in sliced_dataframe.iterrows():
            formula_value = str(dataframe_row[selected_formula_column]).strip()
            if formula_value == "" or formula_value.lower() == "nan":
                continue

            variables_value = (
                str(dataframe_row["variables"]).strip()
                if "variables" in sliced_dataframe.columns
                and pandas.notna(dataframe_row["variables"])
                else None
            )

            pressure_value = 0.0
            is_pressure_explicit = False
            if detected_pressure_column is not None and pandas.notna(
                dataframe_row[detected_pressure_column]
            ):
                try:
                    raw_pressure = float(dataframe_row[detected_pressure_column])
                    pressure_value = max(
                        MINIMUM_PRESSURE_GIGAPASCALS,
                        min(MAXIMUM_PRESSURE_GIGAPASCALS, raw_pressure),
                    )
                    if "pressure_known_mask" in sliced_dataframe.columns and pandas.notna(
                        dataframe_row["pressure_known_mask"]
                    ):
                        is_pressure_explicit = bool(int(dataframe_row["pressure_known_mask"]))
                    else:
                        is_pressure_explicit = pressure_value > 0.0
                except (TypeError, ValueError):
                    pressure_value = 0.0
                    is_pressure_explicit = False

            compound_records_to_query.append(
                {
                    "formula": formula_value,
                    "variables": variables_value,
                    "applied_pressure_gigapascals": pressure_value,
                    "is_pressure_explicitly_measured": is_pressure_explicit,
                }
            )

        streamlit.info(
            f"Tệp CSV có tổng cộng {total_csv_rows:,} dòng. Đã chọn {len(compound_records_to_query)} "
            f"công thức hợp lệ (từ dòng {start_row_index} đến {start_row_index + len(sliced_dataframe) - 1}) "
            f"từ cột '{selected_formula_column}'."
        )
    else:
        multiline_formulas = streamlit.text_area(
            "Danh sách công thức đầu vào",
            value=default_multiline_text,
            height=220,
        )
        for raw_line in multiline_formulas.splitlines():
            stripped_line = raw_line.strip()
            if stripped_line == "":
                continue
            line_parts = [part.strip() for part in stripped_line.split(",")]
            formula_value = line_parts[0]
            variables_value = (
                line_parts[1] if len(line_parts) >= 2 and line_parts[1] != "" else None
            )
            pressure_value = 0.0
            if len(line_parts) >= 3 and line_parts[2] != "":
                try:
                    pressure_value = float(line_parts[2])
                except ValueError:
                    pressure_value = 0.0
            compound_records_to_query.append(
                {
                    "formula": formula_value,
                    "variables": variables_value,
                    "applied_pressure_gigapascals": pressure_value,
                    "is_pressure_explicitly_measured": pressure_value > 0.0,
                }
            )

    if streamlit.button("Chạy sàng lọc hàng loạt", type="primary"):
        total_compound_count = len(compound_records_to_query)
        if total_compound_count == 0:
            streamlit.warning("Vui lòng nhập hoặc chọn ít nhất một công thức hóa học.")
            return

        progress_bar = streamlit.progress(0.0)
        status_message_placeholder = streamlit.empty()

        summary_rows: list[dict] = []
        total_successful_count: int = 0
        total_failed_count: int = 0

        for chunk_start_index in range(0, total_compound_count, CHUNK_SIZE_PER_REQUEST):
            chunk_end_index = min(
                chunk_start_index + CHUNK_SIZE_PER_REQUEST,
                total_compound_count,
            )
            current_chunk_records = compound_records_to_query[
                chunk_start_index:chunk_end_index
            ]

            status_message_placeholder.info(
                f"Đang suy luận tổ hợp 5-Fold V2: lô từ mẫu {chunk_start_index + 1:,} "
                f"đến {chunk_end_index:,} trên tổng số {total_compound_count:,} hợp chất..."
            )

            is_chunk_successful, batch_response_or_error = request_batch_prediction(
                backend_base_address=backend_base_address,
                compound_records=current_chunk_records,
                use_out_of_fold_thresholds=use_out_of_fold_thresholds,
                custom_threshold_override=custom_threshold_override,
            )

            if not is_chunk_successful or not isinstance(batch_response_or_error, dict):
                status_message_placeholder.empty()
                streamlit.error(
                    f"Dừng tại lô {chunk_start_index + 1:,}–{chunk_end_index:,} "
                    f"do lỗi máy chủ API: {batch_response_or_error}"
                )
                return

            total_successful_count += int(batch_response_or_error["successful_count"])
            total_failed_count += int(batch_response_or_error["failed_count"])

            for entry in batch_response_or_error["results"]:
                if entry["status"] == "success" and entry["prediction"] is not None:
                    prediction = entry["prediction"]
                    temperature_information = prediction["critical_temperature_prediction"]
                    detected_family_list = prediction["detected_superconductor_families"]
                    summary_rows.append(
                        {
                            "Công thức gốc": prediction["input_formula"],
                            "Công thức chuẩn hóa": prediction["canonical_formula"],
                            "Áp suất (GPa)": prediction["applied_pressure_gigapascals"],
                            "Cổng FiLM": (
                                "Bật"
                                if prediction.get("pressure_conditioning_active", False)
                                else "Nền"
                            ),
                            "Họ siêu dẫn nhận dạng": (
                                ", ".join(detected_family_list)
                                if len(detected_family_list) > 0
                                else f"Gần nhất: {prediction['top_candidate_family']}"
                            ),
                            "Xác suất cao nhất": prediction["family_predictions"][0][
                                "probability"
                            ],
                            "Tc dự đoán (K)": temperature_information[
                                "predicted_tc_kelvin_mean"
                            ],
                            "Độ lệch chuẩn 5-Fold (±K)": temperature_information[
                                "predicted_tc_kelvin_std"
                            ],
                        }
                    )
                else:
                    summary_rows.append(
                        {
                            "Công thức gốc": "Lỗi phân tích",
                            "Công thức chuẩn hóa": "-",
                            "Áp suất (GPa)": 0.0,
                            "Cổng FiLM": "-",
                            "Họ siêu dẫn nhận dạng": str(
                                entry.get("error_message", "Lỗi")
                            ),
                            "Xác suất cao nhất": 0.0,
                            "Tc dự đoán (K)": 0.0,
                            "Độ lệch chuẩn 5-Fold (±K)": 0.0,
                        }
                    )

            progress_ratio = float(chunk_end_index) / float(total_compound_count)
            progress_bar.progress(progress_ratio)

        status_message_placeholder.empty()
        results_dataframe = pandas.DataFrame(summary_rows)

        streamlit.success(
            f"Hoàn tất sàng lọc {total_successful_count:,}/{total_compound_count:,} "
            f"hợp chất (lỗi phân tích: {total_failed_count:,})."
        )

        if len(results_dataframe) > DISPLAY_TABLE_ROW_LIMIT:
            streamlit.caption(
                f"Đang hiển thị xem trước {DISPLAY_TABLE_ROW_LIMIT:,} dòng đầu tiên "
                f"để đảm bảo hiệu năng trình duyệt. Vui lòng tải tệp CSV bên dưới để xem đầy đủ "
                f"{len(results_dataframe):,} dòng kết quả."
            )
            preview_dataframe = results_dataframe.head(DISPLAY_TABLE_ROW_LIMIT)
        else:
            preview_dataframe = results_dataframe

        streamlit.dataframe(
            preview_dataframe, 
            use_container_width=True, 
            hide_index=True,
            height=420
        )

        comma_separated_values_buffer = input_output.StringIO()
        results_dataframe.to_csv(comma_separated_values_buffer, index=False)
        streamlit.download_button(
            label=f"Tải xuống toàn bộ {len(results_dataframe):,} kết quả CSV",
            data=comma_separated_values_buffer.getvalue(),
            file_name="superconductor_batch_predictions_v2.csv",
            mime="text/csv",
        )


def render_architecture_overview_tab(backend_base_address: str) -> None:
    """Hiển thị tóm tắt kiến trúc Dual-Stream V2 và thông số kiểm định thực nghiệm."""
    streamlit.subheader("Tổng quan kiến trúc Dual-Stream Superconductor Network V2")
    streamlit.markdown(
        """
        Hệ thống phiên bản 2 được xây dựng theo quy trình học sâu hai giai đoạn (Two-Stage Transfer Learning)
        kết hợp điều chế áp suất vật lý Gated FiLM và hàm mất mát hiệu áp suất theo cặp:

        1. **Luồng 1 — Element Transformer Encoder (6 tầng, 8 đầu chú ý, chiều ẩn 256):**
           Mã hóa từng nguyên tố hóa học ($Z \\le 94$) bằng vector nhúng định danh,
           11 thuộc tính hóa lý chuẩn hóa Z-score và đặc trưng tỷ lệ mol, tổng hợp qua **Stoichiometric Attention Pooling**.
        2. **Luồng 2 — Global Composition Residual Stream:**
           Xử lý 22 đặc trưng hóa lý tổng quát (11 trung bình có trọng số và 11 độ lệch chuẩn có trọng số)
           qua hai khối mạng thặng dư (Residual Blocks).
        3. **Tách nhánh phân loại & Điều chế áp suất Gated FiLM:**
           Nhánh phân loại 12 họ sử dụng biểu diễn hóa học bất biến áp suất. Riêng nhánh hồi quy $T_c$
           được điều chế nhân-cộng (scale & shift) qua khối **Gated FiLM** có cổng độ nhạy học từ công thức
           kết hợp mặt nạ trạng thái áp suất (`pressure_known_mask`).
        4. **Huấn luyện hai giai đoạn phiên bản V2:**
           - **Tiền huấn luyện (Pre-training DFT V2):** Tự giám sát trên **54.816** hợp chất DFT với biến đổi logarit
             đối xứng cho tỷ số cạnh ô mạng và nhiệm vụ điền khuyết nguyên tố.
           - **Tinh chỉnh 5-Fold cân bằng đa tiêu chí (NIMS V2):** Học đa nhiệm trên **25.838** bản ghi sạch
             (4.872 công thức duy nhất), kết hợp **Pairwise $\\Delta P$ Loss** trên các cặp đa áp suất
             và chặn hoàn toàn nhiễu nhãn $0\\text{ GPa}$ ở nhóm Hydrides khuyết áp suất.
        """
    )

    benchmark_dataframe = pandas.DataFrame(
        [
            {
                "Mô hình đối chứng (Dữ liệu V2)": "1. Global Composition MLP (No Pretrain)",
                "Record Macro-F1": 0.8734,
                "Record Micro-F1": 0.8824,
                "Formula Macro-F1": 0.7747,
                "Formula Micro-F1": 0.7871,
                "Tc Kelvin MAE (K)": 15.73,
            },
            {
                "Mô hình đối chứng (Dữ liệu V2)": "2. Element Transformer (No Pretrain)",
                "Record Macro-F1": 0.9164,
                "Record Micro-F1": 0.9153,
                "Formula Macro-F1": 0.8345,
                "Formula Micro-F1": 0.8286,
                "Tc Kelvin MAE (K)": 14.17,
            },
            {
                "Mô hình đối chứng (Dữ liệu V2)": "3. Dual-Stream Network (No Pretrain)",
                "Record Macro-F1": 0.9182,
                "Record Micro-F1": 0.9189,
                "Formula Macro-F1": 0.8379,
                "Formula Micro-F1": 0.8349,
                "Tc Kelvin MAE (K)": 14.17,
            },
            {
                "Mô hình đối chứng (Dữ liệu V2)": "4. Dual-Stream + DFT Pretrain + Gated FiLM + Delta-P (Ngưỡng 0.50 - Đang triển khai)",
                "Record Macro-F1": 0.9115,
                "Record Micro-F1": 0.9158,
                "Formula Macro-F1": 0.8308,
                "Formula Micro-F1": 0.8285,
                "Tc Kelvin MAE (K)": 15.39,
            },
            {
                "Mô hình đối chứng (Dữ liệu V2)": "5. Dual-Stream + DFT Pretrain + Gated FiLM + Delta-P (Ngưỡng Out-of-Fold)",
                "Record Macro-F1": 0.9040,
                "Record Micro-F1": 0.9091,
                "Formula Macro-F1": 0.7736,
                "Formula Micro-F1": 0.8229,
                "Tc Kelvin MAE (K)": 15.27,
            },
        ]
    )
    streamlit.markdown("**Bảng tổng hợp kết quả đánh giá chéo 5-Fold trên tập NIMS SuperCon2 V2:**")
    streamlit.dataframe(
        benchmark_dataframe,
        use_container_width=True,
        hide_index=True,
        width=900,
        height=240
    )

    metadata_payload = fetch_backend_metadata(backend_base_address)
    if metadata_payload is not None:
        with streamlit.expander("Xem siêu dữ liệu trực tiếp từ API Backend (/metadata)"):
            streamlit.json(metadata_payload)


def main() -> None:
    """Điểm khởi chạy chính của ứng dụng giao diện Streamlit V2."""
    configure_page_layout()
    streamlit.title("Hệ Thống Nhận Dạng Mẫu Họ Siêu Dẫn & Dự Đoán Nhiệt Độ Tới Hạn Tc (V2)")
    streamlit.caption(
        "Kiến trúc Dual-Stream Neural Network + Gated FiLM (5-Fold Ensemble) | Triển khai tách biệt FastAPI & Streamlit"
    )

    (
        backend_base_address,
        use_out_of_fold_thresholds,
        custom_threshold_override,
    ) = render_sidebar_configuration()

    tab_single, tab_batch, tab_architecture = streamlit.tabs(
        [
            "Phân tích & Giải thích đơn hợp chất",
            "Sàng lọc hàng loạt công thức",
            "Kiến trúc & Kết quả đối chứng V2",
        ]
    )

    with tab_single:
        render_single_prediction_tab(
            backend_base_address=backend_base_address,
            use_out_of_fold_thresholds=use_out_of_fold_thresholds,
            custom_threshold_override=custom_threshold_override,
        )

    with tab_batch:
        render_batch_screening_tab(
            backend_base_address=backend_base_address,
            use_out_of_fold_thresholds=use_out_of_fold_thresholds,
            custom_threshold_override=custom_threshold_override,
        )

    with tab_architecture:
        render_architecture_overview_tab(backend_base_address=backend_base_address)


if __name__ == "__main__":
    main()