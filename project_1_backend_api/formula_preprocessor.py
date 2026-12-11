"""
Mô-đun tiền xử lý chuỗi công thức hóa học phiên bản 2 và mã hóa thành các tensor
đầu vào tương thích hoàn toàn với kiến trúc DualStreamSuperconductorNetwork V2.
"""

import ast as abstract_syntax_tree
import math
import re as regular_expression

import numpy
import torch


MAXIMUM_ELEMENTS_PER_COMPOUND: int = 10
DEFAULT_DOPING_VALUE: float = 0.05
MAXIMUM_ATOMIC_NUMBER: int = 118
MAXIMUM_PHYSICAL_ATOMIC_NUMBER: int = 94
ELEMENT_PROPERTY_DIMENSION: int = 11
MINIMUM_DOPING_VALUE: float = 0.0
MAXIMUM_DOPING_VALUE: float = 5.0
MINIMUM_PRESSURE_GIGAPASCALS: float = 0.0
MAXIMUM_PRESSURE_GIGAPASCALS: float = 500.0
NUMERICAL_STABILITY_EPSILON: float = 1e-8
DEFAULT_CLASSIFICATION_THRESHOLD: float = 0.50

SUPERCONDUCTOR_CLASS_NAMES: list[str] = [
    "Alloys",
    "Oxides",
    "Pnictides",
    "Iron-pnictides",
    "Chalcogenides",
    "Borides",
    "Iron-chalcogenides",
    "Cuprates",
    "Fluorides",
    "Carbides",
    "Hydrides",
    "Nitrides",
]

SUPERCONDUCTOR_CLASS_DESCRIPTIONS_VIETNAMESE: dict[str, str] = {
    "Alloys": "Hợp kim siêu dẫn kim loại / liên kim loại",
    "Oxides": "Vật liệu siêu dẫn nền oxit",
    "Pnictides": "Hợp chất siêu dẫn nhóm Pnictogen (P, As, Sb, Bi)",
    "Iron-pnictides": "Siêu dẫn họ sắt-pnictide (nền Fe-As / Fe-P)",
    "Chalcogenides": "Hợp chất siêu dẫn nhóm Chalcogen (S, Se, Te)",
    "Borides": "Hợp chất siêu dẫn nền Bo (như MgB2)",
    "Iron-chalcogenides": "Siêu dẫn họ sắt-chalcogenide (nền Fe-Se / Fe-Te)",
    "Cuprates": "Siêu dẫn nhiệt độ cao nền đồng-oxit (Cu-O)",
    "Fluorides": "Hợp chất siêu dẫn chứa Flo",
    "Carbides": "Hợp chất siêu dẫn nền Cacbon",
    "Hydrides": "Siêu dẫn giàu Hydro (thường cần áp suất cao GPa)",
    "Nitrides": "Hợp chất siêu dẫn nền Nitơ",
}

# Ngưỡng cắt tối ưu trung bình 5-Fold thu được từ đánh giá Out-of-Fold phiên bản V2
V2_OUT_OF_FOLD_CLASSIFICATION_THRESHOLDS: list[float] = [
    0.468,  # Alloys
    0.546,  # Oxides
    0.316,  # Pnictides
    0.760,  # Iron-pnictides
    0.258,  # Chalcogenides
    0.502,  # Borides
    0.532,  # Iron-chalcogenides
    0.694,  # Cuprates
    0.606,  # Fluorides
    0.664,  # Carbides
    0.392,  # Hydrides
    0.392,  # Nitrides
]

# Bảng thuộc tính hóa lý của 118 nguyên tố hóa học:
# Ký hiệu: (Số hiệu Z, Khối lượng nguyên tử, Độ âm điện Pauling, Bán kính cộng hóa trị pm,
#           Năng lượng ion hóa thứ nhất eV, Chu kỳ, Nhóm, Electron hóa trị s, p, d, f)
PERIODIC_TABLE_PROPERTIES: dict[str, tuple[float, ...]] = {
    "H":   (1,   1.008,   2.20, 31,  13.598, 1, 1,  1, 0, 0,  0),
    "He":  (2,   4.0026,  0.00, 28,  24.587, 1, 18, 2, 0, 0,  0),
    "Li":  (3,   6.94,    0.98, 128, 5.392,  2, 1,  1, 0, 0,  0),
    "Be":  (4,   9.0122,  1.57, 96,  9.323,  2, 2,  2, 0, 0,  0),
    "B":   (5,   10.81,   2.04, 84,  8.298,  2, 13, 2, 1, 0,  0),
    "C":   (6,   12.011,  2.55, 76,  11.260, 2, 14, 2, 2, 0,  0),
    "N":   (7,   14.007,  3.04, 71,  14.534, 2, 15, 2, 3, 0,  0),
    "O":   (8,   15.999,  3.44, 66,  13.618, 2, 16, 2, 4, 0,  0),
    "F":   (9,   18.998,  3.98, 57,  17.423, 2, 17, 2, 5, 0,  0),
    "Ne":  (10,  20.180,  0.00, 58,  21.565, 2, 18, 2, 6, 0,  0),
    "Na":  (11,  22.990,  0.93, 166, 5.139,  3, 1,  1, 0, 0,  0),
    "Mg":  (12,  24.305,  1.31, 141, 7.646,  3, 2,  2, 0, 0,  0),
    "Al":  (13,  26.982,  1.61, 121, 5.986,  3, 13, 2, 1, 0,  0),
    "Si":  (14,  28.085,  1.90, 111, 8.152,  3, 14, 2, 2, 0,  0),
    "P":   (15,  30.974,  2.19, 107, 10.487, 3, 15, 2, 3, 0,  0),
    "S":   (16,  32.06,   2.58, 105, 10.360, 3, 16, 2, 4, 0,  0),
    "Cl":  (17,  35.45,   3.16, 102, 12.968, 3, 17, 2, 5, 0,  0),
    "Ar":  (18,  39.948,  0.00, 106, 15.760, 3, 18, 2, 6, 0,  0),
    "K":   (19,  39.098,  0.82, 203, 4.341,  4, 1,  1, 0, 0,  0),
    "Ca":  (20,  40.078,  1.00, 176, 6.113,  4, 2,  2, 0, 0,  0),
    "Sc":  (21,  44.956,  1.36, 170, 6.561,  4, 3,  2, 0, 1,  0),
    "Ti":  (22,  47.867,  1.54, 160, 6.828,  4, 4,  2, 0, 2,  0),
    "V":   (23,  50.942,  1.63, 153, 6.746,  4, 5,  2, 0, 3,  0),
    "Cr":  (24,  51.996,  1.66, 139, 6.767,  4, 6,  1, 0, 5,  0),
    "Mn":  (25,  54.938,  1.55, 139, 7.434,  4, 7,  2, 0, 5,  0),
    "Fe":  (26,  55.845,  1.83, 132, 7.902,  4, 8,  2, 0, 6,  0),
    "Co":  (27,  58.933,  1.88, 126, 7.881,  4, 9,  2, 0, 7,  0),
    "Ni":  (28,  58.693,  1.91, 124, 7.640,  4, 10, 2, 0, 8,  0),
    "Cu":  (29,  63.546,  1.90, 132, 7.726,  4, 11, 1, 0, 10, 0),
    "Zn":  (30,  65.38,   1.65, 122, 9.394,  4, 12, 2, 0, 10, 0),
    "Ga":  (31,  69.723,  1.81, 122, 5.999,  4, 13, 2, 1, 10, 0),
    "Ge":  (32,  72.630,  2.01, 120, 7.899,  4, 14, 2, 2, 10, 0),
    "As":  (33,  74.922,  2.18, 119, 9.789,  4, 15, 2, 3, 10, 0),
    "Se":  (34,  78.971,  2.55, 120, 9.752,  4, 16, 2, 4, 10, 0),
    "Br":  (35,  79.904,  2.96, 120, 11.814, 4, 17, 2, 5, 10, 0),
    "Kr":  (36,  83.798,  3.00, 116, 14.000, 4, 18, 2, 6, 10, 0),
    "Rb":  (37,  85.468,  0.82, 220, 4.177,  5, 1,  1, 0, 0,  0),
    "Sr":  (38,  87.62,   0.95, 195, 5.695,  5, 2,  2, 0, 0,  0),
    "Y":   (39,  88.906,  1.22, 190, 6.217,  5, 3,  2, 0, 1,  0),
    "Zr":  (40,  91.224,  1.33, 175, 6.634,  5, 4,  2, 0, 2,  0),
    "Nb":  (41,  92.906,  1.60, 164, 6.759,  5, 5,  1, 0, 4,  0),
    "Mo":  (42,  95.95,   2.16, 154, 7.092,  5, 6,  1, 0, 5,  0),
    "Tc":  (43,  98.0,    1.90, 147, 7.280,  5, 7,  2, 0, 5,  0),
    "Ru":  (44,  101.07,  2.20, 146, 7.361,  5, 8,  1, 0, 7,  0),
    "Rh":  (45,  102.91,  2.28, 142, 7.459,  5, 9,  1, 0, 8,  0),
    "Pd":  (46,  106.42,  2.20, 139, 8.337,  5, 10, 0, 0, 10, 0),
    "Ag":  (47,  107.87,  1.93, 145, 7.576,  5, 11, 1, 0, 10, 0),
    "Cd":  (48,  112.41,  1.69, 144, 8.994,  5, 12, 2, 0, 10, 0),
    "In":  (49,  114.82,  1.78, 142, 5.786,  5, 13, 2, 1, 10, 0),
    "Sn":  (50,  118.71,  1.96, 139, 7.344,  5, 14, 2, 2, 10, 0),
    "Sb":  (51,  121.76,  2.05, 139, 8.608,  5, 15, 2, 3, 10, 0),
    "Te":  (52,  127.60,  2.10, 138, 9.010,  5, 16, 2, 4, 10, 0),
    "I":   (53,  126.90,  2.66, 139, 10.451, 5, 17, 2, 5, 10, 0),
    "Xe":  (54,  131.29,  2.60, 140, 12.130, 5, 18, 2, 6, 10, 0),
    "Cs":  (55,  132.91,  0.79, 244, 3.894,  6, 1,  1, 0, 0,  0),
    "Ba":  (56,  137.33,  0.89, 215, 5.212,  6, 2,  2, 0, 0,  0),
    "La":  (57,  138.91,  1.10, 207, 5.577,  6, 3,  2, 0, 1,  0),
    "Ce":  (58,  140.12,  1.12, 204, 5.539,  6, 3,  2, 0, 1,  1),
    "Pr":  (59,  140.91,  1.13, 203, 5.473,  6, 3,  2, 0, 0,  3),
    "Nd":  (60,  144.24,  1.14, 201, 5.525,  6, 3,  2, 0, 0,  4),
    "Pm":  (61,  145.0,   1.13, 199, 5.582,  6, 3,  2, 0, 0,  5),
    "Sm":  (62,  150.36,  1.17, 198, 5.644,  6, 3,  2, 0, 0,  6),
    "Eu":  (63,  151.96,  1.20, 198, 5.670,  6, 3,  2, 0, 0,  7),
    "Gd":  (64,  157.25,  1.20, 196, 6.150,  6, 3,  2, 0, 1,  7),
    "Tb":  (65,  158.93,  1.10, 194, 5.864,  6, 3,  2, 0, 0,  9),
    "Dy":  (66,  162.50,  1.22, 192, 5.939,  6, 3,  2, 0, 0,  10),
    "Ho":  (67,  164.93,  1.23, 192, 6.022,  6, 3,  2, 0, 0,  11),
    "Er":  (68,  167.26,  1.24, 189, 6.108,  6, 3,  2, 0, 0,  12),
    "Tm":  (69,  168.93,  1.25, 190, 6.184,  6, 3,  2, 0, 0,  13),
    "Yb":  (70,  173.05,  1.10, 187, 6.254,  6, 3,  2, 0, 0,  14),
    "Lu":  (71,  174.97,  1.27, 187, 5.426,  6, 3,  2, 0, 1,  14),
    "Hf":  (72,  178.49,  1.30, 175, 6.825,  6, 4,  2, 0, 2,  14),
    "Ta":  (73,  180.95,  1.50, 170, 7.550,  6, 5,  2, 0, 3,  14),
    "W":   (74,  183.84,  2.36, 162, 7.864,  6, 6,  2, 0, 4,  14),
    "Re":  (75,  186.21,  1.90, 151, 7.834,  6, 7,  2, 0, 5,  14),
    "Os":  (76,  190.23,  2.20, 144, 8.438,  6, 8,  2, 0, 6,  14),
    "Ir":  (77,  192.22,  2.20, 141, 8.967,  6, 9,  2, 0, 7,  14),
    "Pt":  (78,  195.08,  2.28, 136, 8.959,  6, 10, 1, 0, 9,  14),
    "Au":  (79,  196.97,  2.54, 136, 9.226,  6, 11, 1, 0, 10, 14),
    "Hg":  (80,  200.59,  2.00, 132, 10.438, 6, 12, 2, 0, 10, 14),
    "Tl":  (81,  204.38,  1.62, 145, 6.108,  6, 13, 2, 1, 10, 14),
    "Pb":  (82,  207.2,   1.87, 146, 7.417,  6, 14, 2, 2, 10, 14),
    "Bi":  (83,  208.98,  2.02, 148, 7.286,  6, 15, 2, 3, 10, 14),
    "Po":  (84,  209.0,   2.00, 140, 8.414,  6, 16, 2, 4, 10, 14),
    "At":  (85,  210.0,   2.20, 150, 9.318,  6, 17, 2, 5, 10, 14),
    "Rn":  (86,  222.0,   2.20, 150, 10.749, 6, 18, 2, 6, 10, 14),
    "Fr":  (87,  223.0,   0.70, 260, 4.073,  7, 1,  1, 0, 0,  0),
    "Ra":  (88,  226.0,   0.90, 221, 5.278,  7, 2,  2, 0, 0,  0),
    "Ac":  (89,  227.0,   1.10, 215, 5.170,  7, 3,  2, 0, 1,  0),
    "Th":  (90,  232.04,  1.30, 206, 6.307,  7, 3,  2, 0, 2,  0),
    "Pa":  (91,  231.04,  1.50, 200, 5.890,  7, 3,  2, 0, 1,  2),
    "U":   (92,  238.03,  1.38, 196, 6.194,  7, 3,  2, 0, 1,  3),
    "Np":  (93,  237.0,   1.36, 190, 6.266,  7, 3,  2, 0, 1,  4),
    "Pu":  (94,  244.0,   1.28, 187, 6.026,  7, 3,  2, 0, 0,  6),
    "Am":  (95,  243.0,   1.13, 180, 5.974,  7, 3,  2, 0, 0,  7),
    "Cm":  (96,  247.0,   1.28, 169, 5.991,  7, 3,  2, 0, 1,  7),
    "Bk":  (97,  247.0,   1.30, 168, 6.198,  7, 3,  2, 0, 0,  9),
    "Cf":  (98,  251.0,   1.30, 168, 6.282,  7, 3,  2, 0, 0,  10),
    "Es":  (99,  252.0,   1.30, 165, 6.420,  7, 3,  2, 0, 0,  11),
    "Fm":  (100, 257.0,   1.30, 167, 6.500,  7, 3,  2, 0, 0,  12),
    "Md":  (101, 258.0,   1.30, 173, 6.580,  7, 3,  2, 0, 0,  13),
    "No":  (102, 259.0,   1.30, 176, 6.650,  7, 3,  2, 0, 0,  14),
    "Lr":  (103, 266.0,   1.30, 161, 4.900,  7, 3,  2, 0, 1,  14),
    "Rf":  (104, 267.0,   1.30, 157, 6.000,  7, 4,  2, 0, 2,  14),
    "Db":  (105, 268.0,   1.30, 149, 6.800,  7, 5,  2, 0, 3,  14),
    "Sg":  (106, 269.0,   1.30, 143, 7.800,  7, 6,  2, 0, 4,  14),
    "Bh":  (107, 270.0,   1.30, 141, 7.700,  7, 7,  2, 0, 5,  14),
    "Hs":  (108, 277.0,   1.30, 134, 7.600,  7, 8,  2, 0, 6,  14),
    "Mt":  (109, 278.0,   1.30, 129, 8.000,  7, 9,  2, 0, 7,  14),
    "Ds":  (110, 281.0,   1.30, 128, 9.600,  7, 10, 2, 0, 8,  14),
    "Rg":  (111, 282.0,   1.30, 121, 10.600, 7, 11, 1, 0, 10, 14),
    "Cn":  (112, 285.0,   1.30, 122, 11.970, 7, 12, 2, 0, 10, 14),
    "Nh":  (113, 286.0,   1.30, 136, 7.310,  7, 13, 2, 1, 10, 14),
    "Fl":  (114, 289.0,   1.30, 143, 8.539,  7, 14, 2, 2, 10, 14),
    "Mc":  (115, 290.0,   1.30, 162, 5.580,  7, 15, 2, 3, 10, 14),
    "Lv":  (116, 293.0,   1.30, 175, 6.860,  7, 16, 2, 4, 10, 14),
    "Ts":  (117, 294.0,   1.30, 165, 7.700,  7, 17, 2, 5, 10, 14),
    "Og":  (118, 294.0,   1.30, 157, 8.840,  7, 18, 2, 6, 10, 14),
}

VALID_PHYSICAL_ELEMENTS: set[str] = {
    element_symbol
    for element_symbol, property_tuple in PERIODIC_TABLE_PROPERTIES.items()
    if int(property_tuple[0]) <= MAXIMUM_PHYSICAL_ATOMIC_NUMBER
}

ATOMIC_NUMBER_TO_SYMBOL: dict[int, str] = {
    int(property_tuple[0]): element_symbol
    for element_symbol, property_tuple in PERIODIC_TABLE_PROPERTIES.items()
}


def build_element_property_tensors() -> tuple[torch.Tensor, torch.Tensor]:
    """
    Xây dựng ma trận thuộc tính hóa lý thô và chuẩn hóa Z-score kích thước [119, 11].
    Trung bình và độ lệch chuẩn chỉ tính trên 94 nguyên tố vật lý (Z = 1..94)
    để khớp tuyệt đối với quy trình tiền xử lý V2.
    """
    table_row_count = MAXIMUM_ATOMIC_NUMBER + 1
    raw_feature_matrix = numpy.zeros(
        (table_row_count, ELEMENT_PROPERTY_DIMENSION),
        dtype=numpy.float32,
    )
    for property_tuple in PERIODIC_TABLE_PROPERTIES.values():
        atomic_number = int(property_tuple[0])
        raw_feature_matrix[atomic_number] = numpy.array(
            property_tuple,
            dtype=numpy.float32,
        )

    physical_element_rows = raw_feature_matrix[1 : MAXIMUM_PHYSICAL_ATOMIC_NUMBER + 1]
    feature_mean = physical_element_rows.mean(axis=0, keepdims=True)
    feature_standard_deviation = (
        physical_element_rows.std(axis=0, keepdims=True) + NUMERICAL_STABILITY_EPSILON
    )

    normalized_feature_matrix = numpy.zeros(
        (table_row_count, ELEMENT_PROPERTY_DIMENSION),
        dtype=numpy.float32,
    )
    normalized_feature_matrix[1:table_row_count] = (
        raw_feature_matrix[1:table_row_count] - feature_mean
    ) / feature_standard_deviation

    return (
        torch.tensor(raw_feature_matrix, dtype=torch.float32),
        torch.tensor(normalized_feature_matrix, dtype=torch.float32),
    )


def evaluate_arithmetic_abstract_syntax_node(syntax_node: abstract_syntax_tree.AST) -> float:
    """Đánh giá an toàn biểu thức số học qua cây cú pháp AST mà không dùng eval."""
    if isinstance(syntax_node, abstract_syntax_tree.Expression):
        return evaluate_arithmetic_abstract_syntax_node(syntax_node.body)
    if isinstance(syntax_node, abstract_syntax_tree.Constant) and isinstance(
        syntax_node.value, (int, float)
    ):
        return float(syntax_node.value)
    if isinstance(syntax_node, abstract_syntax_tree.UnaryOp):
        operand_value = evaluate_arithmetic_abstract_syntax_node(syntax_node.operand)
        if isinstance(syntax_node.op, abstract_syntax_tree.UAdd):
            return +operand_value
        if isinstance(syntax_node.op, abstract_syntax_tree.USub):
            return -operand_value
        raise ValueError("Phép toán một ngôi không được hỗ trợ.")
    if isinstance(syntax_node, abstract_syntax_tree.BinOp):
        left_value = evaluate_arithmetic_abstract_syntax_node(syntax_node.left)
        right_value = evaluate_arithmetic_abstract_syntax_node(syntax_node.right)
        if isinstance(syntax_node.op, abstract_syntax_tree.Add):
            return left_value + right_value
        if isinstance(syntax_node.op, abstract_syntax_tree.Sub):
            return left_value - right_value
        if isinstance(syntax_node.op, abstract_syntax_tree.Mult):
            return left_value * right_value
        if isinstance(syntax_node.op, abstract_syntax_tree.Div):
            if abs(right_value) < 1e-12:
                raise ZeroDivisionError("Chia cho không trong biểu thức tỷ lượng.")
            return left_value / right_value
        raise ValueError("Phép toán hai ngôi không được hỗ trợ.")
    raise ValueError("Nút cú pháp không hợp lệ trong biểu thức tỷ lượng.")


def extract_variable_assignments(variables_text: str | None) -> dict[str, float]:
    """
    Trích xuất giá trị số của các biến pha tạp (x, y, z, δ, delta...) từ chuỗi mô tả biến,
    hỗ trợ cả dạng gán trực tiếp (x=0.15) và dạng khoảng (0.1 <= x <= 0.3 hoặc x=0.1-0.3).
    """
    variable_map: dict[str, float] = {}
    if variables_text is None or str(variables_text).strip() == "":
        return variable_map

    cleaned_variables = (
        str(variables_text)
        .replace("−", "-")
        .replace("–", "-")
        .replace("—", "-")
    )

    exact_matches = regular_expression.findall(
        r"\b([a-zδ]|delta)\s*=\s*([0-9]+(?:\.[0-9]+)?)",
        cleaned_variables,
        flags=regular_expression.IGNORECASE,
    )
    for variable_name, numeric_string in exact_matches:
        parsed_value = float(numeric_string)
        if MINIMUM_DOPING_VALUE <= parsed_value <= MAXIMUM_DOPING_VALUE:
            variable_map[variable_name.lower()] = parsed_value

    bounded_range_matches = regular_expression.findall(
        r"([0-9]+(?:\.[0-9]+)?)\s*(?:<=|≤|<)\s*([a-zδ]|delta)\s*(?:<=|≤|<)\s*([0-9]+(?:\.[0-9]+)?)",
        cleaned_variables,
        flags=regular_expression.IGNORECASE,
    )
    for lower_string, variable_name, upper_string in bounded_range_matches:
        normalized_name = variable_name.lower()
        if normalized_name in variable_map:
            continue
        midpoint_value = (float(lower_string) + float(upper_string)) / 2.0
        if MINIMUM_DOPING_VALUE <= midpoint_value <= MAXIMUM_DOPING_VALUE:
            variable_map[normalized_name] = midpoint_value

    dash_range_matches = regular_expression.findall(
        r"\b([a-zδ]|delta)\s*=\s*([0-9]+(?:\.[0-9]+)?)\s*(?:-|~|\bto\b)\s*([0-9]+(?:\.[0-9]+)?)",
        cleaned_variables,
        flags=regular_expression.IGNORECASE,
    )
    for variable_name, lower_string, upper_string in dash_range_matches:
        normalized_name = variable_name.lower()
        if normalized_name in variable_map:
            continue
        midpoint_value = (float(lower_string) + float(upper_string)) / 2.0
        if MINIMUM_DOPING_VALUE <= midpoint_value <= MAXIMUM_DOPING_VALUE:
            variable_map[normalized_name] = midpoint_value

    return variable_map


def evaluate_stoichiometric_expression(
    expression_text: str,
    variable_map: dict[str, float],
) -> float:
    """
    Tính giá trị tỷ lượng an toàn từ biểu thức số học, hỗ trợ phép nhân ngầm
    (ví dụ: '1-2y', '2x', '10±x') và thay thế biến pha tạp bằng giá trị đã trích xuất.
    """
    if not expression_text or expression_text.strip() == "":
        return 1.0

    cleaned_expression = (
        expression_text.strip()
        .replace("−", "-")
        .replace("–", "-")
        .replace("—", "-")
    )

    if "±" in cleaned_expression:
        base_part = cleaned_expression.split("±")[0].strip()
        cleaned_expression = base_part if base_part != "" else str(DEFAULT_DOPING_VALUE)

    if regular_expression.search(r"[a-zA-ZδΔ]", cleaned_expression):
        cleaned_expression = regular_expression.sub(
            r"([0-9\.])([a-zA-ZδΔ\(])",
            r"\1*\2",
            cleaned_expression,
        )
        cleaned_expression = regular_expression.sub(
            r"([a-zA-ZδΔ\)])([0-9\(])",
            r"\1*\2",
            cleaned_expression,
        )

        ordered_variable_names = sorted(variable_map.keys(), key=len, reverse=True)
        for variable_name in ordered_variable_names:
            cleaned_expression = regular_expression.sub(
                regular_expression.escape(variable_name),
                f"({variable_map[variable_name]})",
                cleaned_expression,
                flags=regular_expression.IGNORECASE,
            )

        if regular_expression.search(r"[a-zA-ZδΔ]", cleaned_expression):
            cleaned_expression = regular_expression.sub(
                r"[a-zA-ZδΔ]+",
                f"({DEFAULT_DOPING_VALUE})",
                cleaned_expression,
            )

    if not regular_expression.fullmatch(r"[0-9\.\+\-\*\/\(\)\s]+", cleaned_expression):
        return 1.0

    try:
        parsed_tree = abstract_syntax_tree.parse(cleaned_expression, mode="eval")
        evaluated_result = evaluate_arithmetic_abstract_syntax_node(parsed_tree)
        if (
            math.isnan(evaluated_result)
            or math.isinf(evaluated_result)
            or evaluated_result <= 0.0
        ):
            return DEFAULT_DOPING_VALUE
        return evaluated_result
    except Exception:
        return DEFAULT_DOPING_VALUE


def parse_chemical_formula(
    formula_text: str,
    variables_text: str | None = None,
) -> dict[str, float]:
    """
    Phân tích chuỗi công thức hóa học phiên bản 2:
    - Khớp tiền tố nguyên tố hợp lệ (Z <= 94) để tách đúng các dạng Fx, Kx, Srx, Oy.
    - Hỗ trợ ngoặc lồng nhau, dấu ngậm nước, phép nhân ngầm và biến pha tạp.
    """
    if formula_text is None:
        return {}

    cleaned_formula = str(formula_text).strip().replace(" ", "")
    cleaned_formula = (
        cleaned_formula.replace("−", "-")
        .replace("–", "-")
        .replace("—", "-")
        .replace("[", "(")
        .replace("]", ")")
        .replace("{", "(")
        .replace("}", ")")
    )

    if cleaned_formula == "":
        return {}

    variable_map = extract_variable_assignments(variables_text)
    hydrate_segments = regular_expression.split(r"[·•\*]", cleaned_formula)
    total_element_counts: dict[str, float] = {}

    for segment_text in hydrate_segments:
        if segment_text == "":
            continue

        leading_multiplier = 1.0
        leading_match = regular_expression.match(
            r"^([0-9]+(?:\.[0-9]+)?)(?=[A-Z\(])",
            segment_text,
        )
        if leading_match:
            leading_multiplier = float(leading_match.group(1))
            segment_text = segment_text[leading_match.end() :]

        composition_stack: list[dict[str, float]] = [{}]
        character_index = 0
        segment_length = len(segment_text)

        while character_index < segment_length:
            current_character = segment_text[character_index]

            if current_character == "(":
                composition_stack.append({})
                character_index += 1

            elif current_character == ")":
                character_index += 1
                multiplier_start = character_index
                while (
                    character_index < segment_length
                    and segment_text[character_index] not in "()ABCDEFGHIJKLMNOPQRSTUVWXYZ"
                ):
                    character_index += 1
                multiplier_expression = segment_text[multiplier_start:character_index]
                group_multiplier = evaluate_stoichiometric_expression(
                    multiplier_expression,
                    variable_map,
                )

                if len(composition_stack) > 1:
                    completed_group = composition_stack.pop()
                    parent_group = composition_stack[-1]
                    for element_symbol, element_amount in completed_group.items():
                        parent_group[element_symbol] = (
                            parent_group.get(element_symbol, 0.0)
                            + element_amount * group_multiplier
                        )

            elif current_character.isupper():
                matched_symbol: str | None = None
                if (
                    character_index + 1 < segment_length
                    and segment_text[character_index + 1].islower()
                ):
                    two_letter_candidate = segment_text[character_index : character_index + 2]
                    if two_letter_candidate in VALID_PHYSICAL_ELEMENTS:
                        matched_symbol = two_letter_candidate
                        character_index += 2

                if matched_symbol is None:
                    one_letter_candidate = segment_text[character_index]
                    if one_letter_candidate in VALID_PHYSICAL_ELEMENTS:
                        matched_symbol = one_letter_candidate
                        character_index += 1
                    else:
                        character_index += 1
                        while (
                            character_index < segment_length
                            and segment_text[character_index].islower()
                        ):
                            character_index += 1

                amount_start = character_index
                while (
                    character_index < segment_length
                    and segment_text[character_index] not in "()ABCDEFGHIJKLMNOPQRSTUVWXYZ"
                ):
                    character_index += 1
                amount_expression = segment_text[amount_start:character_index]

                if matched_symbol is not None:
                    element_amount = evaluate_stoichiometric_expression(
                        amount_expression,
                        variable_map,
                    )
                    current_group = composition_stack[-1]
                    current_group[matched_symbol] = (
                        current_group.get(matched_symbol, 0.0) + element_amount
                    )
            else:
                character_index += 1

        while len(composition_stack) > 1:
            remaining_group = composition_stack.pop()
            parent_group = composition_stack[-1]
            for element_symbol, element_amount in remaining_group.items():
                parent_group[element_symbol] = (
                    parent_group.get(element_symbol, 0.0) + element_amount
                )

        for element_symbol, element_amount in composition_stack[0].items():
            if element_amount > 0.0:
                total_element_counts[element_symbol] = (
                    total_element_counts.get(element_symbol, 0.0)
                    + element_amount * leading_multiplier
                )

    total_moles = sum(total_element_counts.values())
    if total_moles <= 0.0:
        return {}

    return {
        element_symbol: element_amount / total_moles
        for element_symbol, element_amount in total_element_counts.items()
        if element_amount > 0.0
    }


def encode_composition_to_tensors(
    normalized_fractions: dict[str, float],
) -> tuple[str, numpy.ndarray, numpy.ndarray, numpy.ndarray, list[dict[str, float | int | str]]]:
    """
    Chuyển từ điển thành phần nguyên tố thành chuỗi chuẩn hóa, mảng ID nguyên tử [10],
    mảng tỷ lệ mol [10], mặt nạ padding [10] và danh sách chi tiết từng nguyên tố.
    """
    sorted_elements = sorted(
        normalized_fractions.items(),
        key=lambda item_pair: PERIODIC_TABLE_PROPERTIES[item_pair[0]][0],
    )

    if len(sorted_elements) > MAXIMUM_ELEMENTS_PER_COMPOUND:
        sorted_elements = sorted(
            sorted_elements,
            key=lambda item_pair: item_pair[1],
            reverse=True,
        )[:MAXIMUM_ELEMENTS_PER_COMPOUND]
        sorted_elements = sorted(
            sorted_elements,
            key=lambda item_pair: PERIODIC_TABLE_PROPERTIES[item_pair[0]][0],
        )

    subset_sum = sum(fraction_value for _, fraction_value in sorted_elements)
    normalized_sorted_elements = [
        (element_symbol, fraction_value / subset_sum)
        for element_symbol, fraction_value in sorted_elements
    ]

    canonical_formula = "".join(
        f"{element_symbol}{fraction_value:.4f}"
        for element_symbol, fraction_value in normalized_sorted_elements
    )

    element_ids = numpy.zeros(MAXIMUM_ELEMENTS_PER_COMPOUND, dtype=numpy.int64)
    element_fractions = numpy.zeros(MAXIMUM_ELEMENTS_PER_COMPOUND, dtype=numpy.float32)
    padding_mask = numpy.ones(MAXIMUM_ELEMENTS_PER_COMPOUND, dtype=bool)
    element_details: list[dict[str, float | int | str]] = []

    for slot_index, (element_symbol, fraction_value) in enumerate(normalized_sorted_elements):
        atomic_number = int(PERIODIC_TABLE_PROPERTIES[element_symbol][0])
        element_ids[slot_index] = atomic_number
        element_fractions[slot_index] = fraction_value
        padding_mask[slot_index] = False
        element_details.append(
            {
                "symbol": element_symbol,
                "atomic_number": atomic_number,
                "molar_fraction": round(float(fraction_value), 6),
                "molar_percentage": round(float(fraction_value * 100.0), 2),
            }
        )

    return (
        canonical_formula,
        element_ids,
        element_fractions,
        padding_mask,
        element_details,
    )