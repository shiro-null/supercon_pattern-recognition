"""
Kiến trúc mạng nơ-ron hai luồng thuần PyTorch phiên bản 2 cho bài toán
nhận dạng mẫu họ siêu dẫn và hồi quy nhiệt độ tới hạn có điều chế áp suất
bằng cơ chế Gated FiLM và hàm mất mát hiệu áp suất theo cặp (Pairwise Delta-P Loss).
"""

from collections import Counter
import math
import numpy
from sklearn.metrics import f1_score, mean_absolute_error, mean_squared_error
import torch
import torch.nn
import torch.nn.functional


MAXIMUM_ATOMIC_NUMBER: int = 118
MASK_TOKEN_INDEX: int = 119
EMBEDDING_TABLE_SIZE: int = 120
ELEMENT_PROPERTY_DIMENSION: int = 11
MAXIMUM_PRESSURE_GIGAPASCALS: float = 500.0


class ExplicitMultiHeadElementAttention(torch.nn.Module):
    """
    Khối tự chú ý đa đầu (Multi-Head Self-Attention) được viết tường minh
    từng phép chiếu truy vấn, khóa và giá trị để trích xuất mẫu tương tác
    giữa các cặp nguyên tố trong công thức hóa học.
    """

    def __init__(
        self,
        hidden_dimension: int,
        number_of_heads: int,
        dropout_probability: float,
    ) -> None:
        super().__init__()
        if hidden_dimension % number_of_heads != 0:
            raise ValueError(
                "Chiều ẩn hidden_dimension phải chia hết cho số đầu chú ý number_of_heads."
            )

        self.hidden_dimension: int = hidden_dimension
        self.number_of_heads: int = number_of_heads
        self.head_dimension: int = hidden_dimension // number_of_heads
        self.attention_scaling_factor: float = 1.0 / math.sqrt(float(self.head_dimension))

        self.query_projection = torch.nn.Linear(hidden_dimension, hidden_dimension, bias=False)
        self.key_projection = torch.nn.Linear(hidden_dimension, hidden_dimension, bias=False)
        self.value_projection = torch.nn.Linear(hidden_dimension, hidden_dimension, bias=False)
        self.output_projection = torch.nn.Linear(hidden_dimension, hidden_dimension, bias=True)
        self.attention_dropout = torch.nn.Dropout(dropout_probability)

    def forward(
        self,
        sequence_tensor: torch.Tensor,
        padding_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        batch_size, sequence_length, _ = sequence_tensor.shape

        query_heads = (
            self.query_projection(sequence_tensor)
            .view(batch_size, sequence_length, self.number_of_heads, self.head_dimension)
            .transpose(1, 2)
        )
        key_heads = (
            self.key_projection(sequence_tensor)
            .view(batch_size, sequence_length, self.number_of_heads, self.head_dimension)
            .transpose(1, 2)
        )
        value_heads = (
            self.value_projection(sequence_tensor)
            .view(batch_size, sequence_length, self.number_of_heads, self.head_dimension)
            .transpose(1, 2)
        )

        raw_attention_logits = (
            torch.matmul(query_heads, key_heads.transpose(-2, -1))
            * self.attention_scaling_factor
        )

        expanded_key_padding_mask = padding_mask.unsqueeze(1).unsqueeze(2)
        masked_attention_logits = raw_attention_logits.masked_fill(
            expanded_key_padding_mask,
            -1e9,
        )

        attention_probabilities = torch.softmax(masked_attention_logits, dim=-1)
        valid_query_mask = (
            (~padding_mask)
            .unsqueeze(1)
            .unsqueeze(-1)
            .to(dtype=attention_probabilities.dtype)
        )
        attention_probabilities = attention_probabilities * valid_query_mask

        dropped_attention_probabilities = self.attention_dropout(attention_probabilities)
        attended_value_heads = torch.matmul(dropped_attention_probabilities, value_heads)

        concatenated_heads = (
            attended_value_heads.transpose(1, 2)
            .contiguous()
            .view(batch_size, sequence_length, self.hidden_dimension)
        )
        projected_output = self.output_projection(concatenated_heads)
        return projected_output, attention_probabilities


class ElementTransformerEncoderBlock(torch.nn.Module):
    """
    Một tầng biến đổi đặc trưng nguyên tố gồm chuẩn hóa trước (Pre-LayerNorm),
    tự chú ý đa đầu tường minh và mạng truyền thẳng phi tuyến GELU.
    """

    def __init__(
        self,
        hidden_dimension: int,
        number_of_heads: int,
        feed_forward_dimension: int,
        dropout_probability: float,
    ) -> None:
        super().__init__()
        self.attention_layer_norm = torch.nn.LayerNorm(hidden_dimension)
        self.self_attention_layer = ExplicitMultiHeadElementAttention(
            hidden_dimension=hidden_dimension,
            number_of_heads=number_of_heads,
            dropout_probability=dropout_probability,
        )
        self.attention_residual_dropout = torch.nn.Dropout(dropout_probability)

        self.feed_forward_layer_norm = torch.nn.LayerNorm(hidden_dimension)
        self.feed_forward_network = torch.nn.Sequential(
            torch.nn.Linear(hidden_dimension, feed_forward_dimension),
            torch.nn.GELU(),
            torch.nn.Dropout(dropout_probability),
            torch.nn.Linear(feed_forward_dimension, hidden_dimension),
            torch.nn.Dropout(dropout_probability),
        )

    def forward(
        self,
        sequence_tensor: torch.Tensor,
        padding_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        normalized_for_attention = self.attention_layer_norm(sequence_tensor)
        attended_sequence, attention_probabilities = self.self_attention_layer(
            sequence_tensor=normalized_for_attention,
            padding_mask=padding_mask,
        )
        sequence_after_attention = sequence_tensor + self.attention_residual_dropout(
            attended_sequence
        )

        normalized_for_feed_forward = self.feed_forward_layer_norm(sequence_after_attention)
        feed_forward_output = self.feed_forward_network(normalized_for_feed_forward)
        updated_sequence = sequence_after_attention + feed_forward_output
        return updated_sequence, attention_probabilities


class StoichiometricAttentionPooling(torch.nn.Module):
    """
    Gộp biểu diễn của tối đa 10 nguyên tố thành một vector duy nhất của hợp chất,
    kết hợp giữa điểm chú ý học được và tỷ lệ phần trăm mol nguyên tố.
    """

    def __init__(self, hidden_dimension: int) -> None:
        super().__init__()
        self.scoring_network = torch.nn.Sequential(
            torch.nn.Linear(hidden_dimension, hidden_dimension // 2),
            torch.nn.Tanh(),
            torch.nn.Linear(hidden_dimension // 2, 1),
        )

    def forward(
        self,
        sequence_tensor: torch.Tensor,
        element_fractions: torch.Tensor,
        padding_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        raw_token_scores = self.scoring_network(sequence_tensor).squeeze(-1)
        log_fraction_bias = torch.log(torch.clamp(element_fractions, min=1e-6))
        combined_pooling_logits = raw_token_scores + 0.5 * log_fraction_bias
        masked_pooling_logits = combined_pooling_logits.masked_fill(padding_mask, -1e9)

        pooling_weights = torch.softmax(masked_pooling_logits, dim=-1)
        valid_mask_float = (~padding_mask).to(dtype=pooling_weights.dtype)
        pooling_weights = pooling_weights * valid_mask_float
        pooling_weights = pooling_weights / torch.clamp(
            pooling_weights.sum(dim=-1, keepdim=True),
            min=1e-8,
        )

        pooled_compound_vector = torch.sum(
            sequence_tensor * pooling_weights.unsqueeze(-1),
            dim=1,
        )
        return pooled_compound_vector, pooling_weights


class GlobalCompositionResidualStream(torch.nn.Module):
    """
    Luồng xử lý 22 đặc trưng hóa lý tổng quát (11 trung bình có trọng số và
    11 độ lệch chuẩn có trọng số của các thuộc tính nguyên tử trong hợp chất).
    """

    def __init__(
        self,
        input_dimension: int,
        hidden_dimension: int,
        dropout_probability: float,
    ) -> None:
        super().__init__()
        self.input_projection = torch.nn.Sequential(
            torch.nn.Linear(input_dimension, hidden_dimension),
            torch.nn.LayerNorm(hidden_dimension),
            torch.nn.GELU(),
        )
        self.residual_block_one = torch.nn.Sequential(
            torch.nn.Linear(hidden_dimension, hidden_dimension),
            torch.nn.LayerNorm(hidden_dimension),
            torch.nn.GELU(),
            torch.nn.Dropout(dropout_probability),
            torch.nn.Linear(hidden_dimension, hidden_dimension),
            torch.nn.LayerNorm(hidden_dimension),
        )
        self.residual_block_two = torch.nn.Sequential(
            torch.nn.Linear(hidden_dimension, hidden_dimension),
            torch.nn.LayerNorm(hidden_dimension),
            torch.nn.GELU(),
            torch.nn.Dropout(dropout_probability),
            torch.nn.Linear(hidden_dimension, hidden_dimension),
            torch.nn.LayerNorm(hidden_dimension),
        )
        self.final_activation = torch.nn.GELU()

    def forward(self, global_feature_tensor: torch.Tensor) -> torch.Tensor:
        projected_features = self.input_projection(global_feature_tensor)
        after_block_one = self.final_activation(
            projected_features + self.residual_block_one(projected_features)
        )
        after_block_two = self.final_activation(
            after_block_one + self.residual_block_two(after_block_one)
        )
        return after_block_two


class GatedPressureConditioningFiLM(torch.nn.Module):
    """
    Khối điều chế áp suất theo cơ chế Gated FiLM (Feature-wise Linear Modulation).
    Kết hợp thông tin áp suất nén theo thang logarit và mặt nạ trạng thái áp suất
    để điều chế đồng thời hệ số nhân (scale) và độ dịch (shift), có kiểm soát bởi
    cổng độ nhạy tính trực tiếp từ đặc trưng hóa học của từng hợp chất.
    """

    def __init__(self, fusion_dimension: int) -> None:
        super().__init__()
        self.pressure_feature_encoder = torch.nn.Sequential(
            torch.nn.Linear(3, 64),
            torch.nn.GELU(),
            torch.nn.Linear(64, 128),
            torch.nn.GELU(),
            torch.nn.Linear(128, fusion_dimension * 2),
        )
        self.compound_sensitivity_gate = torch.nn.Sequential(
            torch.nn.Linear(fusion_dimension, fusion_dimension // 2),
            torch.nn.GELU(),
            torch.nn.Linear(fusion_dimension // 2, fusion_dimension),
        )
        # Khởi tạo trọng số lớp chiếu cuối với độ lệch chuẩn nhỏ (khác 0)
        # để đảm bảo gradient lưu thông ngay từ bước đầu mà không làm nhiễu mạnh biểu diễn Pretrain
        torch.nn.init.normal_(self.pressure_feature_encoder[4].weight, mean=0.0, std=0.02)
        torch.nn.init.zeros_(self.pressure_feature_encoder[4].bias)

    def forward(
        self,
        fused_compound_representation: torch.Tensor,
        applied_pressure_gpa: torch.Tensor,
        pressure_known_mask: torch.Tensor,
    ) -> torch.Tensor:
        target_dtype = fused_compound_representation.dtype
        clamped_pressure = torch.clamp(applied_pressure_gpa.to(dtype=target_dtype), min=0.0)
        normalized_log_pressure = (
            torch.log1p(clamped_pressure) / math.log1p(MAXIMUM_PRESSURE_GIGAPASCALS)
        ).unsqueeze(-1)
        normalized_sqrt_pressure = torch.sqrt(normalized_log_pressure + 1e-6)
        known_mask_float = pressure_known_mask.to(dtype=target_dtype).unsqueeze(-1)

        pressure_input_vector = torch.cat(
            [
                normalized_log_pressure * known_mask_float,
                normalized_sqrt_pressure * known_mask_float,
                known_mask_float,
            ],
            dim=-1,
        )

        film_parameters = self.pressure_feature_encoder(pressure_input_vector)
        raw_scale_modulation, raw_shift_modulation = torch.chunk(
            film_parameters,
            chunks=2,
            dim=-1,
        )
        bounded_scale_modulation = torch.tanh(raw_scale_modulation)
        sensitivity_gate_weights = torch.sigmoid(
            self.compound_sensitivity_gate(fused_compound_representation)
        )

        # Khi pressure_known_mask == False, biểu diễn được bảo toàn nguyên vẹn
        effective_scale = 1.0 + known_mask_float * sensitivity_gate_weights * bounded_scale_modulation
        effective_shift = known_mask_float * sensitivity_gate_weights * raw_shift_modulation

        conditioned_representation = (
            fused_compound_representation * effective_scale + effective_shift
        )
        return conditioned_representation


class DualStreamSuperconductorNetwork(torch.nn.Module):
    """
    Kiến trúc mạng nơ-ron hai luồng phiên bản 2 hỗ trợ tiền huấn luyện tự giám sát
    trên dữ liệu DFT và tinh chỉnh đa nhiệm trên dữ liệu thực nghiệm NIMS.
    Nhánh phân loại họ sử dụng biểu diễn hóa học bất biến theo áp suất,
    trong khi nhánh hồi quy nhiệt độ tới hạn sử dụng biểu diễn điều chế Gated FiLM.
    """

    def __init__(
        self,
        hidden_dimension: int = 256,
        number_of_transformer_layers: int = 6,
        number_of_attention_heads: int = 8,
        dropout_probability: float = 0.15,
        number_of_pretrain_targets: int = 5,
        number_of_superconductor_classes: int = 12,
        architecture_mode: str = "full_dual_stream",
    ) -> None:
        super().__init__()
        valid_architecture_modes = {
            "full_dual_stream",
            "global_mlp_only",
            "element_transformer_only",
        }
        if architecture_mode not in valid_architecture_modes:
            raise ValueError(
                f"Chế độ kiến trúc '{architecture_mode}' không hợp lệ. "
                f"Chỉ chấp nhận một trong các giá trị: {sorted(valid_architecture_modes)}"
            )

        self.hidden_dimension: int = hidden_dimension
        self.architecture_mode: str = architecture_mode

        self.element_identity_embedding = torch.nn.Embedding(
            num_embeddings=EMBEDDING_TABLE_SIZE,
            embedding_dim=hidden_dimension,
            padding_idx=0,
        )
        self.element_property_projection = torch.nn.Linear(
            ELEMENT_PROPERTY_DIMENSION,
            hidden_dimension,
        )
        self.mask_element_property_vector = torch.nn.Parameter(
            torch.zeros(ELEMENT_PROPERTY_DIMENSION, dtype=torch.float32)
        )
        self.stoichiometry_fraction_projection = torch.nn.Linear(2, hidden_dimension)
        self.token_input_layer_norm = torch.nn.LayerNorm(hidden_dimension)
        self.token_input_dropout = torch.nn.Dropout(dropout_probability)

        self.transformer_encoder_layers = torch.nn.ModuleList(
            [
                ElementTransformerEncoderBlock(
                    hidden_dimension=hidden_dimension,
                    number_of_heads=number_of_attention_heads,
                    feed_forward_dimension=hidden_dimension * 4,
                    dropout_probability=dropout_probability,
                )
                for _ in range(number_of_transformer_layers)
            ]
        )
        self.stoichiometric_pooling = StoichiometricAttentionPooling(
            hidden_dimension=hidden_dimension
        )

        self.global_composition_stream = GlobalCompositionResidualStream(
            input_dimension=ELEMENT_PROPERTY_DIMENSION * 2,
            hidden_dimension=hidden_dimension,
            dropout_probability=dropout_probability,
        )

        fusion_input_dimension = (
            hidden_dimension * 2
            if architecture_mode == "full_dual_stream"
            else hidden_dimension
        )
        self.fusion_projection = torch.nn.Sequential(
            torch.nn.Linear(fusion_input_dimension, hidden_dimension),
            torch.nn.LayerNorm(hidden_dimension),
            torch.nn.GELU(),
            torch.nn.Dropout(dropout_probability),
        )
        self.pressure_conditioning_gate = GatedPressureConditioningFiLM(
            fusion_dimension=hidden_dimension
        )

        self.pretrain_property_regression_head = torch.nn.Sequential(
            torch.nn.Linear(hidden_dimension, hidden_dimension // 2),
            torch.nn.GELU(),
            torch.nn.Linear(hidden_dimension // 2, number_of_pretrain_targets),
        )
        self.masked_element_prediction_head = torch.nn.Sequential(
            torch.nn.Linear(hidden_dimension, hidden_dimension),
            torch.nn.GELU(),
            torch.nn.LayerNorm(hidden_dimension),
            torch.nn.Linear(hidden_dimension, MAXIMUM_ATOMIC_NUMBER + 1),
        )

        self.superconductor_classification_head = torch.nn.Sequential(
            torch.nn.Linear(hidden_dimension, hidden_dimension // 2),
            torch.nn.LayerNorm(hidden_dimension // 2),
            torch.nn.GELU(),
            torch.nn.Dropout(dropout_probability),
            torch.nn.Linear(hidden_dimension // 2, number_of_superconductor_classes),
        )
        self.critical_temperature_regression_head = torch.nn.Sequential(
            torch.nn.Linear(hidden_dimension, hidden_dimension // 2),
            torch.nn.LayerNorm(hidden_dimension // 2),
            torch.nn.GELU(),
            torch.nn.Dropout(dropout_probability),
            torch.nn.Linear(hidden_dimension // 2, 1),
        )

    def _compute_global_composition_descriptors(
        self,
        gathered_element_properties: torch.Tensor,
        element_fractions: torch.Tensor,
    ) -> torch.Tensor:
        fraction_weights = element_fractions.unsqueeze(-1)
        weighted_mean = torch.sum(gathered_element_properties * fraction_weights, dim=1)
        squared_deviations = (gathered_element_properties - weighted_mean.unsqueeze(1)) ** 2
        weighted_variance = torch.sum(squared_deviations * fraction_weights, dim=1)
        weighted_standard_deviation = torch.sqrt(torch.clamp(weighted_variance, min=1e-8))
        return torch.cat([weighted_mean, weighted_standard_deviation], dim=-1)

    def forward(
        self,
        element_ids: torch.Tensor,
        element_fractions: torch.Tensor,
        padding_mask: torch.Tensor,
        element_properties_table: torch.Tensor,
        applied_pressure_gpa: torch.Tensor | None = None,
        pressure_known_mask: torch.Tensor | None = None,
        return_attention_weights: bool = False,
    ) -> dict[str, torch.Tensor]:
        batch_size, sequence_length = element_ids.shape

        is_masked_token = element_ids == MASK_TOKEN_INDEX
        safe_lookup_ids = torch.where(
            is_masked_token,
            torch.zeros_like(element_ids),
            element_ids,
        )
        gathered_element_properties = element_properties_table[safe_lookup_ids]
        gathered_element_properties = torch.where(
            is_masked_token.unsqueeze(-1),
            self.mask_element_property_vector.view(1, 1, -1).expand_as(
                gathered_element_properties
            ),
            gathered_element_properties,
        )

        fraction_features = torch.stack(
            [element_fractions, torch.log1p(element_fractions * 100.0)],
            dim=-1,
        )
        token_representations = (
            self.element_identity_embedding(element_ids)
            + self.element_property_projection(gathered_element_properties)
            + self.stoichiometry_fraction_projection(fraction_features)
        )
        token_representations = self.token_input_dropout(
            self.token_input_layer_norm(token_representations)
        )

        last_layer_attention_weights = torch.zeros(
            (batch_size, 1, sequence_length, sequence_length),
            device=element_ids.device,
            dtype=token_representations.dtype,
        )
        pooling_attention_weights = torch.zeros(
            (batch_size, sequence_length),
            device=element_ids.device,
            dtype=token_representations.dtype,
        )

        if self.architecture_mode in {"full_dual_stream", "element_transformer_only"}:
            for transformer_block in self.transformer_encoder_layers:
                token_representations, last_layer_attention_weights = transformer_block(
                    sequence_tensor=token_representations,
                    padding_mask=padding_mask,
                )
            element_stream_vector, pooling_attention_weights = self.stoichiometric_pooling(
                sequence_tensor=token_representations,
                element_fractions=element_fractions,
                padding_mask=padding_mask,
            )
        else:
            element_stream_vector = torch.zeros(
                (batch_size, self.hidden_dimension),
                device=element_ids.device,
                dtype=token_representations.dtype,
            )

        if self.architecture_mode in {"full_dual_stream", "global_mlp_only"}:
            global_descriptors = self._compute_global_composition_descriptors(
                gathered_element_properties=gathered_element_properties,
                element_fractions=element_fractions,
            )
            global_stream_vector = self.global_composition_stream(global_descriptors)
        else:
            global_stream_vector = torch.zeros(
                (batch_size, self.hidden_dimension),
                device=element_ids.device,
                dtype=token_representations.dtype,
            )

        if self.architecture_mode == "full_dual_stream":
            combined_stream_vector = torch.cat(
                [element_stream_vector, global_stream_vector],
                dim=-1,
            )
        elif self.architecture_mode == "element_transformer_only":
            combined_stream_vector = element_stream_vector
        else:
            combined_stream_vector = global_stream_vector

        fused_compound_representation = self.fusion_projection(combined_stream_vector)

        if applied_pressure_gpa is None:
            resolved_pressure_gpa = torch.zeros(
                (batch_size,),
                device=element_ids.device,
                dtype=torch.float32,
            )
            resolved_pressure_known_mask = torch.zeros(
                (batch_size,),
                device=element_ids.device,
                dtype=torch.bool,
            )
        else:
            resolved_pressure_gpa = applied_pressure_gpa
            if pressure_known_mask is None:
                resolved_pressure_known_mask = torch.ones(
                    (batch_size,),
                    device=element_ids.device,
                    dtype=torch.bool,
                )
            else:
                resolved_pressure_known_mask = pressure_known_mask

        pressure_conditioned_representation = self.pressure_conditioning_gate(
            fused_compound_representation=fused_compound_representation,
            applied_pressure_gpa=resolved_pressure_gpa,
            pressure_known_mask=resolved_pressure_known_mask,
        )

        outputs: dict[str, torch.Tensor] = {
            "pretrain_property_predictions": self.pretrain_property_regression_head(
                fused_compound_representation
            ),
            "masked_element_logits": self.masked_element_prediction_head(
                token_representations
            ),
            "superconductor_class_logits": self.superconductor_classification_head(
                fused_compound_representation
            ),
            "predicted_log1p_tc": self.critical_temperature_regression_head(
                pressure_conditioned_representation
            ).squeeze(-1),
        }

        if return_attention_weights:
            outputs["last_layer_attention_weights"] = last_layer_attention_weights
            outputs["pooling_attention_weights"] = pooling_attention_weights

        return outputs


def build_optimizer_parameter_groups(
    model: torch.nn.Module,
    base_learning_rate: float,
    weight_decay: float,
    pressure_learning_rate_multiplier: float = 2.0,
) -> list[dict]:
    """
    Phân tách nhóm tham số cho AdamW:
    - Tắt hoàn toàn weight_decay và tăng tốc độ học cho nhánh điều chế áp suất Gated FiLM.
    - Tắt weight_decay cho các vector độ lệch (bias) và lớp chuẩn hóa (LayerNorm).
    - Áp dụng weight_decay tiêu chuẩn cho các ma trận trọng số còn lại.
    """
    pressure_module_parameters: list[torch.nn.Parameter] = []
    no_decay_backbone_parameters: list[torch.nn.Parameter] = []
    regularized_backbone_parameters: list[torch.nn.Parameter] = []

    for parameter_name, parameter_tensor in model.named_parameters():
        if not parameter_tensor.requires_grad:
            continue
        if "pressure_conditioning_gate" in parameter_name:
            pressure_module_parameters.append(parameter_tensor)
        elif (
            parameter_tensor.ndim < 2
            or parameter_name.endswith(".bias")
            or "layer_norm" in parameter_name
        ):
            no_decay_backbone_parameters.append(parameter_tensor)
        else:
            regularized_backbone_parameters.append(parameter_tensor)

    parameter_groups: list[dict] = []
    if len(regularized_backbone_parameters) > 0:
        parameter_groups.append(
            {
                "params": regularized_backbone_parameters,
                "lr": base_learning_rate,
                "weight_decay": weight_decay,
            }
        )
    if len(no_decay_backbone_parameters) > 0:
        parameter_groups.append(
            {
                "params": no_decay_backbone_parameters,
                "lr": base_learning_rate,
                "weight_decay": 0.0,
            }
        )
    if len(pressure_module_parameters) > 0:
        parameter_groups.append(
            {
                "params": pressure_module_parameters,
                "lr": base_learning_rate * pressure_learning_rate_multiplier,
                "weight_decay": 0.0,
            }
        )

    return parameter_groups


def create_masked_element_inputs(
    element_ids: torch.Tensor,
    padding_mask: torch.Tensor,
    sample_mask_probability: float = 0.50,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Che ngẫu nhiên tối đa một nguyên tố hợp lệ trong mỗi công thức để phục vụ
    nhiệm vụ điền khuyết nguyên tố (Masked Element Modeling) ở giai đoạn tiền huấn luyện.
    """
    batch_size, sequence_length = element_ids.shape
    device = element_ids.device

    masked_element_ids = element_ids.clone()
    masked_element_targets = torch.full(
        (batch_size, sequence_length),
        fill_value=-100,
        dtype=torch.long,
        device=device,
    )

    valid_element_positions = (~padding_mask).to(dtype=torch.float32)
    valid_counts = valid_element_positions.sum(dim=1)
    should_mask_sample = (
        torch.rand((batch_size,), device=device) < sample_mask_probability
    ) & (valid_counts >= 1.0)

    if not torch.any(should_mask_sample):
        return masked_element_ids, masked_element_targets

    sampling_weights = valid_element_positions + 1e-8
    chosen_slot_indices = torch.multinomial(sampling_weights, num_samples=1).squeeze(-1)
    sample_indices = torch.arange(batch_size, device=device)[should_mask_sample]
    target_slots = chosen_slot_indices[should_mask_sample]

    masked_element_targets[sample_indices, target_slots] = element_ids[
        sample_indices, target_slots
    ]
    masked_element_ids[sample_indices, target_slots] = MASK_TOKEN_INDEX
    return masked_element_ids, masked_element_targets


def compute_formula_frequency_weights(canonical_formulas: list[str]) -> torch.Tensor:
    """
    Tính trọng số nghịch đảo căn bậc hai tần suất xuất hiện của từng công thức hóa học
    nhằm tránh hiện tượng mô hình học lệch theo các hợp chất được đo lặp lại nhiều lần.
    """
    formula_counts = Counter(canonical_formulas)
    raw_weights = numpy.array(
        [1.0 / math.sqrt(float(formula_counts[formula])) for formula in canonical_formulas],
        dtype=numpy.float32,
    )
    normalized_weights = raw_weights / float(numpy.mean(raw_weights))
    return torch.tensor(normalized_weights, dtype=torch.float32)


def compute_multitask_finetune_loss(
    superconductor_class_logits: torch.Tensor,
    predicted_log1p_tc: torch.Tensor,
    target_multilabel: torch.Tensor,
    target_log1p_tc: torch.Tensor,
    tc_valid_mask: torch.Tensor,
    class_positive_weights: torch.Tensor,
    sample_weights: torch.Tensor,
    regression_loss_weight: float = 0.35,
    applied_pressure_gpa: torch.Tensor | None = None,
    pressure_known_mask: torch.Tensor | None = None,
    pressure_importance_alpha: float = 1.50,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Tính hàm mất mát đa nhiệm cho giai đoạn tinh chỉnh thực nghiệm:
    kết hợp phân loại đa nhãn 12 họ siêu dẫn và hồi quy nhiệt độ tới hạn log1p(Tc)
    có tăng trọng số mượt cho các mẫu có số đo áp suất thực nghiệm rõ ràng.
    """
    per_element_classification_loss = torch.nn.functional.binary_cross_entropy_with_logits(
        input=superconductor_class_logits,
        target=target_multilabel.to(dtype=superconductor_class_logits.dtype),
        pos_weight=class_positive_weights.to(dtype=superconductor_class_logits.dtype),
        reduction="none",
    )
    per_sample_classification_loss = per_element_classification_loss.mean(dim=-1)
    weighted_classification_loss = torch.mean(
        per_sample_classification_loss * sample_weights
    )

    valid_mask_float = tc_valid_mask.to(dtype=predicted_log1p_tc.dtype)
    per_sample_regression_loss = torch.nn.functional.smooth_l1_loss(
        input=predicted_log1p_tc,
        target=target_log1p_tc.to(dtype=predicted_log1p_tc.dtype),
        beta=0.25,
        reduction="none",
    )

    pressure_weight_multiplier = torch.ones_like(sample_weights, dtype=predicted_log1p_tc.dtype)
    if applied_pressure_gpa is not None and pressure_known_mask is not None:
        normalized_pressure = (
            torch.log1p(torch.clamp(applied_pressure_gpa.to(dtype=predicted_log1p_tc.dtype), min=0.0))
            / math.log1p(MAXIMUM_PRESSURE_GIGAPASCALS)
        )
        known_mask_float = pressure_known_mask.to(dtype=predicted_log1p_tc.dtype)
        pressure_weight_multiplier = 1.0 + pressure_importance_alpha * known_mask_float * (
            0.5 + normalized_pressure
        )

    effective_regression_weights = (
        valid_mask_float * sample_weights.to(dtype=predicted_log1p_tc.dtype) * pressure_weight_multiplier
    )
    weighted_regression_loss = torch.sum(
        per_sample_regression_loss * effective_regression_weights
    ) / torch.clamp(effective_regression_weights.sum(), min=1.0)

    total_loss = (
        weighted_classification_loss
        + regression_loss_weight * weighted_regression_loss
    )
    return total_loss, weighted_classification_loss, weighted_regression_loss


def compute_pairwise_pressure_loss(
    predicted_log1p_tc_first: torch.Tensor,
    predicted_log1p_tc_second: torch.Tensor,
    target_log1p_tc_first: torch.Tensor,
    target_log1p_tc_second: torch.Tensor,
    pair_weights: torch.Tensor,
) -> torch.Tensor:
    """
    Tính hàm mất mát hiệu áp suất theo cặp (Pairwise Delta-P Loss) trên các cặp bản ghi
    có cùng công thức hóa học nhưng đo ở hai mức áp suất khác nhau nhằm triệt tiêu
    đường tắt từ thành phần hóa học và buộc nhánh Gated FiLM học quy luật Tc(P).
    """
    predicted_temperature_difference = predicted_log1p_tc_second - predicted_log1p_tc_first
    target_temperature_difference = (
        target_log1p_tc_second.to(dtype=predicted_temperature_difference.dtype)
        - target_log1p_tc_first.to(dtype=predicted_temperature_difference.dtype)
    )
    per_pair_loss = torch.nn.functional.smooth_l1_loss(
        input=predicted_temperature_difference,
        target=target_temperature_difference,
        beta=0.20,
        reduction="none",
    )
    weights_casted = pair_weights.to(dtype=per_pair_loss.dtype)
    return torch.sum(per_pair_loss * weights_casted) / torch.clamp(
        weights_casted.sum(),
        min=1.0,
    )


def find_optimal_classification_thresholds(
    validation_probabilities: numpy.ndarray,
    validation_targets: numpy.ndarray,
) -> numpy.ndarray:
    """
    Tìm ngưỡng cắt xác suất tối ưu điểm F1 riêng biệt cho từng họ siêu dẫn trên tập kiểm định.
    """
    number_of_classes = validation_targets.shape[1]
    optimal_thresholds = numpy.full(number_of_classes, fill_value=0.50, dtype=numpy.float32)
    candidate_thresholds = numpy.linspace(0.15, 0.85, num=71, dtype=numpy.float32)

    for class_index in range(number_of_classes):
        best_f1_score = -1.0
        best_threshold = 0.50
        true_labels = validation_targets[:, class_index]
        class_probabilities = validation_probabilities[:, class_index]

        for threshold_value in candidate_thresholds:
            binary_predictions = (class_probabilities >= threshold_value).astype(numpy.int32)
            current_f1 = f1_score(
                y_true=true_labels,
                y_pred=binary_predictions,
                zero_division=0,
            )
            if current_f1 > best_f1_score:
                best_f1_score = current_f1
                best_threshold = float(threshold_value)

        optimal_thresholds[class_index] = best_threshold

    return optimal_thresholds


def evaluate_superconductor_predictions(
    predicted_probabilities: numpy.ndarray,
    target_multilabel: numpy.ndarray,
    predicted_log1p_tc: numpy.ndarray,
    target_log1p_tc: numpy.ndarray,
    tc_valid_mask: numpy.ndarray,
    canonical_formulas: list[str],
    classification_thresholds: numpy.ndarray,
) -> dict[str, float | list[float]]:
    """
    Đánh giá toàn diện mô hình ở cả hai cấp độ: theo từng bản ghi (Record-level)
    và theo từng công thức hóa học duy nhất (Formula-level).
    """
    binary_predictions = (
        predicted_probabilities >= classification_thresholds.reshape(1, -1)
    ).astype(numpy.int32)
    integer_targets = target_multilabel.astype(numpy.int32)

    record_macro_f1 = float(
        f1_score(integer_targets, binary_predictions, average="macro", zero_division=0)
    )
    record_micro_f1 = float(
        f1_score(integer_targets, binary_predictions, average="micro", zero_division=0)
    )
    per_class_record_f1 = [
        float(value)
        for value in f1_score(
            integer_targets, binary_predictions, average=None, zero_division=0
        )
    ]

    formula_to_indices: dict[str, list[int]] = {}
    for row_index, formula_text in enumerate(canonical_formulas):
        formula_to_indices.setdefault(formula_text, []).append(row_index)

    unique_formulas = sorted(formula_to_indices.keys())
    formula_probabilities = numpy.zeros(
        (len(unique_formulas), target_multilabel.shape[1]),
        dtype=numpy.float32,
    )
    formula_targets = numpy.zeros(
        (len(unique_formulas), target_multilabel.shape[1]),
        dtype=numpy.int32,
    )

    for unique_index, formula_text in enumerate(unique_formulas):
        matching_rows = formula_to_indices[formula_text]
        formula_probabilities[unique_index] = numpy.mean(
            predicted_probabilities[matching_rows],
            axis=0,
        )
        formula_targets[unique_index] = (
            numpy.max(integer_targets[matching_rows], axis=0) > 0
        ).astype(numpy.int32)

    formula_binary_predictions = (
        formula_probabilities >= classification_thresholds.reshape(1, -1)
    ).astype(numpy.int32)
    formula_macro_f1 = float(
        f1_score(
            formula_targets,
            formula_binary_predictions,
            average="macro",
            zero_division=0,
        )
    )
    formula_micro_f1 = float(
        f1_score(
            formula_targets,
            formula_binary_predictions,
            average="micro",
            zero_division=0,
        )
    )

    valid_tc_boolean = tc_valid_mask.astype(bool)
    predicted_tc_kelvin = numpy.expm1(
        numpy.clip(predicted_log1p_tc[valid_tc_boolean], a_min=0.0, a_max=8.0)
    )
    actual_tc_kelvin = numpy.expm1(target_log1p_tc[valid_tc_boolean])

    tc_log1p_rmse = float(
        numpy.sqrt(
            mean_squared_error(
                target_log1p_tc[valid_tc_boolean],
                predicted_log1p_tc[valid_tc_boolean],
            )
        )
    )
    tc_kelvin_mae = float(mean_absolute_error(actual_tc_kelvin, predicted_tc_kelvin))

    return {
        "record_macro_f1": record_macro_f1,
        "record_micro_f1": record_micro_f1,
        "formula_macro_f1": formula_macro_f1,
        "formula_micro_f1": formula_micro_f1,
        "tc_log1p_rmse": tc_log1p_rmse,
        "tc_kelvin_mae": tc_kelvin_mae,
        "per_class_record_f1": per_class_record_f1,
    }