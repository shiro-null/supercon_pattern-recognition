"""
Dịch vụ suy luận tổ hợp 5-Fold phiên bản 2 cho mô hình DualStreamSuperconductorNetwork
(Gated FiLM + Pairwise Delta-P Loss). Chịu trách nhiệm nạp trọng số V2, thực thi
dự đoán đa nhiệm theo từng mẫu hoặc theo lô tensor và trích xuất ma trận chú ý.
"""

import os as operating_system
from pathlib import Path
import sys as system_module

import numpy
import torch

PROJECT_ROOT_DIRECTORY: Path = Path(__file__).resolve().parent.parent
TRAINING_SOURCE_DIRECTORY: Path = PROJECT_ROOT_DIRECTORY / "src" / "train"
if str(TRAINING_SOURCE_DIRECTORY) not in system_module.path:
    system_module.path.insert(0, str(TRAINING_SOURCE_DIRECTORY))

from superconductor_architecture import (
    DualStreamSuperconductorNetwork,
    find_optimal_classification_thresholds,
)
from formula_preprocessor import (
    DEFAULT_CLASSIFICATION_THRESHOLD,
    MAXIMUM_PRESSURE_GIGAPASCALS,
    MINIMUM_PRESSURE_GIGAPASCALS,
    SUPERCONDUCTOR_CLASS_DESCRIPTIONS_VIETNAMESE,
    SUPERCONDUCTOR_CLASS_NAMES,
    V2_OUT_OF_FOLD_CLASSIFICATION_THRESHOLDS,
    build_element_property_tensors,
    encode_composition_to_tensors,
    parse_chemical_formula,
)


NUMBER_OF_ENSEMBLE_FOLDS: int = 5
MINIMUM_LOG1P_TEMPERATURE_CLIP: float = 0.0
MAXIMUM_LOG1P_TEMPERATURE_CLIP: float = 8.0
INFERENCE_MINI_BATCH_SIZE: int = 512


class SuperconductorEnsembleInferenceService:
    """
    Dịch vụ suy luận hợp nhất 5 mô hình V2 tinh chỉnh trên 5 Fold thực nghiệm NIMS V2,
    hỗ trợ đầy đủ mặt nạ trạng thái áp suất (pressure_known_mask) cho khối Gated FiLM.
    """

    def __init__(
        self,
        checkpoint_file_path: Path | None = None,
        finetune_dataset_file_path: Path | None = None,
        out_of_fold_results_file_path: Path | None = None,
    ) -> None:
        default_checkpoint_path = (
            PROJECT_ROOT_DIRECTORY
            / "data"
            / "final_data"
            / "v2"
            / "modal_outputs"
            / "finetuned_5fold_full_dual_stream_v2.pt"
        )
        default_finetune_dataset_path = (
            PROJECT_ROOT_DIRECTORY
            / "data"
            / "final_data"
            / "v2"
            / "pt"
            / "finetune_nims_v2.pt"
        )
        default_out_of_fold_results_path = (
            PROJECT_ROOT_DIRECTORY
            / "data"
            / "final_data"
            / "v2"
            / "modal_outputs"
            / "full_dual_stream_oof_results_v2.pt"
        )

        self.checkpoint_file_path: Path = Path(
            operating_system.environ.get(
                "SUPERCONDUCTOR_CHECKPOINT_PATH",
                str(checkpoint_file_path or default_checkpoint_path),
            )
        )
        self.finetune_dataset_file_path: Path = Path(
            operating_system.environ.get(
                "SUPERCONDUCTOR_FINETUNE_PT_PATH",
                str(finetune_dataset_file_path or default_finetune_dataset_path),
            )
        )
        self.out_of_fold_results_file_path: Path = Path(
            operating_system.environ.get(
                "SUPERCONDUCTOR_OOF_RESULTS_PATH",
                str(out_of_fold_results_file_path or default_out_of_fold_results_path),
            )
        )

        self.compute_device: torch.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )
        self.ensemble_models: list[DualStreamSuperconductorNetwork] = []
        self.model_version: str = "v2"
        self.pretrained_configuration: dict = {}
        self.finetune_configuration: dict = {}

        # Mặc định dùng ngưỡng 0.50 vì đạt Record Macro-F1 (0.9115) và Formula Macro-F1 (0.8308) cao nhất ở bản V2
        self.default_classification_thresholds: numpy.ndarray = numpy.full(
            len(SUPERCONDUCTOR_CLASS_NAMES),
            fill_value=DEFAULT_CLASSIFICATION_THRESHOLD,
            dtype=numpy.float32,
        )
        self.out_of_fold_calibrated_thresholds: numpy.ndarray = numpy.array(
            V2_OUT_OF_FOLD_CLASSIFICATION_THRESHOLDS,
            dtype=numpy.float32,
        )
        self.threshold_source_description: str = "default_threshold_0.50_recommended_v2"

        _, normalized_property_tensor = build_element_property_tensors()
        self.element_properties_table: torch.Tensor = normalized_property_tensor.to(
            device=self.compute_device,
            dtype=torch.float32,
        )

    def load_artifacts(self) -> None:
        """Nạp checkpoint 5-Fold V2, bảng thuộc tính nguyên tố chuẩn hóa và ngưỡng phân loại."""
        if not self.checkpoint_file_path.exists():
            raise FileNotFoundError(
                f"Không tìm thấy tệp trọng số mô hình V2 tại: {self.checkpoint_file_path}"
            )

        checkpoint_bundle = torch.load(
            self.checkpoint_file_path,
            map_location="cpu",
            weights_only=False,
        )
        self.model_version = str(checkpoint_bundle.get("version", "v2"))
        self.pretrained_configuration = checkpoint_bundle["pretrained_configuration"]
        self.finetune_configuration = checkpoint_bundle.get("finetune_configuration", {})
        fold_state_dictionaries = checkpoint_bundle["fold_state_dicts"]

        loaded_models: list[DualStreamSuperconductorNetwork] = []
        for fold_index in range(NUMBER_OF_ENSEMBLE_FOLDS):
            fold_key = f"fold_{fold_index}"
            if fold_key not in fold_state_dictionaries:
                raise KeyError(
                    f"Thiếu khóa trọng số '{fold_key}' bên trong tệp checkpoint V2."
                )

            fold_model = DualStreamSuperconductorNetwork(
                hidden_dimension=int(self.pretrained_configuration["hidden_dimension"]),
                number_of_transformer_layers=int(
                    self.pretrained_configuration["number_of_transformer_layers"]
                ),
                number_of_attention_heads=int(
                    self.pretrained_configuration["number_of_attention_heads"]
                ),
                dropout_probability=0.0,
                architecture_mode="full_dual_stream",
            )
            fold_model.load_state_dict(fold_state_dictionaries[fold_key], strict=True)
            fold_model.to(self.compute_device)
            fold_model.eval()
            loaded_models.append(fold_model)

        self.ensemble_models = loaded_models

        if self.finetune_dataset_file_path.exists():
            finetune_payload = torch.load(
                self.finetune_dataset_file_path,
                map_location="cpu",
                weights_only=False,
            )
            if "element_properties_normalized" in finetune_payload:
                self.element_properties_table = finetune_payload[
                    "element_properties_normalized"
                ].to(device=self.compute_device, dtype=torch.float32)

            if self.out_of_fold_results_file_path.exists():
                out_of_fold_payload = torch.load(
                    self.out_of_fold_results_file_path,
                    map_location="cpu",
                    weights_only=False,
                )
                out_of_fold_probabilities = out_of_fold_payload["out_of_fold_probabilities"]
                labels_multilabel = finetune_payload["labels_multilabel"].numpy()
                fold_assignments = finetune_payload["folds"].numpy()

                learned_thresholds_per_fold = []
                for fold_index in range(NUMBER_OF_ENSEMBLE_FOLDS):
                    training_mask = fold_assignments != fold_index
                    fold_optimal_thresholds = find_optimal_classification_thresholds(
                        validation_probabilities=out_of_fold_probabilities[training_mask],
                        validation_targets=labels_multilabel[training_mask],
                    )
                    learned_thresholds_per_fold.append(fold_optimal_thresholds)

                self.out_of_fold_calibrated_thresholds = numpy.mean(
                    numpy.array(learned_thresholds_per_fold, dtype=numpy.float32),
                    axis=0,
                )

    def _resolve_active_thresholds(
        self,
        custom_threshold_override: float | None,
        use_out_of_fold_thresholds: bool,
    ) -> numpy.ndarray:
        """Chọn bộ ngưỡng cắt phân loại theo ưu tiên: ngưỡng tùy chỉnh > ngưỡng Out-of-Fold > mặc định 0.50."""
        if custom_threshold_override is not None:
            return numpy.full(
                len(SUPERCONDUCTOR_CLASS_NAMES),
                fill_value=float(custom_threshold_override),
                dtype=numpy.float32,
            )
        if use_out_of_fold_thresholds:
            return self.out_of_fold_calibrated_thresholds
        return self.default_classification_thresholds

    def _build_family_prediction_summary(
        self,
        mean_probabilities: numpy.ndarray,
        standard_deviation_probabilities: numpy.ndarray,
        active_thresholds: numpy.ndarray,
    ) -> tuple[list[str], str, list[dict]]:
        """Tạo danh sách kết quả xác suất cho 12 họ siêu dẫn đã sắp xếp giảm dần."""
        class_predictions: list[dict] = []
        detected_families: list[str] = []

        for class_index, class_name in enumerate(SUPERCONDUCTOR_CLASS_NAMES):
            probability_value = float(mean_probabilities[class_index])
            threshold_value = float(active_thresholds[class_index])
            is_detected = bool(probability_value >= threshold_value)
            if is_detected:
                detected_families.append(class_name)

            class_predictions.append(
                {
                    "class_name": class_name,
                    "description_vietnamese": SUPERCONDUCTOR_CLASS_DESCRIPTIONS_VIETNAMESE[
                        class_name
                    ],
                    "probability": round(probability_value, 4),
                    "probability_std_across_folds": round(
                        float(standard_deviation_probabilities[class_index]), 4
                    ),
                    "optimal_threshold": round(threshold_value, 4),
                    "is_predicted_positive": is_detected,
                }
            )

        class_predictions_sorted = sorted(
            class_predictions,
            key=lambda item: item["probability"],
            reverse=True,
        )
        top_candidate_family = class_predictions_sorted[0]["class_name"]
        return detected_families, top_candidate_family, class_predictions_sorted

    def predict_single_compound(
        self,
        formula_text: str,
        variables_text: str | None = None,
        applied_pressure_gigapascals: float = 0.0,
        is_pressure_explicitly_measured: bool = False,
        custom_threshold_override: float | None = None,
        use_out_of_fold_thresholds: bool = False,
    ) -> dict:
        """
        Thực hiện dự đoán đa nhiệm cho một công thức hóa học bằng tổ hợp 5 Fold V2,
        tự động kích hoạt mặt nạ pressure_known_mask khi áp suất > 0 GPa hoặc được xác nhận đo thực nghiệm.
        """
        if len(self.ensemble_models) != NUMBER_OF_ENSEMBLE_FOLDS:
            raise RuntimeError("Mô hình chưa được nạp đầy đủ 5 Fold trước khi suy luận.")

        clamped_pressure = float(
            max(
                MINIMUM_PRESSURE_GIGAPASCALS,
                min(MAXIMUM_PRESSURE_GIGAPASCALS, applied_pressure_gigapascals),
            )
        )
        effective_pressure_known = bool(
            clamped_pressure > 0.0 or is_pressure_explicitly_measured
        )

        normalized_fractions = parse_chemical_formula(
            formula_text=formula_text,
            variables_text=variables_text,
        )
        if len(normalized_fractions) == 0:
            raise ValueError(
                f"Không thể phân tích được nguyên tố hợp lệ từ công thức '{formula_text}'."
            )

        (
            canonical_formula,
            element_ids_array,
            element_fractions_array,
            padding_mask_array,
            element_details,
        ) = encode_composition_to_tensors(normalized_fractions)

        valid_element_count = int((~padding_mask_array).sum())

        element_ids_tensor = torch.tensor(
            element_ids_array[None, :],
            device=self.compute_device,
            dtype=torch.long,
        )
        element_fractions_tensor = torch.tensor(
            element_fractions_array[None, :],
            device=self.compute_device,
            dtype=torch.float32,
        )
        padding_mask_tensor = torch.tensor(
            padding_mask_array[None, :],
            device=self.compute_device,
            dtype=torch.bool,
        )
        applied_pressure_tensor = torch.tensor(
            [clamped_pressure],
            device=self.compute_device,
            dtype=torch.float32,
        )
        pressure_known_mask_tensor = torch.tensor(
            [effective_pressure_known],
            device=self.compute_device,
            dtype=torch.bool,
        )

        fold_probabilities_list: list[numpy.ndarray] = []
        fold_log1p_temperature_list: list[float] = []
        fold_temperature_kelvin_list: list[float] = []
        fold_attention_matrices_list: list[numpy.ndarray] = []
        fold_pooling_weights_list: list[numpy.ndarray] = []

        with torch.no_grad():
            for fold_model in self.ensemble_models:
                model_outputs = fold_model(
                    element_ids=element_ids_tensor,
                    element_fractions=element_fractions_tensor,
                    padding_mask=padding_mask_tensor,
                    element_properties_table=self.element_properties_table,
                    applied_pressure_gpa=applied_pressure_tensor,
                    pressure_known_mask=pressure_known_mask_tensor,
                    return_attention_weights=True,
                )

                class_probabilities = (
                    torch.sigmoid(model_outputs["superconductor_class_logits"][0])
                    .float()
                    .cpu()
                    .numpy()
                )
                predicted_log1p_temperature = float(
                    model_outputs["predicted_log1p_tc"][0].float().cpu().item()
                )
                clipped_log1p_temperature = float(
                    numpy.clip(
                        predicted_log1p_temperature,
                        a_min=MINIMUM_LOG1P_TEMPERATURE_CLIP,
                        a_max=MAXIMUM_LOG1P_TEMPERATURE_CLIP,
                    )
                )
                predicted_temperature_kelvin = float(
                    numpy.expm1(clipped_log1p_temperature)
                )

                mean_head_attention_matrix = (
                    model_outputs["last_layer_attention_weights"][
                        0, :, :valid_element_count, :valid_element_count
                    ]
                    .mean(dim=0)
                    .float()
                    .cpu()
                    .numpy()
                )
                pooling_weights = (
                    model_outputs["pooling_attention_weights"][0, :valid_element_count]
                    .float()
                    .cpu()
                    .numpy()
                )

                fold_probabilities_list.append(class_probabilities)
                fold_log1p_temperature_list.append(predicted_log1p_temperature)
                fold_temperature_kelvin_list.append(predicted_temperature_kelvin)
                fold_attention_matrices_list.append(mean_head_attention_matrix)
                fold_pooling_weights_list.append(pooling_weights)

        fold_probabilities_matrix = numpy.stack(fold_probabilities_list, axis=0)
        mean_class_probabilities = numpy.mean(fold_probabilities_matrix, axis=0)
        standard_deviation_class_probabilities = numpy.std(
            fold_probabilities_matrix,
            axis=0,
        )

        active_thresholds = self._resolve_active_thresholds(
            custom_threshold_override=custom_threshold_override,
            use_out_of_fold_thresholds=use_out_of_fold_thresholds,
        )

        (
            detected_families,
            top_candidate_family,
            class_predictions_sorted,
        ) = self._build_family_prediction_summary(
            mean_probabilities=mean_class_probabilities,
            standard_deviation_probabilities=standard_deviation_class_probabilities,
            active_thresholds=active_thresholds,
        )

        mean_temperature_kelvin = float(numpy.mean(fold_temperature_kelvin_list))
        standard_deviation_temperature_kelvin = float(
            numpy.std(fold_temperature_kelvin_list)
        )
        mean_log1p_temperature = float(numpy.mean(fold_log1p_temperature_list))

        ensemble_attention_matrix = numpy.mean(
            numpy.stack(fold_attention_matrices_list, axis=0),
            axis=0,
        )
        ensemble_pooling_weights = numpy.mean(
            numpy.stack(fold_pooling_weights_list, axis=0),
            axis=0,
        )

        for slot_index, detail_entry in enumerate(element_details):
            detail_entry["stoichiometric_pooling_weight"] = round(
                float(ensemble_pooling_weights[slot_index]),
                4,
            )

        element_symbols_ordered = [str(entry["symbol"]) for entry in element_details]

        return {
            "model_version": self.model_version,
            "input_formula": formula_text,
            "input_variables": variables_text or "",
            "canonical_formula": canonical_formula,
            "applied_pressure_gigapascals": round(clamped_pressure, 3),
            "pressure_conditioning_active": effective_pressure_known,
            "unique_element_count": valid_element_count,
            "elements": element_details,
            "detected_superconductor_families": detected_families,
            "top_candidate_family": top_candidate_family,
            "family_predictions": class_predictions_sorted,
            "critical_temperature_prediction": {
                "predicted_tc_kelvin_mean": round(mean_temperature_kelvin, 2),
                "predicted_tc_kelvin_std": round(
                    standard_deviation_temperature_kelvin, 2
                ),
                "predicted_log1p_tc_mean": round(mean_log1p_temperature, 4),
                "fold_tc_kelvin_values": [
                    round(value, 2) for value in fold_temperature_kelvin_list
                ],
            },
            "explainability": {
                "element_symbols": element_symbols_ordered,
                "stoichiometric_pooling_weights": [
                    round(float(weight), 4) for weight in ensemble_pooling_weights
                ],
                "self_attention_matrix": [
                    [round(float(cell_value), 4) for cell_value in matrix_row]
                    for matrix_row in ensemble_attention_matrix
                ],
            },
        }

    def predict_batch_compounds(
        self,
        compound_items: list[dict],
        custom_threshold_override: float | None = None,
        use_out_of_fold_thresholds: bool = False,
    ) -> list[dict]:
        """
        Thực hiện suy luận theo lô tensor (vectorized batch) cho nhiều công thức hóa học
        kèm mặt nạ trạng thái áp suất pressure_known_mask tương ứng với từng bản ghi.
        """
        if len(self.ensemble_models) != NUMBER_OF_ENSEMBLE_FOLDS:
            raise RuntimeError("Mô hình chưa được nạp đầy đủ 5 Fold trước khi suy luận.")

        total_items = len(compound_items)
        batch_results: list[dict | None] = [None] * total_items

        valid_original_indices: list[int] = []
        valid_metadata_list: list[dict] = []
        element_ids_list: list[numpy.ndarray] = []
        element_fractions_list: list[numpy.ndarray] = []
        padding_mask_list: list[numpy.ndarray] = []
        pressure_list: list[float] = []
        pressure_known_list: list[bool] = []

        for item_index, single_item in enumerate(compound_items):
            formula_text = str(single_item.get("formula", "")).strip()
            variables_text = single_item.get("variables")
            raw_pressure = float(single_item.get("applied_pressure_gigapascals", 0.0))
            clamped_pressure = float(
                max(
                    MINIMUM_PRESSURE_GIGAPASCALS,
                    min(MAXIMUM_PRESSURE_GIGAPASCALS, raw_pressure),
                )
            )
            explicit_flag = bool(single_item.get("is_pressure_explicitly_measured", False))
            effective_pressure_known = bool(clamped_pressure > 0.0 or explicit_flag)

            normalized_fractions = parse_chemical_formula(
                formula_text=formula_text,
                variables_text=variables_text,
            )
            if len(normalized_fractions) == 0:
                batch_results[item_index] = {
                    "status": "error",
                    "error_message": (
                        f"Không thể phân tích nguyên tố hợp lệ từ '{formula_text}'."
                    ),
                    "prediction": None,
                }
                continue

            (
                canonical_formula,
                element_ids_array,
                element_fractions_array,
                padding_mask_array,
                element_details,
            ) = encode_composition_to_tensors(normalized_fractions)

            valid_original_indices.append(item_index)
            valid_metadata_list.append(
                {
                    "model_version": self.model_version,
                    "input_formula": formula_text,
                    "input_variables": variables_text or "",
                    "canonical_formula": canonical_formula,
                    "applied_pressure_gigapascals": round(clamped_pressure, 3),
                    "pressure_conditioning_active": effective_pressure_known,
                    "unique_element_count": int((~padding_mask_array).sum()),
                    "elements": element_details,
                }
            )
            element_ids_list.append(element_ids_array)
            element_fractions_list.append(element_fractions_array)
            padding_mask_list.append(padding_mask_array)
            pressure_list.append(clamped_pressure)
            pressure_known_list.append(effective_pressure_known)

        valid_count = len(valid_original_indices)
        if valid_count == 0:
            return [entry for entry in batch_results if entry is not None]

        all_element_ids = numpy.stack(element_ids_list, axis=0)
        all_element_fractions = numpy.stack(element_fractions_list, axis=0)
        all_padding_masks = numpy.stack(padding_mask_list, axis=0)
        all_pressures = numpy.array(pressure_list, dtype=numpy.float32)
        all_pressure_known_masks = numpy.array(pressure_known_list, dtype=bool)

        active_thresholds = self._resolve_active_thresholds(
            custom_threshold_override=custom_threshold_override,
            use_out_of_fold_thresholds=use_out_of_fold_thresholds,
        )

        with torch.no_grad():
            for chunk_start in range(0, valid_count, INFERENCE_MINI_BATCH_SIZE):
                chunk_end = min(chunk_start + INFERENCE_MINI_BATCH_SIZE, valid_count)

                chunk_ids_tensor = torch.tensor(
                    all_element_ids[chunk_start:chunk_end],
                    device=self.compute_device,
                    dtype=torch.long,
                )
                chunk_fractions_tensor = torch.tensor(
                    all_element_fractions[chunk_start:chunk_end],
                    device=self.compute_device,
                    dtype=torch.float32,
                )
                chunk_mask_tensor = torch.tensor(
                    all_padding_masks[chunk_start:chunk_end],
                    device=self.compute_device,
                    dtype=torch.bool,
                )
                chunk_pressure_tensor = torch.tensor(
                    all_pressures[chunk_start:chunk_end],
                    device=self.compute_device,
                    dtype=torch.float32,
                )
                chunk_pressure_known_tensor = torch.tensor(
                    all_pressure_known_masks[chunk_start:chunk_end],
                    device=self.compute_device,
                    dtype=torch.bool,
                )

                chunk_fold_probabilities: list[numpy.ndarray] = []
                chunk_fold_log1p_temperature: list[numpy.ndarray] = []
                chunk_fold_temperature_kelvin: list[numpy.ndarray] = []

                for fold_model in self.ensemble_models:
                    model_outputs = fold_model(
                        element_ids=chunk_ids_tensor,
                        element_fractions=chunk_fractions_tensor,
                        padding_mask=chunk_mask_tensor,
                        element_properties_table=self.element_properties_table,
                        applied_pressure_gpa=chunk_pressure_tensor,
                        pressure_known_mask=chunk_pressure_known_tensor,
                        return_attention_weights=False,
                    )

                    probabilities_numpy = (
                        torch.sigmoid(model_outputs["superconductor_class_logits"])
                        .float()
                        .cpu()
                        .numpy()
                    )
                    log1p_temperature_numpy = (
                        model_outputs["predicted_log1p_tc"].float().cpu().numpy()
                    )
                    clipped_log1p = numpy.clip(
                        log1p_temperature_numpy,
                        a_min=MINIMUM_LOG1P_TEMPERATURE_CLIP,
                        a_max=MAXIMUM_LOG1P_TEMPERATURE_CLIP,
                    )
                    temperature_kelvin_numpy = numpy.expm1(clipped_log1p)

                    chunk_fold_probabilities.append(probabilities_numpy)
                    chunk_fold_log1p_temperature.append(log1p_temperature_numpy)
                    chunk_fold_temperature_kelvin.append(temperature_kelvin_numpy)

                stacked_probabilities = numpy.stack(chunk_fold_probabilities, axis=0)
                mean_probabilities_chunk = numpy.mean(stacked_probabilities, axis=0)
                standard_deviation_probabilities_chunk = numpy.std(
                    stacked_probabilities,
                    axis=0,
                )

                stacked_log1p = numpy.stack(chunk_fold_log1p_temperature, axis=0)
                mean_log1p_chunk = numpy.mean(stacked_log1p, axis=0)

                stacked_kelvin = numpy.stack(chunk_fold_temperature_kelvin, axis=0)
                mean_kelvin_chunk = numpy.mean(stacked_kelvin, axis=0)
                standard_deviation_kelvin_chunk = numpy.std(stacked_kelvin, axis=0)

                for local_offset in range(chunk_end - chunk_start):
                    global_valid_index = chunk_start + local_offset
                    original_index = valid_original_indices[global_valid_index]
                    metadata_entry = valid_metadata_list[global_valid_index]

                    (
                        detected_families,
                        top_candidate_family,
                        class_predictions_sorted,
                    ) = self._build_family_prediction_summary(
                        mean_probabilities=mean_probabilities_chunk[local_offset],
                        standard_deviation_probabilities=standard_deviation_probabilities_chunk[
                            local_offset
                        ],
                        active_thresholds=active_thresholds,
                    )

                    prediction_payload = {
                        **metadata_entry,
                        "detected_superconductor_families": detected_families,
                        "top_candidate_family": top_candidate_family,
                        "family_predictions": class_predictions_sorted,
                        "critical_temperature_prediction": {
                            "predicted_tc_kelvin_mean": round(
                                float(mean_kelvin_chunk[local_offset]), 2
                            ),
                            "predicted_tc_kelvin_std": round(
                                float(standard_deviation_kelvin_chunk[local_offset]), 2
                            ),
                            "predicted_log1p_tc_mean": round(
                                float(mean_log1p_chunk[local_offset]), 4
                            ),
                            "fold_tc_kelvin_values": [
                                round(
                                    float(stacked_kelvin[fold_index, local_offset]), 2
                                )
                                for fold_index in range(NUMBER_OF_ENSEMBLE_FOLDS)
                            ],
                        },
                    }
                    batch_results[original_index] = {
                        "status": "success",
                        "error_message": None,
                        "prediction": prediction_payload,
                    }

        return [entry for entry in batch_results if entry is not None]