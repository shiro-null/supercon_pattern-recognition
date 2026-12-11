"""
Ứng dụng FastAPI phiên bản 2 cung cấp dịch vụ REST API cho bài toán nhận dạng mẫu
họ vật liệu siêu dẫn và dự đoán nhiệt độ tới hạn Tc có điều chế áp suất Gated FiLM.
"""

from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, status
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from formula_preprocessor import (
    DEFAULT_CLASSIFICATION_THRESHOLD,
    MAXIMUM_PRESSURE_GIGAPASCALS,
    MINIMUM_PRESSURE_GIGAPASCALS,
    SUPERCONDUCTOR_CLASS_DESCRIPTIONS_VIETNAMESE,
    SUPERCONDUCTOR_CLASS_NAMES,
)
from inference_service import (
    NUMBER_OF_ENSEMBLE_FOLDS,
    SuperconductorEnsembleInferenceService,
)


MAXIMUM_BATCH_SIZE: int = 5000
MAXIMUM_STRING_FIELD_LENGTH: int = 500
inference_service_instance = SuperconductorEnsembleInferenceService()


@asynccontextmanager
async def application_lifespan(application_instance: FastAPI):
    """Nạp toàn bộ trọng số mô hình 5-Fold V2 ngay khi máy chủ FastAPI khởi động."""
    inference_service_instance.load_artifacts()
    yield


fastapi_application = FastAPI(
    title="API Nhận Dạng Mẫu Vật Liệu Siêu Dẫn V2 (Dual-Stream + Gated FiLM)",
    description=(
        "Dịch vụ suy luận tổ hợp 5-Fold phiên bản 2 phục vụ phân loại đa nhãn 12 họ siêu dẫn "
        "và hồi quy nhiệt độ tới hạn Tc (Kelvin) điều chế áp suất bằng Gated FiLM và Pairwise Delta-P Loss."
    ),
    version="2.0.0",
    lifespan=application_lifespan,
)

fastapi_application.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class SingleCompoundPredictionRequest(BaseModel):
    """Dữ liệu đầu vào cho một hợp chất hóa học cần dự đoán."""

    formula: str = Field(
        ...,
        min_length=1,
        max_length=MAXIMUM_STRING_FIELD_LENGTH,
        description="Công thức hóa học (ví dụ: YBa2Cu3O7, MgB2, LaFeAsO1-xFx, LaH10, H3S).",
        examples=["LaFeAsO1-xFx"],
    )
    variables: str | None = Field(
        default=None,
        max_length=MAXIMUM_STRING_FIELD_LENGTH,
        description="Giá trị biến pha tạp nếu có (ví dụ: x=0.15, y=0.05).",
        examples=["x=0.15"],
    )
    applied_pressure_gigapascals: float = Field(
        default=0.0,
        ge=MINIMUM_PRESSURE_GIGAPASCALS,
        le=MAXIMUM_PRESSURE_GIGAPASCALS,
        description="Áp suất thí nghiệm tính theo đơn vị GPa (mặc định 0.0 GPa).",
        examples=[0.0],
    )
    is_pressure_explicitly_measured: bool = Field(
        default=False,
        description=(
            "Kích hoạt cổng Gated FiLM tại 0.0 GPa khi xác nhận áp suất 0 GPa là số đo thực nghiệm rõ ràng. "
            "Khi áp suất > 0.0 GPa, cổng FiLM luôn tự động kích hoạt."
        ),
    )
    use_out_of_fold_thresholds: bool = Field(
        default=False,
        description=(
            "Sử dụng ngưỡng cắt tối ưu Out-of-Fold theo từng họ thay cho ngưỡng mặc định 0.50 "
            "(mặc định False do ngưỡng 0.50 cho điểm Macro-F1 cao nhất trên bản V2)."
        ),
    )
    custom_threshold_override: float | None = Field(
        default=None,
        ge=0.05,
        le=0.95,
        description="Ngưỡng cắt xác suất tùy chỉnh (ưu tiên cao nhất nếu được chỉ định).",
    )


class BatchCompoundPredictionRequest(BaseModel):
    """Dữ liệu đầu vào cho yêu cầu dự đoán hàng loạt công thức."""

    compounds: list[SingleCompoundPredictionRequest] = Field(
        ...,
        min_length=1,
        max_length=MAXIMUM_BATCH_SIZE,
        description="Danh sách các hợp chất hóa học cần suy luận.",
    )
    use_out_of_fold_thresholds: bool = Field(
        default=False,
        description="Áp dụng ngưỡng tối ưu Out-of-Fold cho toàn bộ lô nếu không truyền ngưỡng tùy chỉnh.",
    )
    custom_threshold_override: float | None = Field(
        default=None,
        ge=0.05,
        le=0.95,
        description="Ngưỡng cắt xác suất áp dụng chung cho toàn bộ danh sách nếu được chỉ định.",
    )


@fastapi_application.get("/health", tags=["Hệ thống"])
def check_service_health() -> dict:
    """Kiểm tra trạng thái sẵn sàng của máy chủ suy luận và các mô hình V2 đã nạp."""
    is_model_ready = len(inference_service_instance.ensemble_models) == NUMBER_OF_ENSEMBLE_FOLDS
    return {
        "status": "healthy" if is_model_ready else "initializing",
        "model_version": inference_service_instance.model_version,
        "loaded_ensemble_folds": len(inference_service_instance.ensemble_models),
        "compute_device": str(inference_service_instance.compute_device),
        "checkpoint_path": str(inference_service_instance.checkpoint_file_path),
    }


@fastapi_application.get("/metadata", tags=["Hệ thống"])
def get_model_metadata() -> dict:
    """Trả về thông số kiến trúc mạng V2, danh sách 12 họ siêu dẫn và các mức ngưỡng cắt."""
    out_of_fold_threshold_mapping = {
        class_name: round(
            float(inference_service_instance.out_of_fold_calibrated_thresholds[index]), 4
        )
        for index, class_name in enumerate(SUPERCONDUCTOR_CLASS_NAMES)
    }
    return {
        "model_version": inference_service_instance.model_version,
        "architecture_name": "DualStreamSuperconductorNetwork",
        "architecture_mode": "full_dual_stream",
        "pressure_conditioning_module": "GatedPressureConditioningFiLM",
        "ensemble_folds": NUMBER_OF_ENSEMBLE_FOLDS,
        "default_classification_threshold": DEFAULT_CLASSIFICATION_THRESHOLD,
        "pretrained_configuration": inference_service_instance.pretrained_configuration,
        "finetune_configuration": inference_service_instance.finetune_configuration,
        "superconductor_classes": [
            {
                "index": index,
                "class_name": class_name,
                "description_vietnamese": SUPERCONDUCTOR_CLASS_DESCRIPTIONS_VIETNAMESE[
                    class_name
                ],
                "default_threshold": DEFAULT_CLASSIFICATION_THRESHOLD,
                "out_of_fold_threshold": out_of_fold_threshold_mapping[class_name],
            }
            for index, class_name in enumerate(SUPERCONDUCTOR_CLASS_NAMES)
        ],
        "threshold_source": inference_service_instance.threshold_source_description,
    }


@fastapi_application.post("/predict", tags=["Suy luận"])
def predict_single_superconductor(
    prediction_request: SingleCompoundPredictionRequest,
) -> dict:
    """Dự đoán họ siêu dẫn, nhiệt độ tới hạn Tc và ma trận chú ý cho một hợp chất."""
    try:
        return inference_service_instance.predict_single_compound(
            formula_text=prediction_request.formula,
            variables_text=prediction_request.variables,
            applied_pressure_gigapascals=prediction_request.applied_pressure_gigapascals,
            is_pressure_explicitly_measured=prediction_request.is_pressure_explicitly_measured,
            custom_threshold_override=prediction_request.custom_threshold_override,
            use_out_of_fold_thresholds=prediction_request.use_out_of_fold_thresholds,
        )
    except ValueError as validation_error:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=str(validation_error),
        ) from validation_error
    except Exception as internal_error:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Lỗi hệ thống trong quá trình suy luận: {internal_error}",
        ) from internal_error


@fastapi_application.post("/predict/batch", tags=["Suy luận"])
def predict_batch_superconductors(
    batch_request: BatchCompoundPredictionRequest,
) -> dict:
    """Dự đoán hàng loạt cho danh sách nhiều công thức hóa học."""
    serialized_items = [
        item.model_dump() for item in batch_request.compounds
    ]
    results = inference_service_instance.predict_batch_compounds(
        compound_items=serialized_items,
        custom_threshold_override=batch_request.custom_threshold_override,
        use_out_of_fold_thresholds=batch_request.use_out_of_fold_thresholds,
    )
    successful_count = sum(1 for entry in results if entry["status"] == "success")
    return {
        "total_requested": len(results),
        "successful_count": successful_count,
        "failed_count": len(results) - successful_count,
        "results": results,
    }