from pathlib import Path
import time
import numpy
import torch
import torch.nn
import torch.nn.functional

from modal_budget_guard import (
    ContainerHardwareSpecification,
    ModalBudgetGuard,
)
from superconductor_architecture import (
    DualStreamSuperconductorNetwork,
    build_optimizer_parameter_groups,
    compute_formula_frequency_weights,
    compute_multitask_finetune_loss,
    compute_pairwise_pressure_loss,
    create_masked_element_inputs,
    evaluate_superconductor_predictions,
    find_optimal_classification_thresholds,
)


def run_complete_local_verification() -> None:
    """
    Kiểm thử toàn bộ luồng dữ liệu V2, kiến trúc Gated FiLM, Pairwise Delta-P Loss,
    gradient nhánh áp suất và bộ giám sát ngân sách trên máy cục bộ với chi phí 0 USD.
    """
    verification_start_timestamp = time.perf_counter()

    if torch.cuda.is_available():
        compute_device = torch.device("cuda")
        use_bfloat16_autocast = torch.cuda.is_bf16_supported()
        print(
            f"[1/6] Phát hiện GPU cục bộ: {torch.cuda.get_device_name(0)} | "
            f"Hỗ trợ bfloat16: {use_bfloat16_autocast}"
        )
    else:
        compute_device = torch.device("cpu")
        use_bfloat16_autocast = False
        print("[1/6] Không phát hiện CUDA, chuyển sang chạy kiểm thử trên CPU.")

    project_root_directory = Path(__file__).resolve().parents[2]
    pretrain_dataset_path = project_root_directory / "data/final_data/v2/pt/pretrain_dft_v2.pt"
    finetune_dataset_path = project_root_directory / "data/final_data/v2/pt/finetune_nims_v2.pt"

    if not pretrain_dataset_path.exists() or not finetune_dataset_path.exists():
        raise FileNotFoundError(
            f"Không tìm thấy tệp dữ liệu V2 tại: {project_root_directory / 'data/final_data/v2/pt'}"
        )

    pretrain_dictionary = torch.load(
        pretrain_dataset_path,
        map_location="cpu",
        weights_only=False,
    )
    finetune_dictionary = torch.load(
        finetune_dataset_path,
        map_location="cpu",
        weights_only=False,
    )
    print(
        f"[2/6] Đã nạp dữ liệu V2 thành công | "
        f"Pretrain: {pretrain_dictionary['element_ids'].shape[0]} mẫu | "
        f"Finetune: {finetune_dictionary['element_ids'].shape[0]} mẫu"
    )

    architecture_modes_to_verify = [
        "full_dual_stream",
        "global_mlp_only",
        "element_transformer_only",
    ]
    sample_batch_size = 64

    pretrain_element_ids = pretrain_dictionary["element_ids"][:sample_batch_size].to(
        device=compute_device, dtype=torch.long
    )
    pretrain_element_fractions = pretrain_dictionary["element_fractions"][:sample_batch_size].to(
        device=compute_device, dtype=torch.float32
    )
    pretrain_padding_mask = pretrain_dictionary["padding_mask"][:sample_batch_size].to(
        device=compute_device, dtype=torch.bool
    )
    pretrain_targets = pretrain_dictionary["targets"][:sample_batch_size].to(
        device=compute_device, dtype=torch.float32
    )
    element_properties_table = pretrain_dictionary["element_properties_normalized"].to(
        device=compute_device, dtype=torch.float32
    )

    print("[3/6] Đang kiểm thử lan truyền tiến và ngược giai đoạn Pretrain V2...")
    for current_architecture_mode in architecture_modes_to_verify:
        verification_model = DualStreamSuperconductorNetwork(
            hidden_dimension=256,
            number_of_transformer_layers=6,
            number_of_attention_heads=8,
            dropout_probability=0.15,
            architecture_mode=current_architecture_mode,
        ).to(compute_device)
        optimizer = torch.optim.AdamW(verification_model.parameters(), lr=5e-4)

        for _ in range(2):
            verification_model.train()
            optimizer.zero_grad(set_to_none=True)
            masked_element_ids, masked_element_targets = create_masked_element_inputs(
                element_ids=pretrain_element_ids,
                padding_mask=pretrain_padding_mask,
                sample_mask_probability=0.50,
            )

            with torch.amp.autocast(
                device_type=compute_device.type,
                dtype=torch.bfloat16,
                enabled=use_bfloat16_autocast,
            ):
                pretrain_outputs = verification_model(
                    element_ids=masked_element_ids,
                    element_fractions=pretrain_element_fractions,
                    padding_mask=pretrain_padding_mask,
                    element_properties_table=element_properties_table,
                )
                property_loss = torch.nn.functional.smooth_l1_loss(
                    input=pretrain_outputs["pretrain_property_predictions"],
                    target=pretrain_targets,
                    beta=0.50,
                )
                masked_element_loss = torch.nn.functional.cross_entropy(
                    input=pretrain_outputs["masked_element_logits"].reshape(-1, 119),
                    target=masked_element_targets.reshape(-1),
                    ignore_index=-100,
                )
                total_pretrain_loss = property_loss + 0.30 * masked_element_loss

            if torch.isnan(total_pretrain_loss) or torch.isinf(total_pretrain_loss):
                raise RuntimeError(
                    f"Phát hiện giá trị NaN/Inf trong Pretrain ở chế độ {current_architecture_mode}"
                )

            total_pretrain_loss.backward()
            torch.nn.utils.clip_grad_norm_(verification_model.parameters(), max_norm=1.0)
            optimizer.step()

    print("[4/6] Đang kiểm thử Finetune V2, Gated FiLM, Pairwise Delta-P Loss và gradient áp suất...")
    all_element_ids = finetune_dictionary["element_ids"].to(device=compute_device, dtype=torch.long)
    all_element_fractions = finetune_dictionary["element_fractions"].to(
        device=compute_device, dtype=torch.float32
    )
    all_padding_mask = finetune_dictionary["padding_mask"].to(device=compute_device, dtype=torch.bool)
    all_labels = finetune_dictionary["labels_multilabel"].to(
        device=compute_device, dtype=torch.float32
    )
    class_positive_weights = finetune_dictionary["pos_weight"].to(
        device=compute_device, dtype=torch.float32
    )
    all_log1p_tc = finetune_dictionary["log1p_tc"].to(device=compute_device, dtype=torch.float32)
    all_tc_pressure_safe_mask = finetune_dictionary["tc_pressure_safe_mask"].to(
        device=compute_device, dtype=torch.bool
    )
    all_pressure_gpa = finetune_dictionary["applied_pressure_gpa"].to(
        device=compute_device, dtype=torch.float32
    )
    all_pressure_known_mask = finetune_dictionary["pressure_known_mask"].to(
        device=compute_device, dtype=torch.bool
    )

    fold_zero_pairs = finetune_dictionary["training_multi_pressure_pairs_by_fold"]["fold_0"]
    pair_batch_size = min(32, int(fold_zero_pairs["index_a"].shape[0]))
    pair_index_a = fold_zero_pairs["index_a"][:pair_batch_size].to(
        device=compute_device, dtype=torch.long
    )
    pair_index_b = fold_zero_pairs["index_b"][:pair_batch_size].to(
        device=compute_device, dtype=torch.long
    )
    pair_weights = fold_zero_pairs["pair_weights"][:pair_batch_size].to(
        device=compute_device, dtype=torch.float32
    )

    sample_formulas = finetune_dictionary["canonical_formulas"][:sample_batch_size]
    sample_frequency_weights = compute_formula_frequency_weights(sample_formulas).to(compute_device)

    full_verification_model = DualStreamSuperconductorNetwork(
        hidden_dimension=256,
        number_of_transformer_layers=6,
        number_of_attention_heads=8,
        dropout_probability=0.20,
        architecture_mode="full_dual_stream",
    ).to(compute_device)

    parameter_groups = build_optimizer_parameter_groups(
        model=full_verification_model,
        base_learning_rate=4e-4,
        weight_decay=1e-2,
        pressure_learning_rate_multiplier=2.0,
    )
    finetune_optimizer = torch.optim.AdamW(parameter_groups)

    pressure_gradient_norm = 0.0
    for _ in range(2):
        full_verification_model.train()
        finetune_optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast(
            device_type=compute_device.type,
            dtype=torch.bfloat16,
            enabled=use_bfloat16_autocast,
        ):
            finetune_outputs = full_verification_model(
                element_ids=all_element_ids[:sample_batch_size],
                element_fractions=all_element_fractions[:sample_batch_size],
                padding_mask=all_padding_mask[:sample_batch_size],
                element_properties_table=element_properties_table,
                applied_pressure_gpa=all_pressure_gpa[:sample_batch_size],
                pressure_known_mask=all_pressure_known_mask[:sample_batch_size],
                return_attention_weights=True,
            )
            base_loss, _, _ = compute_multitask_finetune_loss(
                superconductor_class_logits=finetune_outputs["superconductor_class_logits"],
                predicted_log1p_tc=finetune_outputs["predicted_log1p_tc"],
                target_multilabel=all_labels[:sample_batch_size],
                target_log1p_tc=all_log1p_tc[:sample_batch_size],
                tc_valid_mask=all_tc_pressure_safe_mask[:sample_batch_size],
                class_positive_weights=class_positive_weights,
                sample_weights=sample_frequency_weights,
                regression_loss_weight=0.35,
                applied_pressure_gpa=all_pressure_gpa[:sample_batch_size],
                pressure_known_mask=all_pressure_known_mask[:sample_batch_size],
                pressure_importance_alpha=1.50,
            )

            combined_pair_indices = torch.cat([pair_index_a, pair_index_b], dim=0)
            pair_outputs = full_verification_model(
                element_ids=all_element_ids[combined_pair_indices],
                element_fractions=all_element_fractions[combined_pair_indices],
                padding_mask=all_padding_mask[combined_pair_indices],
                element_properties_table=element_properties_table,
                applied_pressure_gpa=all_pressure_gpa[combined_pair_indices],
                pressure_known_mask=all_pressure_known_mask[combined_pair_indices],
            )
            pairwise_loss = compute_pairwise_pressure_loss(
                predicted_log1p_tc_first=pair_outputs["predicted_log1p_tc"][:pair_batch_size],
                predicted_log1p_tc_second=pair_outputs["predicted_log1p_tc"][pair_batch_size:],
                target_log1p_tc_first=all_log1p_tc[pair_index_a],
                target_log1p_tc_second=all_log1p_tc[pair_index_b],
                pair_weights=pair_weights,
            )
            total_finetune_loss = base_loss + 0.50 * pairwise_loss

        if torch.isnan(total_finetune_loss) or torch.isinf(total_finetune_loss):
            raise RuntimeError("Phát hiện giá trị NaN/Inf trong giai đoạn Finetune V2.")

        total_finetune_loss.backward()
        pressure_gradient_norm = sum(
            float(parameter.grad.norm().item())
            for parameter in full_verification_model.pressure_conditioning_gate.parameters()
            if parameter.grad is not None
        )
        finetune_optimizer.step()

    if pressure_gradient_norm <= 0.0:
        raise RuntimeError("Gradient của khối điều chế áp suất Gated FiLM bằng 0.")

    print(f"      -> Tổng chuẩn gradient nhánh Gated FiLM áp suất: {pressure_gradient_norm:.6f} (> 0 hợp lệ)")
    assert finetune_outputs["last_layer_attention_weights"].shape == (sample_batch_size, 8, 10, 10)

    print("[5/6] Đang kiểm thử bộ tìm ngưỡng tối ưu và tính điểm F1 (Record-level & Formula-level)...")
    full_verification_model.eval()
    with torch.no_grad():
        evaluation_outputs = full_verification_model(
            element_ids=all_element_ids[:sample_batch_size],
            element_fractions=all_element_fractions[:sample_batch_size],
            padding_mask=all_padding_mask[:sample_batch_size],
            element_properties_table=element_properties_table,
            applied_pressure_gpa=all_pressure_gpa[:sample_batch_size],
            pressure_known_mask=all_pressure_known_mask[:sample_batch_size],
        )
        predicted_probabilities = (
            torch.sigmoid(evaluation_outputs["superconductor_class_logits"])
            .float()
            .cpu()
            .numpy()
        )
        predicted_log1p_tc = evaluation_outputs["predicted_log1p_tc"].float().cpu().numpy()

    optimal_thresholds = find_optimal_classification_thresholds(
        validation_probabilities=predicted_probabilities,
        validation_targets=all_labels[:sample_batch_size].cpu().numpy(),
    )
    evaluation_metrics = evaluate_superconductor_predictions(
        predicted_probabilities=predicted_probabilities,
        target_multilabel=all_labels[:sample_batch_size].cpu().numpy(),
        predicted_log1p_tc=predicted_log1p_tc,
        target_log1p_tc=all_log1p_tc[:sample_batch_size].cpu().numpy(),
        tc_valid_mask=all_tc_pressure_safe_mask[:sample_batch_size].cpu().numpy(),
        canonical_formulas=sample_formulas,
        classification_thresholds=optimal_thresholds,
    )
    assert "record_macro_f1" in evaluation_metrics and "formula_macro_f1" in evaluation_metrics

    print("[6/6] Đang kiểm thử cấu hình khóa ngân sách ModalBudgetGuard (không ghi sổ cái)...")
    temporary_ledger_path = Path("/tmp/test_modal_budget_guard_dry_run.json")
    if temporary_ledger_path.exists():
        temporary_ledger_path.unlink()

    budget_guard = ModalBudgetGuard(
        monthly_free_credit_limit_usd=30.00,
        safety_reserve_buffer_usd=1.00,
        ledger_file_path=temporary_ledger_path,
    )
    budget_guard.manually_sync_spent_amount_from_dashboard(actual_dashboard_spent_usd=1.78)

    test_hardware_specification = ContainerHardwareSpecification(
        gpu_specification="B200",
        cpu_physical_cores=4.0,
        memory_gibibytes=16.0,
        timeout_seconds=540,
        scaledown_window_seconds=2,
    )
    cost_estimation = budget_guard.verify_budget_before_execution(
        hardware_spec=test_hardware_specification,
        maximum_session_budget_usd=1.00,
    )
    temporary_ledger_path.unlink()

    elapsed_seconds = time.perf_counter() - verification_start_timestamp
    print(
        f"\nTHÀNH CÔNG 100% TRONG {elapsed_seconds:.2f} GIÂY (CHI PHÍ: $0.0000)!\n"
        f"Chi phí kịch trần 1 phiên B200 (540s): ${cost_estimation.worst_case_total_cost_usd:.4f} USD | "
        f"Sẵn sàng chạy dây chuyền V2 trên Modal!"
    )


if __name__ == "__main__":
    run_complete_local_verification()