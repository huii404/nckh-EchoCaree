"""
Trợ giúp đánh giá (Benchmark Helper) cho Phân hệ Theo dõi Lối sống & Cảm biến (M4):
- Đếm bước chân (Precision, Recall, F1-Score, FPR, MAE, latency_ms_per_sample)
- Phát hiện té ngã 2 pha (Precision, Recall, F1-Score, FPR, latency_ms_per_sample)
- Phát hiện bất thường PyOD: untuned IForest vs tuned IForest vs tuned LOF (+ saved bundle)

Import không gây side effect; có thể chạy trực tiếp hoặc được gọi từ `code/evaluation/`.
"""

from pathlib import Path
import pickle
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Union

import numpy as np

CODE_DIR = Path(__file__).resolve().parent.parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from lifestyle_tracker.activity_monitor import LifestyleMonitor
from lifestyle_tracker.simulate_phone_sensors import (
    generate_fall_stillness_trace,
    generate_gentle_walking_trace,
    generate_noisy_standing_trace,
    generate_noisy_walking_trace,
    generate_phone_drop_trace,
    generate_running_stairs_trace,
)
from lifestyle_tracker.step_counter import PhoneSensorStepCounter
from lifestyle_tracker.train_lifestyle_pyod import (
    DEFAULT_MODEL_PATH,
    extract_feature_matrix,
    generate_30d_lifestyle_dataset,
    generate_heldout_lifestyle_dataset,
    load_baseline_config,
    train_and_tune_models,
)


def compute_classification_metrics(y_true: Sequence[int], y_pred: Sequence[int]) -> Dict[str, Any]:
    """Tính TP, FP, TN, FN, Precision, Recall, F1-Score, FPR và Accuracy."""
    tp = sum(1 for yt, yp in zip(y_true, y_pred) if yt == 1 and yp == 1)
    fp = sum(1 for yt, yp in zip(y_true, y_pred) if yt == 0 and yp == 1)
    tn = sum(1 for yt, yp in zip(y_true, y_pred) if yt == 0 and yp == 0)
    fn = sum(1 for yt, yp in zip(y_true, y_pred) if yt == 1 and yp == 0)

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
    accuracy = (tp + tn) / len(y_true) if len(y_true) > 0 else 0.0

    return {
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1_score": round(f1, 4),
        "fpr": round(fpr, 4),
        "accuracy": round(accuracy, 4),
    }


def evaluate_step_and_fall(seed: int = 42) -> Dict[str, Any]:
    """Đánh giá bộ đếm bước chân & phát hiện té ngã 2 pha trên tập kịch bản có nhãn."""
    step_cases = [
        ("noisy_standing_6hz", generate_noisy_standing_trace(6.0, 20.0, 2.0, 6.0, "m/s2", seed), 0, 0),
        ("noisy_standing_7hz", generate_noisy_standing_trace(6.0, 20.0, 1.8, 7.0, "m/s2", seed + 1), 0, 0),
        (
            "still_resting",
            [{"timestamp": round(i * 0.1, 2), "ax": 0.03, "ay": 9.81, "az": -0.02, "unit": "m/s2"} for i in range(50)],
            0,
            0,
        ),
        ("gentle_walking", generate_gentle_walking_trace(10.0, 20.0, 1.6, 1.35, "m/s2"), 1, 16),
        ("noisy_walking_10hz", generate_noisy_walking_trace(12, 10.0, 1.7, 1.4, "m/s2", seed), 1, 12),
        ("noisy_walking_20hz", generate_noisy_walking_trace(12, 20.0, 1.7, 1.4, "m/s2", seed), 1, 12),
        ("noisy_walking_50hz", generate_noisy_walking_trace(12, 50.0, 1.7, 1.4, "m/s2", seed), 1, 12),
        ("running_stairs", generate_running_stairs_trace(10.0, 20.0, 2.8, True, "m/s2"), 1, 28),
    ]

    step_y_true: List[int] = []
    step_y_pred: List[int] = []
    step_abs_errors: List[float] = []
    step_samples_total = 0

    t0 = time.perf_counter()
    for _name, samples, is_walk_true, expected_count in step_cases:
        counter = PhoneSensorStepCounter()
        res = counter.process_batch(samples)
        step_samples_total += len(samples)
        step_y_true.append(is_walk_true)
        step_y_pred.append(1 if res["total_steps"] > 0 else 0)
        step_abs_errors.append(abs(res["total_steps"] - expected_count))
    step_elapsed_ms = (time.perf_counter() - t0) * 1000.0

    step_metrics = compute_classification_metrics(step_y_true, step_y_pred)
    step_metrics["step_count_mae"] = round(float(np.mean(step_abs_errors)), 4)
    step_metrics["latency_ms_per_sample"] = round(step_elapsed_ms / max(1, step_samples_total), 6)
    step_metrics["num_traces"] = len(step_cases)

    # Bộ đánh giá té ngã (>= 16 chuỗi có nhãn: 6 té ngã thật + 10 chuỗi không phải té ngã)
    stale_impact_trace = [
        {"timestamp": 0.0, "ax": 0.0, "ay": 9.81, "az": 0.0, "unit": "m/s2"},
        {"timestamp": 1.0, "ax": 0.0, "ay": 27.5, "az": 0.0, "unit": "m/s2"},
        {"timestamp": 1.4, "ax": 0.0, "ay": 13.5, "az": 0.0, "unit": "m/s2"},
        {"timestamp": 5.0, "ax": 0.0, "ay": 9.81, "az": 0.0, "unit": "m/s2"},
        {"timestamp": 5.2, "ax": 0.0, "ay": 9.81, "az": 0.0, "unit": "m/s2"},
    ]
    single_spike_active = [
        {"timestamp": 0.0, "ax": 0.0, "ay": 9.81, "az": 0.0, "unit": "m/s2"},
        {"timestamp": 0.5, "ax": 0.0, "ay": 29.0, "az": 0.0, "unit": "m/s2"},
        {"timestamp": 0.7, "ax": 0.0, "ay": 14.0, "az": 0.0, "unit": "m/s2"},
        {"timestamp": 0.9, "ax": 0.0, "ay": 13.0, "az": 0.0, "unit": "m/s2"},
        {"timestamp": 1.1, "ax": 0.0, "ay": 12.2, "az": 0.0, "unit": "m/s2"},
    ]
    moderate_bump_still = [
        {"timestamp": 0.0, "ax": 0.0, "ay": 9.81, "az": 0.0, "unit": "m/s2"},
        {"timestamp": 0.5, "ax": 0.0, "ay": 18.5, "az": 0.0, "unit": "m/s2"},
        {"timestamp": 0.8, "ax": 0.0, "ay": 9.81, "az": 0.0, "unit": "m/s2"},
        {"timestamp": 1.2, "ax": 0.0, "ay": 9.81, "az": 0.0, "unit": "m/s2"},
    ]

    fall_cases = [
        ("fall_ms2_28", generate_fall_stillness_trace("m/s2", 28.5, 1.0, 10.0, 3), 1),
        ("fall_ms2_32", generate_fall_stillness_trace("m/s2", 32.0, 0.8, 20.0, 2), 1),
        ("fall_ms2_26", generate_fall_stillness_trace("m/s2", 26.2, 1.2, 10.0, 2), 1),
        ("fall_g_29", generate_fall_stillness_trace("g", 29.5, 1.0, 10.0, 3), 1),
        ("fall_g_33", generate_fall_stillness_trace("g", 33.0, 0.9, 20.0, 2), 1),
        ("fall_minimal_prewalk", generate_fall_stillness_trace("m/s2", 27.5, 0.8, 10.0, 1), 1),
        ("drop_pickup_rest_ms2", generate_phone_drop_trace("pickup_and_rest", "m/s2"), 0),
        ("drop_pickup_rest_g", generate_phone_drop_trace("pickup_and_rest", "g"), 0),
        ("drop_resume_walking", generate_phone_drop_trace("resume_walking", "m/s2"), 0),
        ("stale_impact_late_rest", stale_impact_trace, 0),
        ("running_stairs_spikes", generate_running_stairs_trace(10.0, 20.0, 2.8, True, "m/s2"), 0),
        ("noisy_standing", generate_noisy_standing_trace(6.0, 20.0, 2.0, 6.0, "m/s2", seed), 0),
        ("gentle_walking", generate_gentle_walking_trace(10.0, 20.0, 1.6, 1.35, "m/s2"), 0),
        ("noisy_walking_20hz", generate_noisy_walking_trace(12, 20.0, 1.7, 1.4, "m/s2", seed), 0),
        ("single_spike_active", single_spike_active, 0),
        ("moderate_bump_still", moderate_bump_still, 0),
    ]

    fall_y_true: List[int] = []
    fall_y_pred: List[int] = []
    fall_samples_total = 0

    t1 = time.perf_counter()
    for _name, samples, is_fall_true in fall_cases:
        counter = PhoneSensorStepCounter()
        res = counter.process_batch(samples)
        fall_samples_total += len(samples)
        fall_y_true.append(is_fall_true)
        fall_y_pred.append(1 if res["fall_suspected"] else 0)
    fall_elapsed_ms = (time.perf_counter() - t1) * 1000.0

    fall_metrics = compute_classification_metrics(fall_y_true, fall_y_pred)
    fall_metrics["latency_ms_per_sample"] = round(fall_elapsed_ms / max(1, fall_samples_total), 6)
    fall_metrics["num_traces"] = len(fall_cases)

    return {
        "step_detection": step_metrics,
        "fall_detection": fall_metrics,
    }


def evaluate_pyod_models(
    model_path: Optional[Union[str, Path]] = None,
    seed: int = 42,
) -> Dict[str, Any]:
    """
    Đánh giá untuned IForest vs tuned IForest vs tuned LOF (+ saved bundle nếu tồn tại)
    trên cùng một tập kiểm thử độc lập (held-out).
    """
    cfg = load_baseline_config()
    df_train = generate_30d_lifestyle_dataset(output_csv_path=None, seed=seed, baseline_config=cfg)
    df_heldout = generate_heldout_lifestyle_dataset(seed=seed + 59, num_days=24, baseline_config=cfg)

    train_res = train_and_tune_models(
        df_train=df_train,
        df_heldout=df_heldout,
        model_output_path=None,
        csv_output_path=None,
        seed=seed,
        baseline_config=cfg,
    )
    metrics = dict(train_res["metrics"])

    target_model = Path(model_path) if model_path is not None else DEFAULT_MODEL_PATH
    if target_model.exists() and target_model.is_file():
        with target_model.open("rb") as f:
            bundle = pickle.load(f)
        x_test = extract_feature_matrix(df_heldout, typical_wakeup=cfg.get("typical_wakeup_time", "06:30"))
        y_test = df_heldout["is_anomaly"].to_numpy(dtype=int).tolist()
        scaler = bundle.get("scaler")
        clf = bundle["pyod_model"]
        thresh = bundle.get("threshold")
        x_in = scaler.transform(x_test) if scaler is not None else x_test
        if thresh is not None and hasattr(clf, "decision_function"):
            scores = np.asarray(clf.decision_function(x_in), dtype=float)
            y_pred = (scores > float(thresh)).astype(int).tolist()
        else:
            y_pred = np.asarray(clf.predict(x_in), dtype=int).tolist()
        bundle_m = compute_classification_metrics(y_test, y_pred)

        t0 = time.perf_counter()
        for _ in range(200):
            s_in = scaler.transform(x_test[0:1]) if scaler is not None else x_test[0:1]
            if thresh is not None and hasattr(clf, "decision_function"):
                _ = float(clf.decision_function(s_in)[0]) > float(thresh)
            else:
                _ = int(clf.predict(s_in)[0]) == 1
        bundle_m["latency_ms_per_sample"] = round(((time.perf_counter() - t0) * 1000.0) / 200.0, 4)
        bundle_m["model_type"] = bundle.get("model_type")
        bundle_m["threshold"] = float(thresh) if thresh is not None else None
        metrics["saved_bundle"] = bundle_m

    return {
        "untuned_iforest": metrics["untuned_iforest"],
        "tuned_iforest": metrics["tuned_iforest"],
        "tuned_lof": metrics["tuned_lof"],
        "saved_bundle": metrics.get("saved_bundle"),
        "best_model": metrics["selected_model"],
        "fpr_reduction_abs": metrics["fpr_reduction_abs"],
        "fpr_reduction_rel_pct": metrics["fpr_reduction_rel_pct"],
    }


def run_lifestyle_benchmarks(
    model_path: Optional[Union[str, Path]] = None,
    seed: int = 42,
) -> Dict[str, Any]:
    """Chạy toàn bộ benchmark M4 và trả về summary_rows chuẩn hóa cho M6."""
    sf = evaluate_step_and_fall(seed=seed)
    pyod_res = evaluate_pyod_models(model_path=model_path, seed=seed)

    summary_rows = [
        {
            "subsystem": "lifestyle_tracker",
            "task": "step_window_detection",
            "model": "PhoneSensorStepCounter(adaptive_ema)",
            "precision": sf["step_detection"]["precision"],
            "recall": sf["step_detection"]["recall"],
            "f1_score": sf["step_detection"]["f1_score"],
            "fpr": sf["step_detection"]["fpr"],
            "latency_ms": sf["step_detection"]["latency_ms_per_sample"],
        },
        {
            "subsystem": "lifestyle_tracker",
            "task": "fall_2phase_detection",
            "model": "PhoneSensorStepCounter(2phase)",
            "precision": sf["fall_detection"]["precision"],
            "recall": sf["fall_detection"]["recall"],
            "f1_score": sf["fall_detection"]["f1_score"],
            "fpr": sf["fall_detection"]["fpr"],
            "latency_ms": sf["fall_detection"]["latency_ms_per_sample"],
        },
        {
            "subsystem": "lifestyle_tracker",
            "task": "daily_anomaly_detection",
            "model": "untuned_iforest(raw_c0.1)",
            "precision": pyod_res["untuned_iforest"]["precision"],
            "recall": pyod_res["untuned_iforest"]["recall"],
            "f1_score": pyod_res["untuned_iforest"]["f1_score"],
            "fpr": pyod_res["untuned_iforest"]["fpr"],
            "latency_ms": pyod_res["untuned_iforest"]["latency_ms_per_sample"],
        },
        {
            "subsystem": "lifestyle_tracker",
            "task": "daily_anomaly_detection",
            "model": "tuned_iforest(scaled)",
            "precision": pyod_res["tuned_iforest"]["precision"],
            "recall": pyod_res["tuned_iforest"]["recall"],
            "f1_score": pyod_res["tuned_iforest"]["f1_score"],
            "fpr": pyod_res["tuned_iforest"]["fpr"],
            "latency_ms": pyod_res["tuned_iforest"]["latency_ms_per_sample"],
        },
        {
            "subsystem": "lifestyle_tracker",
            "task": "daily_anomaly_detection",
            "model": "tuned_lof(scaled)",
            "precision": pyod_res["tuned_lof"]["precision"],
            "recall": pyod_res["tuned_lof"]["recall"],
            "f1_score": pyod_res["tuned_lof"]["f1_score"],
            "fpr": pyod_res["tuned_lof"]["fpr"],
            "latency_ms": pyod_res["tuned_lof"]["latency_ms_per_sample"],
        },
    ]

    return {
        "step_detection": sf["step_detection"],
        "fall_detection": sf["fall_detection"],
        "pyod": pyod_res,
        "summary_rows": summary_rows,
    }


def main() -> None:
    report = run_lifestyle_benchmarks(model_path=DEFAULT_MODEL_PATH, seed=42)
    print("=== BẢNG CHỈ SỐ ĐÁNH GIÁ LỐI SỐNG & CẢM BIẾN (M4) ===")
    print(f"{'Task':24s} | {'Model':36s} | {'Prec':6s} | {'Rec':6s} | {'F1':6s} | {'FPR':6s} | {'Lat(ms)':9s}")
    print("-" * 108)
    for row in report["summary_rows"]:
        print(
            f"{row['task']:24s} | {row['model']:36s} | "
            f"{row['precision']:6.4f} | {row['recall']:6.4f} | {row['f1_score']:6.4f} | "
            f"{row['fpr']:6.4f} | {row['latency_ms']:9.4f}"
        )
    pyod_info = report["pyod"]
    print(
        f"\nBest PyOD model: {pyod_info['best_model']} | "
        f"FPR reduction vs untuned: {pyod_info['fpr_reduction_abs']:+.4f} "
        f"({pyod_info['fpr_reduction_rel_pct']:.1f}%)"
    )


if __name__ == "__main__":
    main()
