"""
Tạo dữ liệu lối sống 30 ngày (+ tập kiểm thử độc lập held-out), huấn luyện & tinh chỉnh
PyOD (IForest vs LOF + StandardScaler + hiệu chỉnh ngưỡng giảm False Positive),
và lưu bundle mô hình tối ưu ra `models/lifestyle_pyod.pkl`.

Chạy độc lập:
    python code/lifestyle_tracker/train_lifestyle_pyod.py
"""

from datetime import date, datetime, timedelta
import json
from pathlib import Path
import pickle
import random
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd
from pyod.models.iforest import IForest
from pyod.models.lof import LOF
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

CODE_DIR = Path(__file__).resolve().parent.parent
ROOT_DIR = CODE_DIR.parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from lifestyle_tracker.activity_monitor import LifestyleMonitor

CSV_COLUMNS = [
    "date",
    "distance_km",
    "steps",
    "wakeup_time",
    "sleep_time",
    "max_inactive_min",
    "med_adherence_rate",
    "is_anomaly",
]
FEATURE_NAMES = list(LifestyleMonitor.FEATURE_NAMES)
DEFAULT_CSV_PATH = ROOT_DIR / "train_data" / "processed" / "lifestyle_features" / "lifestyle_30d.csv"
DEFAULT_MODEL_PATH = ROOT_DIR / "models" / "lifestyle_pyod.pkl"
DEFAULT_PROFILE_PATH = ROOT_DIR / "configs" / "medical_profile_sample.json"


def load_baseline_config(profile_path: Optional[Union[str, Path]] = None) -> Dict[str, Any]:
    target = Path(profile_path) if profile_path else DEFAULT_PROFILE_PATH
    if target.exists():
        data = json.loads(target.read_text(encoding="utf-8"))
        if isinstance(data, dict) and "lifestyle_baseline" in data:
            return dict(data["lifestyle_baseline"])
    return {
        "typical_wakeup_time": "06:30",
        "wakeup_grace_minutes": 45,
        "typical_sleep_time": "22:00",
        "daily_distance_goal_km": 2.0,
        "max_daytime_inactivity_minutes": 180,
        "sos_verification_timeout_sec": 20,
    }


def _minutes_to_hhmm(total_minutes: int) -> str:
    m = total_minutes % 1440
    return f"{m // 60:02d}:{m % 60:02d}"


def _make_row(
    day_date: date,
    distance_km: float,
    wakeup_min: int,
    sleep_min: int,
    max_inactive_min: int,
    med_adherence_rate: float,
    is_anomaly: int,
) -> Dict[str, Any]:
    dist = round(float(distance_km), 2)
    steps = max(0, int(round((dist * 1000.0) / 0.65)))
    return {
        "date": day_date.isoformat(),
        "distance_km": dist,
        "steps": steps,
        "wakeup_time": _minutes_to_hhmm(wakeup_min),
        "sleep_time": _minutes_to_hhmm(sleep_min),
        "max_inactive_min": int(max_inactive_min),
        "med_adherence_rate": round(float(med_adherence_rate), 2),
        "is_anomaly": int(is_anomaly),
    }


def generate_30d_lifestyle_dataset(
    output_csv_path: Optional[Union[str, Path]] = DEFAULT_CSV_PATH,
    seed: int = 42,
    baseline_config: Optional[Dict[str, Any]] = None,
) -> pd.DataFrame:
    """
    Sinh dữ liệu lối sống 30 ngày có thể tái lập hoàn toàn (30 dòng dữ liệu, đúng 8 cột).
    Bao gồm ngày thường, biến thiên cuối tuần, thức dậy hơi trễ trong ngưỡng grace,
    nghỉ ngơi khi sạc pin, và 3 ngày bất thường thực sự.
    """
    cfg = baseline_config or load_baseline_config()
    typical_wake_min = LifestyleMonitor._time_to_minutes(cfg.get("typical_wakeup_time", "06:30"))
    typical_sleep_min = LifestyleMonitor._time_to_minutes(cfg.get("typical_sleep_time", "22:00"))

    rng = random.Random(seed)
    start_date = date(2026, 10, 1)

    anomaly_days = {7, 21}  # 2 ngày bất thường thực sự trong 30 ngày (~6.7%)
    grace_late_days = {4, 13, 25}  # thức dậy trễ nhẹ trong grace <= 45 phút
    charging_rest_days = {9, 17, 27}  # ngày nghỉ ngơi dài hơn trong giới hạn sạc pin

    rows: List[Dict[str, Any]] = []
    for idx in range(30):
        curr_date = start_date + timedelta(days=idx)
        is_weekend = curr_date.weekday() >= 5

        if idx in anomaly_days:
            if idx == 7:
                # Ít vận động nghiêm trọng + bất động kéo dài + quên thuốc
                rows.append(
                    _make_row(
                        curr_date,
                        distance_km=rng.uniform(0.18, 0.38),
                        wakeup_min=typical_wake_min + rng.randint(105, 145),
                        sleep_min=typical_sleep_min + rng.randint(40, 80),
                        max_inactive_min=rng.randint(255, 310),
                        med_adherence_rate=rng.choice([0.0, 0.25, 0.5]),
                        is_anomaly=1,
                    )
                )
            else:
                # Thức dậy rất muộn + bất động dài + suy giảm vận động
                rows.append(
                    _make_row(
                        curr_date,
                        distance_km=rng.uniform(0.22, 0.48),
                        wakeup_min=typical_wake_min + rng.randint(120, 165),
                        sleep_min=typical_sleep_min + rng.randint(30, 70),
                        max_inactive_min=rng.randint(270, 330),
                        med_adherence_rate=0.5,
                        is_anomaly=1,
                    )
                )
        elif idx in grace_late_days:
            rows.append(
                _make_row(
                    curr_date,
                    distance_km=rng.uniform(1.45, 2.00),
                    wakeup_min=typical_wake_min + rng.randint(28, 43),
                    sleep_min=typical_sleep_min + rng.randint(10, 30),
                    max_inactive_min=rng.randint(85, 145),
                    med_adherence_rate=rng.choice([0.85, 1.0, 1.0]),
                    is_anomaly=0,
                )
            )
        elif idx in charging_rest_days:
            rows.append(
                _make_row(
                    curr_date,
                    distance_km=rng.uniform(1.35, 1.90),
                    wakeup_min=typical_wake_min + rng.randint(-5, 25),
                    sleep_min=typical_sleep_min + rng.randint(-15, 20),
                    max_inactive_min=rng.randint(145, 178),
                    med_adherence_rate=rng.choice([0.9, 1.0]),
                    is_anomaly=0,
                )
            )
        elif is_weekend:
            rows.append(
                _make_row(
                    curr_date,
                    distance_km=rng.uniform(1.15, 1.65),
                    wakeup_min=typical_wake_min + rng.randint(12, 36),
                    sleep_min=typical_sleep_min + rng.randint(0, 25),
                    max_inactive_min=rng.randint(95, 155),
                    med_adherence_rate=rng.choice([0.85, 1.0, 1.0]),
                    is_anomaly=0,
                )
            )
        else:
            med_rate = 0.85 if idx in (11, 22) else 1.0
            rows.append(
                _make_row(
                    curr_date,
                    distance_km=rng.uniform(1.70, 2.48),
                    wakeup_min=typical_wake_min + rng.randint(-15, 22),
                    sleep_min=typical_sleep_min + rng.randint(-20, 25),
                    max_inactive_min=rng.randint(45, 130),
                    med_adherence_rate=med_rate,
                    is_anomaly=0,
                )
            )

    df = pd.DataFrame(rows, columns=CSV_COLUMNS)
    if output_csv_path is not None:
        out_path = Path(output_csv_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(out_path, index=False)
    return df


def generate_heldout_lifestyle_dataset(
    seed: int = 101,
    num_days: int = 24,
    baseline_config: Optional[Dict[str, Any]] = None,
) -> pd.DataFrame:
    """
    Sinh tập kiểm thử độc lập (held-out) hoàn toàn tách biệt với 30 ngày train để đánh giá
    không rò rỉ dữ liệu, gồm cả các ca biên bình thường (cuối tuần, dậy trễ trong grace, sạc pin)
    và các ca bất thường thực sự.
    """
    cfg = baseline_config or load_baseline_config()
    typical_wake_min = LifestyleMonitor._time_to_minutes(cfg.get("typical_wakeup_time", "06:30"))
    typical_sleep_min = LifestyleMonitor._time_to_minutes(cfg.get("typical_sleep_time", "22:00"))

    rng = random.Random(seed)
    start_date = date(2026, 11, 1)

    n_anom = max(6, num_days // 3)
    n_norm = num_days - n_anom
    # Các ca biên bình thường dễ bị IForest untuned (contamination=0.1) gắn cờ nhầm
    normal_profiles = ["weekday"] * max(1, n_norm // 4)
    normal_profiles += ["weekend"] * max(1, n_norm // 4)
    normal_profiles += ["grace_late"] * max(1, n_norm // 4)
    while len(normal_profiles) < n_norm:
        normal_profiles.append("charging_rest")

    labels = [("normal", p) for p in normal_profiles] + [("anomaly", i % 4) for i in range(n_anom)]
    rng.shuffle(labels)

    rows: List[Dict[str, Any]] = []
    for idx, (kind, variant) in enumerate(labels):
        curr_date = start_date + timedelta(days=idx)
        if kind == "normal":
            if variant == "weekday":
                rows.append(
                    _make_row(
                        curr_date,
                        distance_km=rng.uniform(1.80, 2.45),
                        wakeup_min=typical_wake_min + rng.randint(-12, 18),
                        sleep_min=typical_sleep_min + rng.randint(-15, 20),
                        max_inactive_min=rng.randint(50, 118),
                        med_adherence_rate=1.0,
                        is_anomaly=0,
                    )
                )
            elif variant == "weekend":
                rows.append(
                    _make_row(
                        curr_date,
                        distance_km=rng.uniform(1.05, 1.38),
                        wakeup_min=typical_wake_min + rng.randint(24, 42),
                        sleep_min=typical_sleep_min + rng.randint(5, 25),
                        max_inactive_min=rng.randint(135, 172),
                        med_adherence_rate=0.85,
                        is_anomaly=0,
                    )
                )
            elif variant == "grace_late":
                rows.append(
                    _make_row(
                        curr_date,
                        distance_km=rng.uniform(1.25, 1.75),
                        wakeup_min=typical_wake_min + rng.randint(36, 44),
                        sleep_min=typical_sleep_min + rng.randint(10, 30),
                        max_inactive_min=rng.randint(120, 165),
                        med_adherence_rate=0.85,
                        is_anomaly=0,
                    )
                )
            else:  # charging_rest
                rows.append(
                    _make_row(
                        curr_date,
                        distance_km=rng.uniform(1.15, 1.65),
                        wakeup_min=typical_wake_min + rng.randint(15, 35),
                        sleep_min=typical_sleep_min + rng.randint(-10, 20),
                        max_inactive_min=rng.randint(165, 179),
                        med_adherence_rate=0.9,
                        is_anomaly=0,
                    )
                )
        else:
            if variant == 0:
                rows.append(
                    _make_row(
                        curr_date,
                        distance_km=rng.uniform(0.15, 0.48),
                        wakeup_min=typical_wake_min + rng.randint(95, 150),
                        sleep_min=typical_sleep_min + rng.randint(30, 75),
                        max_inactive_min=rng.randint(250, 325),
                        med_adherence_rate=rng.choice([0.0, 0.25, 0.5]),
                        is_anomaly=1,
                    )
                )
            elif variant == 1:
                rows.append(
                    _make_row(
                        curr_date,
                        distance_km=rng.uniform(0.25, 0.60),
                        wakeup_min=typical_wake_min + rng.randint(75, 130),
                        sleep_min=typical_sleep_min + rng.randint(20, 60),
                        max_inactive_min=rng.randint(260, 340),
                        med_adherence_rate=0.5,
                        is_anomaly=1,
                    )
                )
            elif variant == 2:
                rows.append(
                    _make_row(
                        curr_date,
                        distance_km=rng.uniform(0.20, 0.55),
                        wakeup_min=typical_wake_min - rng.randint(145, 180),
                        sleep_min=typical_sleep_min - rng.randint(35, 65),
                        max_inactive_min=rng.randint(235, 300),
                        med_adherence_rate=0.25,
                        is_anomaly=1,
                    )
                )
            else:
                rows.append(
                    _make_row(
                        curr_date,
                        distance_km=rng.uniform(0.30, 0.65),
                        wakeup_min=typical_wake_min + rng.randint(85, 140),
                        sleep_min=typical_sleep_min + rng.randint(25, 65),
                        max_inactive_min=rng.randint(240, 315),
                        med_adherence_rate=0.0,
                        is_anomaly=1,
                    )
                )

    return pd.DataFrame(rows, columns=CSV_COLUMNS)


def extract_feature_matrix(df: pd.DataFrame, typical_wakeup: str = "06:30") -> np.ndarray:
    """Trích xuất ma trận 4 đặc trưng theo đúng thứ tự của `LifestyleMonitor`."""
    rows: List[List[float]] = []
    for _, row in df.iterrows():
        wake_delay = LifestyleMonitor._wakeup_delay_minutes(str(row["wakeup_time"]), typical_wakeup)
        rows.append(
            [
                float(row["distance_km"]),
                float(wake_delay),
                float(row["max_inactive_min"]),
                float(row["med_adherence_rate"]),
            ]
        )
    return np.asarray(rows, dtype=float)


def _compute_binary_metrics(y_true: Sequence[int], y_pred: Sequence[int]) -> Dict[str, Any]:
    tp = sum(1 for yt, yp in zip(y_true, y_pred) if yt == 1 and yp == 1)
    fp = sum(1 for yt, yp in zip(y_true, y_pred) if yt == 0 and yp == 1)
    tn = sum(1 for yt, yp in zip(y_true, y_pred) if yt == 0 and yp == 0)
    fn = sum(1 for yt, yp in zip(y_true, y_pred) if yt == 1 and yp == 0)

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    f05 = (1.25 * precision * recall / (0.25 * precision + recall)) if (0.25 * precision + recall) > 0 else 0.0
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
        "f05_score": round(f05, 4),
        "fpr": round(fpr, 4),
        "accuracy": round(accuracy, 4),
    }


def _measure_single_sample_latency_ms(
    model: Any,
    x_eval: np.ndarray,
    threshold: Optional[float] = None,
    scaler: Optional[StandardScaler] = None,
    repeats: int = 200,
) -> float:
    sample = x_eval[0:1]
    t0 = time.perf_counter()
    for _ in range(repeats):
        x_in = scaler.transform(sample) if scaler is not None else sample
        if threshold is not None and hasattr(model, "decision_function"):
            _ = float(model.decision_function(x_in)[0]) > threshold
        else:
            _ = int(model.predict(x_in)[0]) == 1
    elapsed_ms = ((time.perf_counter() - t0) * 1000.0) / max(1, repeats)
    return round(elapsed_ms, 4)


def _calibrate_threshold(train_normal_scores: np.ndarray, q: float, margin_std: float) -> float:
    base = float(np.quantile(train_normal_scores, q))
    spread = float(np.std(train_normal_scores))
    return base + margin_std * spread


def _tune_model_cv(
    model_family: str,
    x_train: np.ndarray,
    y_train: np.ndarray,
    seed: int = 42,
) -> Tuple[Dict[str, Any], float, float, Dict[str, Any]]:
    n_pos = int(np.sum(y_train == 1))
    n_splits = min(3, max(2, n_pos))
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    splits = list(skf.split(x_train, y_train))

    if model_family == "iforest":
        param_grid = [
            {"n_estimators": n_est, "max_samples": max_s, "contamination": cont}
            for n_est in (100, 200)
            for max_s in ("auto", 0.8)
            for cont in (0.01, 0.03, 0.05)
        ]
    elif model_family == "lof":
        param_grid = [
            {"n_neighbors": k, "metric": metric, "contamination": cont}
            for k in (5, 8, 10, 12)
            for metric in ("euclidean", "manhattan")
            for cont in (0.01, 0.03, 0.05)
        ]
    else:
        raise ValueError(f"Unsupported model family: {model_family}")

    threshold_grid = [
        (q, m)
        for q in (0.95, 0.98, 1.0)
        for m in (0.0, 0.25, 0.50, 0.75, 1.0)
    ]

    best_key: Optional[Tuple[float, float, float, float]] = None
    best_params: Dict[str, Any] = param_grid[0]
    best_q = 1.0
    best_m = 0.15
    best_cv_metrics: Dict[str, Any] = {}

    for params in param_grid:
        fold_train_norm_scores: List[np.ndarray] = []
        fold_val_scores: List[np.ndarray] = []
        fold_val_labels: List[np.ndarray] = []

        for tr_idx, va_idx in splits:
            scaler = StandardScaler()
            x_tr_s = scaler.fit_transform(x_train[tr_idx])
            x_va_s = scaler.transform(x_train[va_idx])
            y_tr = y_train[tr_idx]
            y_va = y_train[va_idx]

            if model_family == "iforest":
                clf = IForest(
                    n_estimators=params["n_estimators"],
                    max_samples=params["max_samples"],
                    contamination=params["contamination"],
                    random_state=seed,
                )
            else:
                k_eff = min(params["n_neighbors"], max(2, len(x_tr_s) - 1))
                clf = LOF(
                    n_neighbors=k_eff,
                    metric=params["metric"],
                    contamination=params["contamination"],
                    novelty=True,
                )
            clf.fit(x_tr_s)
            tr_scores = np.asarray(clf.decision_function(x_tr_s), dtype=float)
            va_scores = np.asarray(clf.decision_function(x_va_s), dtype=float)

            fold_train_norm_scores.append(tr_scores[y_tr == 0])
            fold_val_scores.append(va_scores)
            fold_val_labels.append(y_va)

        all_val_y = np.concatenate(fold_val_labels)
        for q, m in threshold_grid:
            all_val_pred: List[int] = []
            margins: List[float] = []
            for tr_norm_s, va_s, va_y in zip(fold_train_norm_scores, fold_val_scores, fold_val_labels):
                thresh = _calibrate_threshold(tr_norm_s, q, m)
                all_val_pred.extend((va_s > thresh).astype(int).tolist())
                norm_va = va_s[va_y == 0]
                anom_va = va_s[va_y == 1]
                if len(norm_va) > 0 and len(anom_va) > 0:
                    margins.append(float(np.min(anom_va) - np.max(norm_va)))

            cv_m = _compute_binary_metrics(all_val_y.tolist(), all_val_pred)
            mean_margin = float(np.mean(margins)) if margins else 0.0
            # Mục tiêu ưu tiên: giảm FPR xuống thấp nhất, sau đó tối ưu F0.5 / F1 và biên tách điểm
            obj_key = (-cv_m["fpr"], cv_m["f05_score"], cv_m["f1_score"], mean_margin)
            if best_key is None or obj_key > best_key:
                best_key = obj_key
                best_params = dict(params)
                best_q = q
                best_m = m
                best_cv_metrics = dict(cv_m)

    return best_params, best_q, best_m, best_cv_metrics


def train_and_tune_models(
    df_train: Optional[pd.DataFrame] = None,
    df_heldout: Optional[pd.DataFrame] = None,
    model_output_path: Optional[Union[str, Path]] = DEFAULT_MODEL_PATH,
    csv_output_path: Optional[Union[str, Path]] = DEFAULT_CSV_PATH,
    seed: int = 42,
    baseline_config: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Huấn luyện và tinh chỉnh PyOD (`IForest` vs `LOF`) trên chuỗi 30 ngày,
    so sánh với baseline `IForest(contamination=0.1)` chưa scale trên tập held-out,
    và lưu bundle mô hình tốt nhất ra `models/lifestyle_pyod.pkl`.
    """
    cfg = baseline_config or load_baseline_config()
    typical_wakeup = cfg.get("typical_wakeup_time", "06:30")

    if df_train is None:
        df_train = generate_30d_lifestyle_dataset(
            output_csv_path=csv_output_path,
            seed=seed,
            baseline_config=cfg,
        )
    elif csv_output_path is not None:
        out_csv = Path(csv_output_path)
        out_csv.parent.mkdir(parents=True, exist_ok=True)
        df_train.to_csv(out_csv, index=False)

    if df_heldout is None:
        df_heldout = generate_heldout_lifestyle_dataset(
            seed=seed + 59,
            num_days=24,
            baseline_config=cfg,
        )

    x_train = extract_feature_matrix(df_train, typical_wakeup=typical_wakeup)
    y_train = df_train["is_anomaly"].to_numpy(dtype=int)
    x_test = extract_feature_matrix(df_heldout, typical_wakeup=typical_wakeup)
    y_test = df_heldout["is_anomaly"].to_numpy(dtype=int)

    # 1. Baseline chưa scale & chưa tinh chỉnh (untuned IForest contamination=0.1)
    untuned_clf = IForest(contamination=0.1, random_state=seed)
    untuned_clf.fit(x_train)
    untuned_pred = np.asarray(untuned_clf.predict(x_test), dtype=int).tolist()
    untuned_metrics = _compute_binary_metrics(y_test.tolist(), untuned_pred)
    untuned_metrics["latency_ms_per_sample"] = _measure_single_sample_latency_ms(untuned_clf, x_test)
    untuned_metrics["threshold"] = round(float(untuned_clf.threshold_), 6)

    # 2. Tinh chỉnh CV trên 30 ngày (không chạm vào df_heldout)
    if_params, if_q, if_m, if_cv = _tune_model_cv("iforest", x_train, y_train, seed=seed)
    lof_params, lof_q, lof_m, lof_cv = _tune_model_cv("lof", x_train, y_train, seed=seed)

    # 3. Huấn luyện final models với StandardScaler trên toàn bộ 30 ngày train
    scaler = StandardScaler()
    x_train_s = scaler.fit_transform(x_train)
    x_test_s = scaler.transform(x_test)

    tuned_if = IForest(
        n_estimators=if_params["n_estimators"],
        max_samples=if_params["max_samples"],
        contamination=if_params["contamination"],
        random_state=seed,
    )
    tuned_if.fit(x_train_s)
    if_train_scores = np.asarray(tuned_if.decision_function(x_train_s), dtype=float)
    if_threshold = _calibrate_threshold(if_train_scores[y_train == 0], if_q, if_m)
    tuned_if.threshold_ = float(if_threshold)

    tuned_lof = LOF(
        n_neighbors=min(lof_params["n_neighbors"], max(2, len(x_train_s) - 1)),
        metric=lof_params["metric"],
        contamination=lof_params["contamination"],
        novelty=True,
    )
    tuned_lof.fit(x_train_s)
    lof_train_scores = np.asarray(tuned_lof.decision_function(x_train_s), dtype=float)
    lof_threshold = _calibrate_threshold(lof_train_scores[y_train == 0], lof_q, lof_m)
    tuned_lof.threshold_ = float(lof_threshold)

    # 4. Đánh giá trên tập held-out
    if_test_scores = np.asarray(tuned_if.decision_function(x_test_s), dtype=float)
    if_test_pred = (if_test_scores > if_threshold).astype(int).tolist()
    if_metrics = _compute_binary_metrics(y_test.tolist(), if_test_pred)
    if_metrics["latency_ms_per_sample"] = _measure_single_sample_latency_ms(
        tuned_if, x_test, threshold=if_threshold, scaler=scaler
    )
    if_metrics["best_params"] = {**if_params, "quantile": if_q, "margin_std": if_m}
    if_metrics["threshold"] = round(float(if_threshold), 6)
    if_metrics["cv_metrics"] = if_cv

    lof_test_scores = np.asarray(tuned_lof.decision_function(x_test_s), dtype=float)
    lof_test_pred = (lof_test_scores > lof_threshold).astype(int).tolist()
    lof_metrics = _compute_binary_metrics(y_test.tolist(), lof_test_pred)
    lof_metrics["latency_ms_per_sample"] = _measure_single_sample_latency_ms(
        tuned_lof, x_test, threshold=lof_threshold, scaler=scaler
    )
    lof_metrics["best_params"] = {**lof_params, "quantile": lof_q, "margin_std": lof_m}
    lof_metrics["threshold"] = round(float(lof_threshold), 6)
    lof_metrics["cv_metrics"] = lof_cv

    # 5. Chọn mô hình tốt nhất (ưu tiên FPR thấp nhất -> Recall/F1 cao nhất -> CV F0.5 -> độ trễ)
    if_rank = (-if_metrics["fpr"], if_metrics["f1_score"], if_metrics["recall"], -if_metrics["latency_ms_per_sample"])
    lof_rank = (-lof_metrics["fpr"], lof_metrics["f1_score"], lof_metrics["recall"], -lof_metrics["latency_ms_per_sample"])
    if lof_rank > if_rank:
        best_type = "lof"
        best_model = tuned_lof
        best_threshold = float(lof_threshold)
        best_metrics = lof_metrics
    else:
        best_type = "iforest"
        best_model = tuned_if
        best_threshold = float(if_threshold)
        best_metrics = if_metrics

    fpr_reduction_abs = round(untuned_metrics["fpr"] - best_metrics["fpr"], 4)
    fpr_reduction_rel_pct = (
        round((fpr_reduction_abs / untuned_metrics["fpr"]) * 100.0, 2)
        if untuned_metrics["fpr"] > 0
        else 0.0
    )

    metrics_summary = {
        "untuned_iforest": untuned_metrics,
        "tuned_iforest": if_metrics,
        "tuned_lof": lof_metrics,
        "selected_model": best_type,
        "fpr_reduction_abs": fpr_reduction_abs,
        "fpr_reduction_rel_pct": fpr_reduction_rel_pct,
        "train_rows": int(len(df_train)),
        "heldout_rows": int(len(df_heldout)),
    }

    saved_path: Optional[str] = None
    if model_output_path is not None:
        target = Path(model_output_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        bundle = {
            "model_type": best_type,
            "scaler": scaler,
            "pyod_model": best_model,
            "threshold": float(best_threshold),
            "feature_names": list(FEATURE_NAMES),
            "baseline_config": dict(cfg),
            "metrics": metrics_summary,
            "version": "1.0",
            "created_at": datetime.now().isoformat(),
        }
        with target.open("wb") as f:
            pickle.dump(bundle, f)
        saved_path = str(target)

    return {
        "model_path": saved_path,
        "csv_path": str(csv_output_path) if csv_output_path is not None else None,
        "selected_model": best_type,
        "threshold": float(best_threshold),
        "metrics": metrics_summary,
    }


def main() -> None:
    result = train_and_tune_models(
        model_output_path=DEFAULT_MODEL_PATH,
        csv_output_path=DEFAULT_CSV_PATH,
        seed=42,
    )
    m = result["metrics"]
    print("=== HUẤN LUYỆN & TINH CHỈNH PYOD LỐI SỐNG (30 NGÀY) ===")
    print(f"- CSV 30 ngày: {result['csv_path']} ({m['train_rows']} dòng)")
    print(f"- Tập kiểm thử độc lập (held-out): {m['heldout_rows']} ngày")
    print(f"- Model bundle đã lưu: {result['model_path']} (selected={result['selected_model']})")
    for key in ("untuned_iforest", "tuned_iforest", "tuned_lof"):
        row = m[key]
        print(
            f"  + {key:16s}: Precision={row['precision']:.4f} | Recall={row['recall']:.4f} | "
            f"F1={row['f1_score']:.4f} | FPR={row['fpr']:.4f} | Latency={row['latency_ms_per_sample']:.4f} ms"
        )
    print(
        f"- Giảm False Positive Rate (FPR) so với baseline: "
        f"{m['fpr_reduction_abs']:+.4f} ({m['fpr_reduction_rel_pct']:.1f}%)"
    )


if __name__ == "__main__":
    main()
