"""
Tạo dữ liệu lối sống 30 ngày (+ tập kiểm thử độc lập held-out), huấn luyện & tinh chỉnh
PyOD (IForest vs LOF + StandardScaler + hiệu chỉnh ngưỡng giảm False Positive),
và lưu bundle mô hình tối ưu ra `models/lifestyle_pyod.pkl`.

Chạy độc lập:
    python code/lifestyle_tracker/train_lifestyle_pyod.py
"""

import argparse
from datetime import date, datetime, timedelta
import json
import math
from pathlib import Path
import pickle
import random
import re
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
_HHMM_RE = re.compile(r"^(?:[01]\d|2[0-3]):[0-5]\d$")


def validate_lifestyle_dataframe(df: pd.DataFrame, source_name: str = "csv") -> pd.DataFrame:
    """Kiểm tra schema 8 cột, tối thiểu 7 dòng, định dạng ngày/giờ và miền giá trị hợp lệ."""
    if not isinstance(df, pd.DataFrame):
        raise ValueError(f"{source_name}: dữ liệu phải là pandas.DataFrame.")

    missing_cols = [col for col in CSV_COLUMNS if col not in df.columns]
    if missing_cols:
        raise ValueError(f"{source_name}: thiếu cột bắt buộc {missing_cols}. Cần có {CSV_COLUMNS}.")

    if len(df) < 7:
        raise ValueError(f"{source_name}: cần tối thiểu 7 dòng dữ liệu (hiện có {len(df)}).")

    errors: List[str] = []
    cleaned = df.copy()
    anom_values: List[int] = []

    for idx, row in cleaned.iterrows():
        line_no = int(idx) + 2 if isinstance(idx, (int, np.integer)) else str(idx)

        raw_date = row["date"]
        if pd.isna(raw_date) or not str(raw_date).strip():
            errors.append(f"{source_name}:{line_no}:date bị rỗng")
        else:
            try:
                date.fromisoformat(str(raw_date).strip())
            except Exception:
                errors.append(f"{source_name}:{line_no}:date không hợp lệ '{raw_date}' (cần YYYY-MM-DD)")

        for time_col in ("wakeup_time", "sleep_time"):
            t_raw = row[time_col]
            t_str = "" if pd.isna(t_raw) else str(t_raw).strip()
            if not _HHMM_RE.match(t_str):
                errors.append(f"{source_name}:{line_no}:{time_col} không hợp lệ '{t_raw}' (cần HH:MM 00:00-23:59)")

        try:
            dist = float(row["distance_km"])
            if not math.isfinite(dist) or dist < 0.0:
                errors.append(f"{source_name}:{line_no}:distance_km phải >= 0 ({row['distance_km']})")
        except Exception:
            errors.append(f"{source_name}:{line_no}:distance_km không phải số ({row['distance_km']})")

        try:
            steps_f = float(row["steps"])
            if not math.isfinite(steps_f) or not steps_f.is_integer() or steps_f < 0:
                errors.append(f"{source_name}:{line_no}:steps phải là số nguyên >= 0 ({row['steps']})")
        except Exception:
            errors.append(f"{source_name}:{line_no}:steps không phải số nguyên ({row['steps']})")

        try:
            inact = float(row["max_inactive_min"])
            if not math.isfinite(inact) or inact < 0.0 or inact > 1440.0:
                errors.append(f"{source_name}:{line_no}:max_inactive_min phải trong [0, 1440] ({row['max_inactive_min']})")
        except Exception:
            errors.append(f"{source_name}:{line_no}:max_inactive_min không phải số ({row['max_inactive_min']})")

        try:
            med = float(row["med_adherence_rate"])
            if not math.isfinite(med) or med < 0.0 or med > 1.0:
                errors.append(f"{source_name}:{line_no}:med_adherence_rate phải trong [0.0, 1.0] ({row['med_adherence_rate']})")
        except Exception:
            errors.append(f"{source_name}:{line_no}:med_adherence_rate không phải số ({row['med_adherence_rate']})")

        try:
            anom_f = float(row["is_anomaly"])
            if not math.isfinite(anom_f) or not anom_f.is_integer() or int(anom_f) not in (0, 1):
                errors.append(f"{source_name}:{line_no}:is_anomaly phải là 0 hoặc 1 ({row['is_anomaly']})")
                anom_values.append(0)
            else:
                anom_values.append(int(anom_f))
        except Exception:
            errors.append(f"{source_name}:{line_no}:is_anomaly không hợp lệ ({row['is_anomaly']})")
            anom_values.append(0)

    if errors:
        preview = "; ".join(errors[:8])
        more = f" (và {len(errors) - 8} lỗi khác)" if len(errors) > 8 else ""
        raise ValueError(f"Dữ liệu lối sống không hợp lệ: {preview}{more}")

    cleaned["is_anomaly"] = anom_values
    for col in ("distance_km", "steps", "max_inactive_min", "med_adherence_rate"):
        cleaned[col] = pd.to_numeric(cleaned[col], errors="raise")
    cleaned["wakeup_time"] = cleaned["wakeup_time"].astype(str).str.strip()
    cleaned["sleep_time"] = cleaned["sleep_time"].astype(str).str.strip()
    cleaned["date"] = cleaned["date"].astype(str).str.strip()
    return cleaned


def load_and_validate_lifestyle_csv(csv_path: Union[str, Path]) -> pd.DataFrame:
    """Đọc và xác thực file CSV lối sống mà không bao giờ ghi đè file gốc."""
    path = Path(csv_path)
    if not path.exists() or not path.is_file():
        raise FileNotFoundError(f"Không tìm thấy file CSV lối sống: {path}")
    if path.stat().st_size <= 0:
        raise ValueError(f"File CSV lối sống bị rỗng: {path}")
    df = pd.read_csv(path, dtype={"date": str, "wakeup_time": str, "sleep_time": str})
    return validate_lifestyle_dataframe(df, source_name=str(path))


def load_baseline_config(profile_path: Optional[Union[str, Path]] = None) -> Dict[str, Any]:
    target = Path(profile_path) if profile_path else DEFAULT_PROFILE_PATH
    if target.exists():
        try:
            data = json.loads(target.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError, UnicodeDecodeError):
            data = None
        if isinstance(data, dict) and isinstance(data.get("lifestyle_baseline"), dict):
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
    nghỉ ngơi khi sạc pin, và 2 ngày bất thường thực sự.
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
    if len(train_normal_scores) == 0:
        return 0.0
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
    n_neg = int(np.sum(y_train == 0))
    if n_pos < 2 or n_neg < 2:
        raise ValueError(
            f"StratifiedKFold requires >=2 normal and >=2 anomaly rows (got normal={n_neg}, anomaly={n_pos})"
        )
    n_splits = min(3, n_pos, n_neg)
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
                k_eff = max(1, min(params["n_neighbors"], len(x_tr_s) - 1))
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
    use_synthetic_heldout: Optional[bool] = None,
    allow_csv_overwrite: bool = False,
) -> Dict[str, Any]:
    """
    Huấn luyện và tinh chỉnh PyOD (`IForest` vs `LOF`) trên chuỗi lối sống,
    hỗ trợ cả chế độ có supervised CV + held-out lẫn unsupervised khi ít/không có nhãn bất thường,
    và lưu bundle mô hình tối ưu ra `models/lifestyle_pyod.pkl`.
    """
    cfg = baseline_config or load_baseline_config()
    typical_wakeup = cfg.get("typical_wakeup_time", "06:30")
    df_train_was_none = df_train is None

    if df_train is None:
        df_train = generate_30d_lifestyle_dataset(
            output_csv_path=csv_output_path,
            seed=seed,
            baseline_config=cfg,
        )
    else:
        df_train = validate_lifestyle_dataframe(df_train, source_name="df_train")
        if csv_output_path is not None and allow_csv_overwrite:
            out_csv = Path(csv_output_path)
            out_csv.parent.mkdir(parents=True, exist_ok=True)
            df_train.to_csv(out_csv, index=False)

    if df_heldout is not None:
        df_heldout = validate_lifestyle_dataframe(df_heldout, source_name="df_heldout")
        has_heldout = True
    elif use_synthetic_heldout is True or (use_synthetic_heldout is None and df_train_was_none):
        df_heldout = generate_heldout_lifestyle_dataset(
            seed=seed + 59,
            num_days=24,
            baseline_config=cfg,
        )
        has_heldout = True
    else:
        has_heldout = False

    x_train = extract_feature_matrix(df_train, typical_wakeup=typical_wakeup)
    y_train = df_train["is_anomaly"].to_numpy(dtype=int)
    n_pos = int(np.sum(y_train == 1))
    n_neg = int(np.sum(y_train == 0))
    has_supervised_cv = (n_pos >= 2 and n_neg >= 2)

    if has_heldout and df_heldout is not None:
        x_eval = extract_feature_matrix(df_heldout, typical_wakeup=typical_wakeup)
        y_eval = df_heldout["is_anomaly"].to_numpy(dtype=int)
        heldout_rows = int(len(df_heldout))
    else:
        x_eval = x_train
        y_eval = y_train
        heldout_rows = 0

    # 1. Baseline chưa scale & chưa tinh chỉnh (untuned IForest contamination=0.1)
    untuned_clf = IForest(contamination=0.1, random_state=seed)
    untuned_clf.fit(x_train)
    untuned_pred = np.asarray(untuned_clf.predict(x_eval), dtype=int).tolist()
    untuned_metrics = _compute_binary_metrics(y_eval.tolist(), untuned_pred)
    untuned_metrics["latency_ms_per_sample"] = _measure_single_sample_latency_ms(untuned_clf, x_eval)
    untuned_metrics["threshold"] = round(float(untuned_clf.threshold_), 6)
    untuned_metrics["flagged_count"] = int(sum(untuned_pred))
    untuned_metrics["flagged_rate"] = round(float(sum(untuned_pred)) / max(1, len(untuned_pred)), 4)

    # 2. Tinh chỉnh CV hoặc fallback unsupervised nếu < 2 mẫu cho mỗi lớp
    cv_skipped_reason: Optional[str] = None
    if has_supervised_cv:
        if_params, if_q, if_m, if_cv = _tune_model_cv("iforest", x_train, y_train, seed=seed)
        lof_params, lof_q, lof_m, lof_cv = _tune_model_cv("lof", x_train, y_train, seed=seed)
    else:
        cv_skipped_reason = (
            f"Skipped StratifiedKFold CV (requires >=2 normal and >=2 anomaly rows; "
            f"got normal={n_neg}, anomaly={n_pos})"
        )
        if_params = {"n_estimators": 150, "max_samples": "auto", "contamination": 0.05}
        if_q, if_m = 0.98, 0.0
        if_cv = {}
        lof_params = {"n_neighbors": max(1, min(10, len(x_train) - 1)), "metric": "euclidean", "contamination": 0.05}
        lof_q, lof_m = 0.98, 0.0
        lof_cv = {}

    # 3. Huấn luyện final models với StandardScaler trên toàn bộ dữ liệu train
    scaler = StandardScaler()
    x_train_s = scaler.fit_transform(x_train)
    x_eval_s = scaler.transform(x_eval)

    tuned_if = IForest(
        n_estimators=if_params["n_estimators"],
        max_samples=if_params["max_samples"],
        contamination=if_params["contamination"],
        random_state=seed,
    )
    tuned_if.fit(x_train_s)
    if_train_scores = np.asarray(tuned_if.decision_function(x_train_s), dtype=float)
    if n_neg >= 2:
        if_threshold = _calibrate_threshold(if_train_scores[y_train == 0], if_q, if_m)
    else:
        if_threshold = float(tuned_if.threshold_)
    tuned_if.threshold_ = float(if_threshold)

    tuned_lof = LOF(
        n_neighbors=max(1, min(lof_params["n_neighbors"], len(x_train_s) - 1)),
        metric=lof_params["metric"],
        contamination=lof_params["contamination"],
        novelty=True,
    )
    tuned_lof.fit(x_train_s)
    lof_train_scores = np.asarray(tuned_lof.decision_function(x_train_s), dtype=float)
    if n_neg >= 2:
        lof_threshold = _calibrate_threshold(lof_train_scores[y_train == 0], lof_q, lof_m)
    else:
        lof_threshold = float(tuned_lof.threshold_)
    tuned_lof.threshold_ = float(lof_threshold)

    # 4. Đánh giá (held-out nếu có; nếu không, dùng CV hoặc unsupervised stats trên train)
    if_eval_scores = np.asarray(tuned_if.decision_function(x_eval_s), dtype=float)
    if_eval_pred = (if_eval_scores > if_threshold).astype(int).tolist()
    if_metrics = _compute_binary_metrics(y_eval.tolist(), if_eval_pred)
    if_metrics["latency_ms_per_sample"] = _measure_single_sample_latency_ms(
        tuned_if, x_eval, threshold=if_threshold, scaler=scaler
    )
    if_metrics["best_params"] = {**if_params, "quantile": if_q, "margin_std": if_m}
    if_metrics["threshold"] = round(float(if_threshold), 6)
    if_metrics["cv_metrics"] = if_cv if has_supervised_cv else None
    if_metrics["train_flagged_count"] = int(np.sum(if_train_scores > if_threshold))
    if_metrics["train_flagged_rate"] = round(float(if_metrics["train_flagged_count"]) / max(1, len(x_train)), 4)

    lof_eval_scores = np.asarray(tuned_lof.decision_function(x_eval_s), dtype=float)
    lof_eval_pred = (lof_eval_scores > lof_threshold).astype(int).tolist()
    lof_metrics = _compute_binary_metrics(y_eval.tolist(), lof_eval_pred)
    lof_metrics["latency_ms_per_sample"] = _measure_single_sample_latency_ms(
        tuned_lof, x_eval, threshold=lof_threshold, scaler=scaler
    )
    lof_metrics["best_params"] = {**lof_params, "quantile": lof_q, "margin_std": lof_m}
    lof_metrics["threshold"] = round(float(lof_threshold), 6)
    lof_metrics["cv_metrics"] = lof_cv if has_supervised_cv else None
    lof_metrics["train_flagged_count"] = int(np.sum(lof_train_scores > lof_threshold))
    lof_metrics["train_flagged_rate"] = round(float(lof_metrics["train_flagged_count"]) / max(1, len(x_train)), 4)

    # 5. Chọn mô hình tốt nhất
    if has_heldout:
        evaluation_mode = "heldout" if has_supervised_cv else "unsupervised_heldout"
        if_rank = (-if_metrics["fpr"], if_metrics["f1_score"], if_metrics["recall"], -if_metrics["latency_ms_per_sample"])
        lof_rank = (-lof_metrics["fpr"], lof_metrics["f1_score"], lof_metrics["recall"], -lof_metrics["latency_ms_per_sample"])
        select_lof = lof_rank > if_rank
    elif has_supervised_cv:
        evaluation_mode = "cv_only"
        # Ghi đè các chỉ số báo cáo bằng CV metrics để phản ánh đúng tổng quát hóa khi chưa có held-out
        for m_dict, cv_dict in ((if_metrics, if_cv), (lof_metrics, lof_cv)):
            for k in ("tp", "fp", "tn", "fn", "precision", "recall", "f1_score", "f05_score", "fpr", "accuracy"):
                m_dict[k] = cv_dict[k]
        if_rank = (-if_cv["fpr"], if_cv["f05_score"], if_cv["f1_score"], -if_metrics["latency_ms_per_sample"])
        lof_rank = (-lof_cv["fpr"], lof_cv["f05_score"], lof_cv["f1_score"], -lof_metrics["latency_ms_per_sample"])
        select_lof = lof_rank > if_rank
    else:
        evaluation_mode = "unsupervised_no_heldout"
        select_lof = False

    if select_lof:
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

    metrics_summary: Dict[str, Any] = {
        "untuned_iforest": untuned_metrics,
        "tuned_iforest": if_metrics,
        "tuned_lof": lof_metrics,
        "selected_model": best_type,
        "evaluation_mode": evaluation_mode,
        "fpr_reduction_abs": fpr_reduction_abs,
        "fpr_reduction_rel_pct": fpr_reduction_rel_pct,
        "train_rows": int(len(df_train)),
        "train_normal_rows": n_neg,
        "train_anomaly_rows": n_pos,
        "heldout_rows": heldout_rows,
    }
    if cv_skipped_reason is not None:
        metrics_summary["cv_skipped_reason"] = cv_skipped_reason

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


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Kiểm tra dữ liệu CSV lối sống và huấn luyện/tinh chỉnh mô hình PyOD (IForest/LOF)."
    )
    parser.add_argument("--csv-path", type=Path, default=DEFAULT_CSV_PATH, help="File CSV lối sống đầu vào.")
    parser.add_argument("--heldout-csv", type=Path, default=None, help="File CSV held-out tùy chọn để đánh giá.")
    parser.add_argument(
        "--output-model",
        "--model-path",
        dest="output_model",
        type=Path,
        default=DEFAULT_MODEL_PATH,
        help="Đường dẫn lưu bundle .pkl",
    )
    parser.add_argument("--profile", type=Path, default=DEFAULT_PROFILE_PATH, help="File cấu hình hồ sơ y tế.")
    parser.add_argument("--validate-only", action="store_true", help="Chỉ kiểm tra schema & đặc trưng CSV rồi thoát.")
    parser.add_argument(
        "--regenerate-synthetic",
        "--regenerate",
        dest="regenerate_synthetic",
        action="store_true",
        help="Sinh lại CSV lối sống 30 ngày giả lập vào --csv-path.",
    )
    parser.add_argument("--seed", type=int, default=42, help="Seed ngẫu nhiên.")
    args = parser.parse_args(list(argv) if argv is not None else None)

    profile_path = Path(args.profile)
    if profile_path != DEFAULT_PROFILE_PATH and not profile_path.exists():
        print(f"[ERR] Không tìm thấy file profile: {profile_path}", file=sys.stderr)
        return 1
    cfg = load_baseline_config(profile_path)
    typical_wakeup = cfg.get("typical_wakeup_time", "06:30")

    if args.validate_only:
        try:
            df_train = load_and_validate_lifestyle_csv(args.csv_path)
            _ = extract_feature_matrix(df_train, typical_wakeup=typical_wakeup)
            n_anom = int((df_train["is_anomaly"] == 1).sum())
            n_norm = int((df_train["is_anomaly"] == 0).sum())
            print(
                f"[VALIDATE LIFESTYLE] csv={args.csv_path} valid=True rows={len(df_train)} "
                f"normal={n_norm} anomaly={n_anom}"
            )
            if args.heldout_csv is not None:
                df_h = load_and_validate_lifestyle_csv(args.heldout_csv)
                _ = extract_feature_matrix(df_h, typical_wakeup=typical_wakeup)
                print(
                    f"[VALIDATE HELDOUT] csv={args.heldout_csv} valid=True rows={len(df_h)} "
                    f"anomaly={int((df_h['is_anomaly'] == 1).sum())}"
                )
            return 0
        except Exception as exc:
            print(f"[ERR] Kiểm tra CSV lối sống thất bại: {exc}", file=sys.stderr)
            return 1

    try:
        df_heldout: Optional[pd.DataFrame] = None
        if args.heldout_csv is not None:
            df_heldout = load_and_validate_lifestyle_csv(args.heldout_csv)

        csv_path = Path(args.csv_path)
        if args.regenerate_synthetic:
            df_train = generate_30d_lifestyle_dataset(
                output_csv_path=csv_path,
                seed=args.seed,
                baseline_config=cfg,
            )
            use_synth_heldout = df_heldout is None
        elif csv_path.exists():
            df_train = load_and_validate_lifestyle_csv(csv_path)
            use_synth_heldout = False
        elif csv_path.resolve() == DEFAULT_CSV_PATH.resolve():
            df_train = generate_30d_lifestyle_dataset(
                output_csv_path=csv_path,
                seed=args.seed,
                baseline_config=cfg,
            )
            use_synth_heldout = df_heldout is None
        else:
            raise FileNotFoundError(
                f"Không tìm thấy CSV lối sống '{csv_path}'. "
                "Hãy đặt file CSV đúng chuẩn hoặc truyền --regenerate-synthetic."
            )

        result = train_and_tune_models(
            df_train=df_train,
            df_heldout=df_heldout,
            model_output_path=args.output_model,
            csv_output_path=None,
            seed=args.seed,
            baseline_config=cfg,
            use_synthetic_heldout=use_synth_heldout,
            allow_csv_overwrite=False,
        )
        result["csv_path"] = str(csv_path)
    except Exception as exc:
        print(f"[ERR] Huấn luyện PyOD lối sống thất bại: {exc}", file=sys.stderr)
        return 1

    m = result["metrics"]
    print("=== HUẤN LUYỆN & TINH CHỈNH PYOD LỐI SỐNG ===")
    print(f"- CSV đầu vào: {result['csv_path']} ({m['train_rows']} dòng, mode={m['evaluation_mode']})")
    print(f"- Tập kiểm thử độc lập (held-out): {m['heldout_rows']} ngày")
    print(f"- Model bundle đã lưu: {result['model_path']} (selected={result['selected_model']})")
    if "cv_skipped_reason" in m:
        print(f"- Lưu ý CV: {m['cv_skipped_reason']}")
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
    return 0


if __name__ == "__main__":
    sys.exit(main())
