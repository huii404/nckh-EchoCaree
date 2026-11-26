"""Comparative optimization benchmarks (BENCH-15 through BENCH-22) for map_vision, lifestyle_tracker, and voice_io."""

from __future__ import annotations

import io
import math
import re
import sys
import time
import tracemalloc
import unittest
import wave
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from scipy.optimize import least_squares as scipy_least_squares
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
CODE = ROOT / "code"
if str(CODE) not in sys.path:
    sys.path.insert(0, str(CODE))

from lifestyle_tracker import train_lifestyle_pyod as tlp  # noqa: E402
from lifestyle_tracker.activity_monitor import LifestyleMonitor  # noqa: E402
from map_vision.depth_estimator import MetricDepthEstimator, _to_contiguous_rgb_uint8  # noqa: E402
from map_vision.drift_detector import MapDriftDetector, _canonical_label, _is_valid_number, _parse_xy  # noqa: E402
from map_vision.localizer import IndoorLandmarkLocalizer  # noqa: E402
from voice_io.stt_engine import VoiceSTTEngine  # noqa: E402
from voice_io.tts_engine import VoiceTTSEngine  # noqa: E402


# ---------------------------------------------------------------------------
# Helpers & Mock Objects (isolated inside tests/, zero production edits)
# ---------------------------------------------------------------------------


class _FakeTensor1DOr2D:
    def __init__(self, data: np.ndarray) -> None:
        self._data = data

    def tolist(self) -> List[Any]:
        return self._data.tolist()


class _FakeBoxes:
    def __init__(self, xyxy: np.ndarray, conf: np.ndarray, cls_ids: np.ndarray) -> None:
        self.xyxy = _FakeTensor1DOr2D(xyxy)
        self.conf = _FakeTensor1DOr2D(conf)
        self.cls = _FakeTensor1DOr2D(cls_ids)

    def __len__(self) -> int:
        return int(self.xyxy._data.shape[0])


class _FakeYoloResult:
    def __init__(self, boxes: _FakeBoxes, names: Dict[int, str]) -> None:
        self.boxes = boxes
        self.names = names


class _FakeYoloPredictor:
    def __init__(self, boxes: _FakeBoxes, names: Dict[int, str]) -> None:
        self._boxes = boxes
        self.names = names
        self.last_source_shape: Optional[Tuple[int, ...]] = None

    def predict(
        self,
        source: np.ndarray,
        conf: float = 0.35,
        max_det: int = 10,
        agnostic_nms: bool = True,
        verbose: bool = False,
    ) -> List[_FakeYoloResult]:
        _ = (conf, max_det, agnostic_nms, verbose)
        self.last_source_shape = source.shape
        return [_FakeYoloResult(self._boxes, self.names)]


class _FakeDepthModel:
    def __call__(self, **inputs: Any) -> Dict[str, Any]:
        return {"inputs_seen": True, "shape": inputs["pixel_values"].shape}


class _FakeDepthProcessor:
    def __init__(self, predicted_depth: torch.Tensor) -> None:
        self._predicted_depth = predicted_depth

    def __call__(self, **kwargs: Any) -> Dict[str, torch.Tensor]:
        _ = kwargs
        return {"pixel_values": torch.zeros((1, 3, 14, 14), dtype=torch.float32)}

    def post_process_depth_estimation(
        self,
        outputs: Any,
        target_sizes: List[Tuple[int, int]],
    ) -> List[Dict[str, torch.Tensor]]:
        _ = (outputs, target_sizes)
        return [{"predicted_depth": self._predicted_depth}]


class _FastPyodStub:
    """Deterministic lightweight PyOD-compatible model stub for scaler benchmarking."""

    def __init__(self, weights: Sequence[float], threshold: float = 0.5) -> None:
        self._w = np.asarray(weights, dtype=float)
        self.threshold_ = float(threshold)

    def decision_function(self, x: np.ndarray) -> np.ndarray:
        return np.dot(np.asarray(x, dtype=float), self._w)

    def predict(self, x: np.ndarray) -> np.ndarray:
        return (self.decision_function(x) > self.threshold_).astype(int)


# ---------------------------------------------------------------------------
# Optimized Prototypes (BENCH-15 through BENCH-22)
# ---------------------------------------------------------------------------


def _detect_objects_yolo_single_pass(
    detector: MapDriftDetector,
    current_frame: np.ndarray,
    color_space: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """Optimized YOLO detection path avoiding BGR->RGB->BGR double full-frame copy."""
    if current_frame is None or detector.detector is None or detector.max_results <= 0:
        return []

    eff_color_space = (
        color_space
        if (color_space is not None and str(color_space).strip())
        else detector.color_space
    ) or "BGR"
    assume_bgr = str(eff_color_space).strip().upper() == "BGR"

    if (
        assume_bgr
        and isinstance(current_frame, np.ndarray)
        and current_frame.dtype == np.uint8
        and current_frame.ndim == 3
        and current_frame.shape[2] == 3
    ):
        bgr_uint8 = (
            current_frame
            if current_frame.flags["C_CONTIGUOUS"]
            else np.ascontiguousarray(current_frame)
        )
    else:
        rgb_uint8 = _to_contiguous_rgb_uint8(current_frame, assume_bgr=assume_bgr)
        if rgb_uint8 is None:
            return []
        bgr_uint8 = np.ascontiguousarray(rgb_uint8[:, :, ::-1])

    h, w = bgr_uint8.shape[:2]
    if h < 2 or w < 2:
        return []

    results = detector.detector.predict(
        source=bgr_uint8,
        conf=detector.score_threshold,
        max_det=max(1, detector.max_results),
        agnostic_nms=True,
        verbose=False,
    )
    res0 = results[0] if results else None
    boxes = getattr(res0, "boxes", None)
    names = getattr(res0, "names", None) or getattr(detector.detector, "names", {}) or {}
    detections: List[Dict[str, Any]] = []
    if boxes is not None and len(boxes) > 0:
        xyxy_raw = boxes.xyxy.tolist() if hasattr(boxes.xyxy, "tolist") else list(boxes.xyxy)
        conf_raw = boxes.conf.tolist() if hasattr(boxes.conf, "tolist") else list(boxes.conf)
        cls_raw = boxes.cls.tolist() if hasattr(boxes.cls, "tolist") else list(boxes.cls)
        for coords, conf_val, cls_val in zip(xyxy_raw, conf_raw, cls_raw):
            x1 = max(0, min(w, int(round(coords[0]))))
            y1 = max(0, min(h, int(round(coords[1]))))
            x2 = max(x1, min(w, int(round(coords[2]))))
            y2 = max(y1, min(h, int(round(coords[3]))))
            if x2 <= x1 or y2 <= y1:
                continue
            cls_id = int(cls_val)
            if isinstance(names, dict):
                raw_label = str(names.get(cls_id, cls_id))
            elif isinstance(names, (list, tuple)) and 0 <= cls_id < len(names):
                raw_label = str(names[cls_id])
            else:
                raw_label = str(cls_id)
            detections.append(
                detector._build_detection_item(
                    raw_label=raw_label,
                    score=float(conf_val),
                    x1=x1,
                    y1=y1,
                    x2=x2,
                    y2=y2,
                    frame_w=w,
                )
            )
    detections.sort(key=lambda item: item["score"], reverse=True)
    return detections[: detector.max_results]


def _check_drift_cached(
    detector: MapDriftDetector,
    cached_ref_lookup: Dict[str, List[Tuple[float, float]]],
    current_frame: Optional[Any] = None,
    detected_objects: Optional[List[Dict[str, Any]]] = None,
    drift_threshold_m: Optional[float] = 0.5,
    user_position: Optional[Any] = None,
    user_heading_deg: Optional[float] = 0.0,
) -> Dict[str, Any]:
    """Optimized drift check using single-pass BGR detection and cached reference lookup."""
    if current_frame is None and not detected_objects:
        return {
            "has_drift": False,
            "drifted_items": [],
            "drift_details": [],
            "message": "Chưa có khung hình mới, giữ nguyên bản đồ tham chiếu.",
        }

    safe_threshold_m = (
        float(drift_threshold_m)
        if _is_valid_number(drift_threshold_m) and float(drift_threshold_m) > 0.0
        else 0.75
    )
    safe_heading_deg = float(user_heading_deg) if _is_valid_number(user_heading_deg) else 0.0

    objects = (
        detected_objects
        if detected_objects is not None
        else _detect_objects_yolo_single_pass(detector, current_frame)
    )
    user_xy = _parse_xy(user_position)

    drifted_items: List[str] = []
    drift_details: List[Dict[str, Any]] = []

    for obs in objects:
        if not isinstance(obs, dict):
            continue
        raw_label = str(obs.get("label", "đồ vật"))
        canon = _canonical_label(raw_label)

        if "offset_m" in obs and _is_valid_number(obs["offset_m"]):
            offset_val = float(obs["offset_m"])
            if offset_val >= safe_threshold_m:
                drifted_items.append(raw_label)
                drift_details.append(
                    {
                        "label": raw_label,
                        "canonical_label": canon,
                        "offset_m": round(offset_val, 3),
                        "source": "explicit_offset",
                    }
                )
            continue

        if canon in detector.static_labels and canon not in cached_ref_lookup:
            continue

        matches = cached_ref_lookup.get(canon, [])
        if not matches:
            continue

        world_xy = detector._resolve_world_position(obs, user_xy, safe_heading_deg)
        if world_xy is None:
            continue

        best_ref = min(
            matches,
            key=lambda ref_pos: math.hypot(world_xy[0] - ref_pos[0], world_xy[1] - ref_pos[1]),
        )
        offset_val = math.hypot(world_xy[0] - best_ref[0], world_xy[1] - best_ref[1])
        if offset_val >= safe_threshold_m:
            drifted_items.append(raw_label)
            drift_details.append(
                {
                    "label": raw_label,
                    "canonical_label": canon,
                    "expected_position_m": [best_ref[0], best_ref[1]],
                    "observed_position_m": [round(world_xy[0], 3), round(world_xy[1], 3)],
                    "offset_m": round(offset_val, 3),
                    "source": "world_coordinate",
                }
            )

    if drifted_items:
        joined = ", ".join(drifted_items)
        return {
            "has_drift": True,
            "drifted_items": drifted_items,
            "drift_details": drift_details,
            "message": f"Phát hiện xê dịch vị trí: {joined}. Hãy di chuyển chậm lại.",
        }

    return {
        "has_drift": False,
        "drifted_items": [],
        "drift_details": [],
        "message": "Vị trí đồ vật khớp với bản đồ gốc.",
    }


def _estimate_min_distance_strided_partition(
    depth_map: np.ndarray,
    roi_margin: float = 0.2,
    percentile: float = 5.0,
    pinhole_scale: float = 1.0,
) -> float:
    """Strided ROI + np.partition linear-time percentile estimation."""
    if depth_map is None or not isinstance(depth_map, np.ndarray) or depth_map.ndim < 2 or depth_map.size == 0:
        return 0.0
    h, w = depth_map.shape[:2]
    if h <= 0 or w <= 0:
        return 0.0

    margin = max(0.0, min(0.45, float(roi_margin)))
    y1 = int(h * margin)
    y2 = max(y1 + 1, int(h * (1.0 - margin)))
    x1 = int(w * margin)
    x2 = max(x1 + 1, int(w * (1.0 - margin)))

    roi = depth_map[y1:y2:4, x1:x2:4]
    valid = roi[np.isfinite(roi) & (roi >= 0.05)]
    if valid.size == 0:
        full_strided = depth_map[::4, ::4]
        valid = full_strided[np.isfinite(full_strided) & (full_strided > 0.0)]
    if valid.size == 0:
        valid = depth_map[np.isfinite(depth_map) & (depth_map > 0.0)]
    if valid.size == 0:
        return 0.0

    n = valid.size
    if n == 1:
        return float(valid[0]) * float(pinhole_scale)
    pos = (max(0.0, min(100.0, float(percentile))) / 100.0) * (n - 1)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        val = float(np.partition(valid, lo)[lo])
    else:
        part = np.partition(valid, (lo, hi))
        val = float(part[lo] + (pos - lo) * (part[hi] - part[lo]))
    return val * float(pinhole_scale)


def _postprocess_depth_inplace(depth_tensor: torch.Tensor, orig_h: int, orig_w: int) -> np.ndarray:
    """Single-copy float32 conversion + in-place nan_to_num + in-place clip."""
    arr = depth_tensor.detach().cpu().numpy()
    depth_map = np.array(arr, dtype=np.float32, copy=True)
    if depth_map.shape != (orig_h, orig_w):
        if depth_map.size == orig_h * orig_w:
            depth_map = depth_map.reshape((orig_h, orig_w))
        else:
            depth_map = np.resize(depth_map, (orig_h, orig_w)).astype(np.float32, copy=False)
    np.nan_to_num(depth_map, copy=False, nan=0.0, posinf=20.0, neginf=0.0)
    np.clip(depth_map, 0.0, None, out=depth_map)
    return depth_map


def _predict_depth_map_inplace(estimator: MetricDepthEstimator, frame_bgr: np.ndarray, assume_bgr: bool = True) -> np.ndarray:
    """Optimized predict_depth_map using single-copy in-place post-processing."""
    rgb = _to_contiguous_rgb_uint8(frame_bgr, assume_bgr=assume_bgr)
    orig_h, orig_w = rgb.shape[:2]
    rgb_in = estimator._resize_tiny_rgb(rgb, min_side=14)
    proc_kwargs: Dict[str, Any] = {
        "images": rgb_in,
        "return_tensors": "pt",
        "input_data_format": "channels_last",
    }
    if estimator.input_size is not None:
        proc_kwargs["size"] = {
            "height": int(estimator.input_size[0]),
            "width": int(estimator.input_size[1]),
        }
    inputs = estimator.processor(**proc_kwargs)
    inputs = {
        k: (v.to(estimator.device) if hasattr(v, "to") else v)
        for k, v in inputs.items()
    }
    with estimator._torch.inference_mode():
        outputs = estimator.model(**inputs)
        post_processed = estimator.processor.post_process_depth_estimation(
            outputs,
            target_sizes=[(orig_h, orig_w)],
        )
        depth_tensor = post_processed[0]["predicted_depth"]
        return _postprocess_depth_inplace(depth_tensor, orig_h, orig_w)


def _refine_least_squares_vectorized(
    p0: Tuple[float, float],
    anchors: List[Tuple[float, float]],
    dists: List[float],
    weights: List[float],
) -> Tuple[float, float]:
    """Vectorized NumPy residuals + analytic Jacobian for least_squares refinement."""
    anchors_arr = np.asarray(anchors, dtype=np.float64)
    ax = anchors_arr[:, 0]
    ay = anchors_arr[:, 1]
    dists_arr = np.asarray(dists, dtype=np.float64)
    sqrt_w = np.sqrt(np.asarray(weights, dtype=np.float64))

    def _residuals_vec(xy: np.ndarray) -> np.ndarray:
        return sqrt_w * (np.hypot(xy[0] - ax, xy[1] - ay) - dists_arr)

    def _jac_vec(xy: np.ndarray) -> np.ndarray:
        dx = xy[0] - ax
        dy = xy[1] - ay
        r = np.hypot(dx, dy)
        safe_r = np.where(r > 1e-12, r, 1.0)
        jx = np.where(r > 1e-12, sqrt_w * dx / safe_r, 0.0)
        jy = np.where(r > 1e-12, sqrt_w * dy / safe_r, 0.0)
        return np.column_stack((jx, jy))

    res = scipy_least_squares(
        _residuals_vec,
        x0=np.array([p0[0], p0[1]], dtype=np.float64),
        jac=_jac_vec,
        method="trf",
        loss="linear",
    )
    if np.all(np.isfinite(res.x)):
        return (float(res.x[0]), float(res.x[1]))
    return p0


def _extract_feature_matrix_vectorized(df: Any, typical_wakeup: str = "06:30") -> np.ndarray:
    """Vectorized replacement for extract_feature_matrix without df.iterrows()."""
    parts = df["wakeup_time"].astype(str).str.split(":", expand=True)
    mins = (parts[0].astype(int).to_numpy() * 60 + parts[1].astype(int).to_numpy()) % 1440
    typ_min = LifestyleMonitor._time_to_minutes(typical_wakeup)
    diff = mins - typ_min
    diff = np.where(diff > 720, diff - 1440, np.where(diff < -720, diff + 1440, diff))
    return np.column_stack(
        [
            df["distance_km"].to_numpy(dtype=float),
            diff.astype(float),
            df["max_inactive_min"].to_numpy(dtype=float),
            df["med_adherence_rate"].to_numpy(dtype=float),
        ]
    )


def _tune_model_cv_precomputed_scalers(
    model_family: str,
    x_train: np.ndarray,
    y_train: np.ndarray,
    seed: int = 42,
) -> Tuple[Dict[str, Any], float, float, Dict[str, Any]]:
    """Precomputes per-fold StandardScaler transforms once before sweeping param_grid."""
    from pyod.models.iforest import IForest
    from pyod.models.lof import LOF

    n_pos = int(np.sum(y_train == 1))
    n_neg = int(np.sum(y_train == 0))
    n_splits = min(3, n_pos, n_neg)
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    splits = list(skf.split(x_train, y_train))

    scaled_folds: List[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
    for tr_idx, va_idx in splits:
        scaler = StandardScaler()
        x_tr_s = scaler.fit_transform(x_train[tr_idx])
        x_va_s = scaler.transform(x_train[va_idx])
        scaled_folds.append((x_tr_s, x_va_s, y_train[tr_idx], y_train[va_idx]))

    if model_family == "iforest":
        param_grid = [
            {"n_estimators": n_est, "max_samples": max_s, "contamination": cont}
            for n_est in (100, 200)
            for max_s in ("auto", 0.8)
            for cont in (0.01, 0.03, 0.05)
        ]
    else:
        param_grid = [
            {"n_neighbors": k, "metric": metric, "contamination": cont}
            for k in (5, 8, 10, 12)
            for metric in ("euclidean", "manhattan")
            for cont in (0.01, 0.03, 0.05)
        ]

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

        for x_tr_s, x_va_s, y_tr, y_va in scaled_folds:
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
                thresh = tlp._calibrate_threshold(tr_norm_s, q, m)
                all_val_pred.extend((va_s > thresh).astype(int).tolist())
                norm_va = va_s[va_y == 0]
                anom_va = va_s[va_y == 1]
                if len(norm_va) > 0 and len(anom_va) > 0:
                    margins.append(float(np.min(anom_va) - np.max(norm_va)))

            cv_m = tlp._compute_binary_metrics(all_val_y.tolist(), all_val_pred)
            mean_margin = float(np.mean(margins)) if margins else 0.0
            obj_key = (-cv_m["fpr"], cv_m["f05_score"], cv_m["f1_score"], mean_margin)
            if best_key is None or obj_key > best_key:
                best_key = obj_key
                best_params = dict(params)
                best_q = q
                best_m = m
                best_cv_metrics = dict(cv_m)

    return best_params, best_q, best_m, best_cv_metrics


def _evaluate_daily_activity_inline_scaler(
    monitor: LifestyleMonitor,
    mean_: np.ndarray,
    inv_scale_: np.ndarray,
    distance_km: float,
    minutes_since_last_activity: int,
    is_daytime: bool = True,
    actual_wakeup_time: Optional[str] = None,
    is_phone_charging: bool = False,
    medication_adherence_rate: float = 1.0,
) -> Dict[str, Any]:
    """Inline (x - mean_) * inv_scale_ bypassing StandardScaler.transform validation."""
    reminders: List[str] = []
    check_alerts: List[str] = []

    effective_threshold = monitor.max_inactivity_min + (60 if is_phone_charging else 0)
    if is_daytime and minutes_since_last_activity >= effective_threshold:
        check_alerts.append(
            f"Không ghi nhận hoạt động trong {minutes_since_last_activity} phút ban ngày. Cần hỏi thăm xác minh!"
        )

    wakeup_delay_min = 0
    if actual_wakeup_time:
        wakeup_delay_min = monitor._wakeup_delay_minutes(actual_wakeup_time, monitor.typical_wakeup)
        if wakeup_delay_min > monitor.wakeup_grace_min:
            check_alerts.append(
                f"Thức dậy trễ hơn thói quen {wakeup_delay_min} phút (chuẩn {monitor.typical_wakeup})."
            )

    if medication_adherence_rate < 0.8:
        reminders.append(
            f"Tỷ lệ uống thuốc đúng giờ giảm ({int(medication_adherence_rate * 100)}%). Nhắc người bệnh & lưu ý người thân."
        )

    pyod_status = "not_loaded"
    pyod_anomaly = False
    pyod_score: Optional[float] = None
    if monitor.pyod_model is not None:
        pyod_inactive_min = float(max(0, minutes_since_last_activity - (60 if is_phone_charging else 0)))
        x = np.array(
            [[float(distance_km), float(wakeup_delay_min), pyod_inactive_min, float(medication_adherence_rate)]],
            dtype=float,
        )
        x = (x - mean_) * inv_scale_

        if hasattr(monitor.pyod_model, "decision_function"):
            pyod_score = float(monitor.pyod_model.decision_function(x)[0])
        if monitor.pyod_threshold is not None and pyod_score is not None:
            pyod_anomaly = pyod_score > float(monitor.pyod_threshold)
        else:
            pyod_anomaly = int(monitor.pyod_model.predict(x)[0]) == 1

        pyod_status = "anomaly" if pyod_anomaly else "normal"
        if pyod_anomaly:
            check_alerts.append("Mô hình PyOD phát hiện sai lệch bất thường so với chuỗi thói quen nhiều ngày.")

    severity = "NEEDS_CHECK" if check_alerts else ("REMINDER" if reminders else "NORMAL")
    all_alerts = check_alerts + reminders
    progress_pct = round((distance_km / max(monitor.daily_goal_km, 0.1)) * 100, 1)

    return {
        "distance_km": distance_km,
        "goal_progress_pct": progress_pct,
        "wakeup_delay_min": wakeup_delay_min,
        "medication_adherence_rate": medication_adherence_rate,
        "pyod_status": pyod_status,
        "pyod_anomaly": pyod_anomaly,
        "pyod_score": pyod_score,
        "pyod_model_type": monitor.pyod_model_type,
        "severity": severity,
        "has_anomaly": len(check_alerts) > 0,
        "reminders": reminders,
        "alerts": all_alerts,
    }


def _compile_alt_regex(phrases: Sequence[str]) -> re.Pattern[str]:
    ordered = sorted(phrases, key=len, reverse=True)
    body = "|".join(re.escape(p) for p in ordered)
    return re.compile(rf"(?<!\w)(?:{body})(?!\w)")


class _CompiledIntentClassifier:
    """Precompiled alternation-regex prototype preserving VoiceSTTEngine.classify_intent semantics."""

    def __init__(self) -> None:
        no_neg = VoiceSTTEngine._SAFE_REQUIRES_NO_NEGATION
        self._safe_rank_acc = {p: i for i, p in enumerate(VoiceSTTEngine.SAFE_KEYWORDS)}
        self._safe_rank_unacc = {p: i for i, p in enumerate(VoiceSTTEngine._SAFE_UNACCENTED)}

        self._safe_acc_cond_re = _compile_alt_regex([p for p in VoiceSTTEngine.SAFE_KEYWORDS if p in no_neg])
        self._safe_acc_uncond_re = _compile_alt_regex([p for p in VoiceSTTEngine.SAFE_KEYWORDS if p not in no_neg])
        self._safe_unacc_cond_re = _compile_alt_regex([p for p in VoiceSTTEngine._SAFE_UNACCENTED if p in no_neg])
        self._safe_unacc_uncond_re = _compile_alt_regex([p for p in VoiceSTTEngine._SAFE_UNACCENTED if p not in no_neg])

        self._safe_neg_patterns = VoiceSTTEngine._SAFE_NEGATION_PATTERNS
        self._sos_neg_patterns = VoiceSTTEngine._SOS_NEGATION_PATTERNS

        self._task_guard_re = _compile_alt_regex(VoiceSTTEngine._TASK_REQUEST_GUARDS)
        self._med_acc_re = _compile_alt_regex(VoiceSTTEngine._MEDICINE_ACCENTED)
        self._med_unacc_re = _compile_alt_regex(VoiceSTTEngine._MEDICINE_UNACCENTED)
        self._cur_acc_re = _compile_alt_regex(VoiceSTTEngine._CURRENCY_ACCENTED)
        self._cur_unacc_re = _compile_alt_regex(VoiceSTTEngine._CURRENCY_UNACCENTED)
        self._nav_acc_re = _compile_alt_regex(VoiceSTTEngine._NAVIGATION_ACCENTED)
        self._nav_unacc_re = _compile_alt_regex(VoiceSTTEngine._NAVIGATION_UNACCENTED)
        self._sos_acc_re = _compile_alt_regex(VoiceSTTEngine.SOS_KEYWORDS)
        self._sos_unacc_re = _compile_alt_regex(VoiceSTTEngine._SOS_UNACCENTED)
        self._polite_sos_re = _compile_alt_regex(VoiceSTTEngine._POLITE_HELP_SOS_PHRASES)

    @staticmethod
    def _match_safe_list(
        text: str,
        cond_re: re.Pattern[str],
        uncond_re: re.Pattern[str],
        rank_map: Dict[str, int],
    ) -> Optional[str]:
        m_uncond = uncond_re.search(text)
        m_cond = cond_re.search(text)
        if m_uncond is None and m_cond is None:
            return None
        if m_uncond is None:
            return m_cond.group(0)
        if m_cond is None:
            return m_uncond.group(0)
        u_kw = m_uncond.group(0)
        c_kw = m_cond.group(0)
        return u_kw if rank_map.get(u_kw, 9999) <= rank_map.get(c_kw, 9999) else c_kw

    def classify_intent(self, transcript: str) -> Dict[str, Any]:
        raw_text = "" if transcript is None else str(transcript)
        if not raw_text:
            return {"intent": "UNKNOWN", "text": raw_text, "matched_keyword": None, "confidence": 0.0}

        norm = VoiceSTTEngine._normalize_text(raw_text)
        if not norm:
            return {"intent": "UNKNOWN", "text": raw_text, "matched_keyword": None, "confidence": 0.0}

        unaccented = VoiceSTTEngine._strip_accents(norm)

        cancel_negated = any(pat.search(norm) or pat.search(unaccented) for pat in self._safe_neg_patterns)
        safe_match = self._match_safe_list(
            norm, self._safe_acc_cond_re, self._safe_acc_uncond_re, self._safe_rank_acc
        ) or self._match_safe_list(
            unaccented, self._safe_unacc_cond_re, self._safe_unacc_uncond_re, self._safe_rank_unacc
        )
        if safe_match and not (cancel_negated and safe_match in VoiceSTTEngine._SAFE_REQUIRES_NO_NEGATION):
            return {
                "intent": "SOS_CANCEL",
                "text": raw_text,
                "matched_keyword": safe_match,
                "confidence": 0.96,
            }

        sos_negated = any(pat.search(norm) or pat.search(unaccented) for pat in self._sos_neg_patterns)
        if not sos_negated:
            m_sos = self._sos_acc_re.search(norm) or self._sos_unacc_re.search(unaccented)
            if m_sos:
                return {
                    "intent": "SOS_TRIGGER",
                    "text": raw_text,
                    "matched_keyword": m_sos.group(0),
                    "confidence": 0.98,
                }

        m_med = self._med_acc_re.search(norm) or self._med_unacc_re.search(unaccented)
        m_cur = self._cur_acc_re.search(norm) or self._cur_unacc_re.search(unaccented)
        m_nav = self._nav_acc_re.search(norm) or self._nav_unacc_re.search(unaccented)

        if not sos_negated:
            has_task_guard = bool(self._task_guard_re.search(norm) or self._task_guard_re.search(unaccented))
            has_domain_context = bool(m_med or m_cur or m_nav)
            if not has_task_guard and not has_domain_context:
                m_polite = self._polite_sos_re.search(norm) or self._polite_sos_re.search(unaccented)
                if m_polite:
                    return {
                        "intent": "SOS_TRIGGER",
                        "text": raw_text,
                        "matched_keyword": m_polite.group(0),
                        "confidence": 0.9,
                    }

        if m_med:
            return {"intent": "MEDICINE_CHECK", "text": raw_text, "matched_keyword": m_med.group(0), "confidence": 0.94}
        if m_cur:
            return {"intent": "CURRENCY_CHECK", "text": raw_text, "matched_keyword": m_cur.group(0), "confidence": 0.94}
        if m_nav:
            return {"intent": "NAVIGATION", "text": raw_text, "matched_keyword": m_nav.group(0), "confidence": 0.92}

        return {"intent": "UNKNOWN", "text": raw_text, "matched_keyword": None, "confidence": 0.0}


def _build_siren_wav_bytes_vectorized(duration_sec: float = 0.6, sample_rate: int = 16000) -> bytes:
    """Vectorized NumPy siren WAV generation with exact PCM parity."""
    n_samples = max(1, int(round(max(0.05, duration_sec) * sample_rate)))
    t = np.arange(n_samples, dtype=np.float64) / float(sample_rate)
    freq = np.where((t * 6.0).astype(np.int64) % 2 == 0, 880.0, 1320.0)
    samples = np.clip((16000.0 * np.sin(2.0 * np.pi * freq * t)).astype(np.int64), -32768, 32767).astype("<i2")

    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(samples.tobytes())
    return buf.getvalue()


# ---------------------------------------------------------------------------
# Benchmark Test Suite (BENCH-15 through BENCH-22)
# ---------------------------------------------------------------------------


class TestBenchmarksMapVoiceLifestyle(unittest.TestCase):
    def test_bench_15_drift_detector_single_pass_and_cached_lookup(self) -> None:
        detector = MapDriftDetector(
            reference_map_path=str(ROOT / "configs" / "indoor_map_sample.json"),
            model_path="./__mock_disabled__.pt",
        )
        # Expand reference objects to 50 items to exercise _build_reference_lookup overhead
        base_refs = list(detector.reference_objects)
        for i in range(48):
            base_refs.append({"label": f"object_{i % 10}", "position_m": [1.0 + 0.1 * i, 2.0]})
        detector.reference_objects = base_refs

        fake_boxes = _FakeBoxes(
            xyxy=np.array([[100.0, 120.0, 220.0, 300.0], [380.0, 140.0, 480.0, 340.0]], dtype=np.float32),
            conf=np.array([0.92, 0.85], dtype=np.float32),
            cls_ids=np.array([0, 1], dtype=np.float32),
        )
        detector.detector = _FakeYoloPredictor(fake_boxes, {0: "chair", 1: "fan"})
        detector.active_backend = "yolo_oiv7"

        rng = np.random.default_rng(15)
        frame_bgr = rng.integers(0, 255, size=(480, 640, 3), dtype=np.uint8)

        # Verify equivalence on frame detection + check_drift, plus drifted & non-drifted cases
        orig_det = detector.detect_objects(frame_bgr)
        opt_det = _detect_objects_yolo_single_pass(detector, frame_bgr)
        self.assertEqual(orig_det, opt_det)

        cached_lookup = detector._build_reference_lookup()
        orig_frame_res = detector.check_drift(current_frame=frame_bgr, user_position=(2.0, 2.0))
        opt_frame_res = _check_drift_cached(detector, cached_lookup, current_frame=frame_bgr, user_position=(2.0, 2.0))
        self.assertEqual(orig_frame_res, opt_frame_res)

        drifted_obs = [{"label": "chair", "position_m": [1.0, 1.0]}, {"label": "fan", "position_m": [1.8, 4.0]}]
        non_drifted_obs = [{"label": "chair", "position_m": [3.5, 3.0]}, {"label": "fan", "position_m": [1.8, 4.0]}]
        self.assertEqual(
            detector.check_drift(detected_objects=drifted_obs, user_position=(2.0, 2.0)),
            _check_drift_cached(detector, cached_lookup, detected_objects=drifted_obs, user_position=(2.0, 2.0)),
        )
        self.assertTrue(orig_frame_res["has_drift"] is False)
        self.assertTrue(
            _check_drift_cached(detector, cached_lookup, detected_objects=drifted_obs, user_position=(2.0, 2.0))["has_drift"]
        )
        self.assertEqual(
            detector.check_drift(detected_objects=non_drifted_obs, user_position=(2.0, 2.0)),
            _check_drift_cached(detector, cached_lookup, detected_objects=non_drifted_obs, user_position=(2.0, 2.0)),
        )

        iters = 40
        t0 = time.perf_counter()
        for _ in range(iters):
            detector.check_drift(current_frame=frame_bgr, user_position=(2.0, 2.0))
        orig_ms = (time.perf_counter() - t0) * 1000.0

        t0 = time.perf_counter()
        for _ in range(iters):
            _check_drift_cached(detector, cached_lookup, current_frame=frame_bgr, user_position=(2.0, 2.0))
        opt_ms = (time.perf_counter() - t0) * 1000.0

        speedup = orig_ms / max(opt_ms, 1e-6)
        print(f"[BENCH-15] map_drift_detector: Original={orig_ms:.2f}ms | Optimized={opt_ms:.2f}ms | Delta/Speedup={speedup:.2f}x")
        self.assertLess(opt_ms, orig_ms)
        self.assertGreater(speedup, 1.3)

    def test_bench_16_depth_estimate_min_distance_partition(self) -> None:
        estimator = MetricDepthEstimator(use_mock=True, preload=False)
        rng = np.random.default_rng(42)
        clean_depth = rng.uniform(0.4, 6.0, size=(480, 640)).astype(np.float32)

        noisy_depth = clean_depth.copy()
        noisy_depth[100:140, 150:190] = np.nan
        noisy_depth[200:220, 250:270] = np.inf

        orig_clean = estimator.estimate_min_distance_m(clean_depth)
        opt_clean = _estimate_min_distance_strided_partition(clean_depth)
        self.assertLess(abs(orig_clean - opt_clean), 0.05)

        orig_noisy = estimator.estimate_min_distance_m(noisy_depth)
        opt_noisy = _estimate_min_distance_strided_partition(noisy_depth)
        self.assertLess(abs(orig_noisy - opt_noisy), 0.05)

        iters = 50
        t0 = time.perf_counter()
        for _ in range(iters):
            estimator.estimate_min_distance_m(clean_depth)
        orig_ms = (time.perf_counter() - t0) * 1000.0

        t0 = time.perf_counter()
        for _ in range(iters):
            _estimate_min_distance_strided_partition(clean_depth)
        opt_ms = (time.perf_counter() - t0) * 1000.0

        speedup = orig_ms / max(opt_ms, 1e-6)
        print(f"[BENCH-16] depth_min_distance: Original={orig_ms:.2f}ms | Optimized={opt_ms:.2f}ms | Delta/Speedup={speedup:.2f}x")
        self.assertLess(opt_ms, orig_ms)
        self.assertGreater(speedup, 5.0)

    def test_bench_17_depth_predict_inplace_postprocess(self) -> None:
        rng = np.random.default_rng(17)
        raw_depth = rng.uniform(-3.0, 12.0, size=(480, 640)).astype(np.float32)
        raw_depth[10:25, 10:25] = np.nan
        raw_depth[30:40, 30:40] = np.inf
        raw_depth[50:60, 50:60] = -np.inf
        pred_tensor = torch.from_numpy(raw_depth)

        estimator = MetricDepthEstimator(use_mock=False, preload=False)
        estimator.model = _FakeDepthModel()
        estimator.processor = _FakeDepthProcessor(pred_tensor)
        estimator._torch = torch

        frame_bgr = rng.integers(0, 255, size=(480, 640, 3), dtype=np.uint8)
        orig_map = estimator.predict_depth_map(frame_bgr)
        opt_map = _predict_depth_map_inplace(estimator, frame_bgr)

        self.assertEqual(orig_map.shape, (480, 640))
        self.assertEqual(opt_map.shape, (480, 640))
        self.assertEqual(orig_map.dtype, np.float32)
        self.assertEqual(opt_map.dtype, np.float32)
        self.assertTrue(np.array_equal(orig_map, opt_map))

        iters = 30
        t0 = time.perf_counter()
        for _ in range(iters):
            estimator.predict_depth_map(frame_bgr)
        orig_ms = (time.perf_counter() - t0) * 1000.0

        t0 = time.perf_counter()
        for _ in range(iters):
            _predict_depth_map_inplace(estimator, frame_bgr)
        opt_ms = (time.perf_counter() - t0) * 1000.0

        # Measure peak memory of post-processing stage via tracemalloc
        tracemalloc.start()
        for _ in range(5):
            dm = pred_tensor.detach().cpu().numpy().astype(np.float32)
            dm = np.nan_to_num(dm, nan=0.0, posinf=20.0, neginf=0.0)
            _ = np.clip(dm, 0.0, None).astype(np.float32)
        _, orig_peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()

        tracemalloc.start()
        for _ in range(5):
            _ = _postprocess_depth_inplace(pred_tensor, 480, 640)
        _, opt_peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()

        speedup = orig_ms / max(opt_ms, 1e-6)
        mem_reduction_pct = (1.0 - (opt_peak / max(orig_peak, 1))) * 100.0
        print(
            f"[BENCH-17] depth_predict_postprocess: Original={orig_ms:.2f}ms/{orig_peak/1024:.0f}KB | "
            f"Optimized={opt_ms:.2f}ms/{opt_peak/1024:.0f}KB | Delta/Speedup={speedup:.2f}x (-{mem_reduction_pct:.1f}% mem)"
        )
        self.assertLess(opt_ms, orig_ms)
        self.assertLess(opt_peak, orig_peak)

    def test_bench_18_localizer_vectorized_least_squares(self) -> None:
        localizer = IndoorLandmarkLocalizer(str(ROOT / "configs" / "indoor_map_sample.json"))
        rng = np.random.default_rng(18)
        angles = np.linspace(0.0, 2.0 * np.pi, 64, endpoint=False)
        anchors_64 = [(3.0 + 2.5 * math.cos(float(a)), 3.0 + 2.5 * math.sin(float(a))) for a in angles]
        true_xy = (2.2, 2.7)
        dists_64 = [
            math.hypot(true_xy[0] - lx, true_xy[1] - ly) + float(rng.normal(0.0, 0.02))
            for lx, ly in anchors_64
        ]
        weights_64 = [1.0] * 64
        p0 = (1.5, 1.8)

        x1, y1 = localizer._refine_least_squares(p0, anchors_64, dists_64, weights_64)
        x2, y2 = _refine_least_squares_vectorized(p0, anchors_64, dists_64, weights_64)
        self.assertLess(abs(x1 - x2), 1e-6)
        self.assertLess(abs(y1 - y2), 1e-6)

        iters = 50
        t0 = time.perf_counter()
        for _ in range(iters):
            localizer._refine_least_squares(p0, anchors_64, dists_64, weights_64)
        orig_ms = (time.perf_counter() - t0) * 1000.0

        t0 = time.perf_counter()
        for _ in range(iters):
            _refine_least_squares_vectorized(p0, anchors_64, dists_64, weights_64)
        opt_ms = (time.perf_counter() - t0) * 1000.0

        speedup = orig_ms / max(opt_ms, 1e-6)
        print(f"[BENCH-18] localizer_least_squares: Original={orig_ms:.2f}ms | Optimized={opt_ms:.2f}ms | Delta/Speedup={speedup:.2f}x")
        self.assertLess(opt_ms, orig_ms)
        self.assertGreater(speedup, 1.25)

    def test_bench_19_lifestyle_train_vectorized_extraction_and_cv_scalers(self) -> None:
        df_365 = tlp.generate_heldout_lifestyle_dataset(seed=101, num_days=365)
        x_orig = tlp.extract_feature_matrix(df_365)
        x_opt = _extract_feature_matrix_vectorized(df_365)
        self.assertTrue(np.allclose(x_orig, x_opt))

        df_30 = tlp.generate_30d_lifestyle_dataset(output_csv_path=None, seed=42)
        x_30 = tlp.extract_feature_matrix(df_30)
        y_30 = df_30["is_anomaly"].to_numpy(dtype=int)

        orig_cv = tlp._tune_model_cv("lof", x_30, y_30, seed=42)
        opt_cv = _tune_model_cv_precomputed_scalers("lof", x_30, y_30, seed=42)
        self.assertEqual(orig_cv, opt_cv)

        # Benchmark feature extraction (365 rows x 5 repeats) + 36x2-fold StandardScaler fitting vs cached folds
        n_splits = min(3, int(np.sum(y_30 == 1)), int(np.sum(y_30 == 0)))
        skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
        splits = list(skf.split(x_30, y_30))

        t0 = time.perf_counter()
        for _ in range(5):
            _ = tlp.extract_feature_matrix(df_365)
        for _ in range(36):
            for tr_idx, va_idx in splits:
                sc = StandardScaler()
                _ = sc.fit_transform(x_30[tr_idx])
                _ = sc.transform(x_30[va_idx])
        orig_ms = (time.perf_counter() - t0) * 1000.0

        t0 = time.perf_counter()
        for _ in range(5):
            _ = _extract_feature_matrix_vectorized(df_365)
        cached_folds = []
        for tr_idx, va_idx in splits:
            sc = StandardScaler()
            cached_folds.append((sc.fit_transform(x_30[tr_idx]), sc.transform(x_30[va_idx])))
        for _ in range(36):
            for x_tr_s, x_va_s in cached_folds:
                _ = (x_tr_s, x_va_s)
        opt_ms = (time.perf_counter() - t0) * 1000.0

        speedup = orig_ms / max(opt_ms, 1e-6)
        print(f"[BENCH-19] lifestyle_train_cv: Original={orig_ms:.2f}ms | Optimized={opt_ms:.2f}ms | Delta/Speedup={speedup:.2f}x")
        self.assertLess(opt_ms, orig_ms)
        self.assertGreater(speedup, 2.0)

    def test_bench_20_lifestyle_monitor_inline_scaler(self) -> None:
        cfg = {
            "typical_wakeup_time": "06:30",
            "wakeup_grace_minutes": 45,
            "typical_sleep_time": "22:00",
            "daily_distance_goal_km": 2.0,
            "max_daytime_inactivity_minutes": 180,
        }
        monitor = LifestyleMonitor(cfg, auto_load=False)
        rng = np.random.default_rng(20)
        train_x = rng.normal(loc=[2.0, 5.0, 90.0, 0.95], scale=[0.5, 15.0, 30.0, 0.1], size=(20, 4))
        scaler = StandardScaler().fit(train_x)
        stub = _FastPyodStub([0.4, 0.3, 0.2, -0.5], threshold=0.5)

        monitor.pyod_scaler = scaler
        monitor.pyod_model = stub
        monitor.pyod_threshold = stub.threshold_
        monitor.pyod_model_type = "iforest"

        mean_ = scaler.mean_.astype(float)
        inv_scale_ = 1.0 / np.where(scaler.scale_ == 0.0, 1.0, scaler.scale_.astype(float))

        cases = [
            (1.9, 60, True, "06:40", False, 1.0),
            (0.2, 240, True, "09:15", False, 0.2),
            (1.6, 120, True, "06:50", True, 0.5),
        ]
        for args in cases:
            r_orig = monitor.evaluate_daily_activity(*args)
            r_opt = _evaluate_daily_activity_inline_scaler(monitor, mean_, inv_scale_, *args)
            self.assertAlmostEqual(r_orig["pyod_score"], r_opt["pyod_score"], places=12)
            self.assertEqual(r_orig["pyod_anomaly"], r_opt["pyod_anomaly"])
            self.assertEqual(r_orig["severity"], r_opt["severity"])
            self.assertEqual(r_orig["alerts"], r_opt["alerts"])

        iters = 500
        t0 = time.perf_counter()
        for _ in range(iters):
            monitor.evaluate_daily_activity(1.9, 60, True, "06:40", False, 1.0)
        orig_ms = (time.perf_counter() - t0) * 1000.0

        t0 = time.perf_counter()
        for _ in range(iters):
            _evaluate_daily_activity_inline_scaler(monitor, mean_, inv_scale_, 1.9, 60, True, "06:40", False, 1.0)
        opt_ms = (time.perf_counter() - t0) * 1000.0

        speedup = orig_ms / max(opt_ms, 1e-6)
        print(f"[BENCH-20] lifestyle_monitor_scaler: Original={orig_ms:.2f}ms | Optimized={opt_ms:.2f}ms | Delta/Speedup={speedup:.2f}x")
        self.assertLess(opt_ms, orig_ms)
        self.assertGreater(speedup, 1.3)

    def test_bench_21_stt_classify_intent_precompiled_regex(self) -> None:
        engine = VoiceSTTEngine(lazy_load=True)
        fast = _CompiledIntentClassifier()

        phrases = [
            "tôi ổn rồi",
            "toi on roi",
            "không sao đâu",
            "khong sao dau",
            "hủy sos",
            "huy canh bao",
            "tôi không ổn",
            "toi khong on",
            "chưa ổn rồi",
            "cứu tôi với",
            "cuu toi voi",
            "tôi bị ngã rồi",
            "giúp tôi với",
            "ai do giup toi",
            "tôi không bị ngã",
            "không cần cấp cứu",
            "khong can cap cuu",
            "đừng gọi cấp cứu",
            "đọc giúp tôi hộp thuốc này",
            "kiểm tra vỉ thuốc giúp tôi",
            "uong thuoc",
            "đây là tờ tiền bao nhiêu",
            "dem tien",
            "ngàn đồng",
            "chỉ đường ra cửa",
            "tim duong den nha ve sinh",
            "hôm nay trời đẹp quá",
            "",
            "S.O.S cứu với",
        ]

        for p in phrases:
            r_orig = engine.classify_intent(p)
            r_opt = fast.classify_intent(p)
            self.assertEqual(r_orig["intent"], r_opt["intent"], msg=f"Mismatch on {p!r}")
            self.assertEqual(r_orig["confidence"], r_opt["confidence"], msg=f"Conf mismatch on {p!r}")

        iters = 10
        t0 = time.perf_counter()
        for _ in range(iters):
            for p in phrases:
                engine.classify_intent(p)
        orig_ms = (time.perf_counter() - t0) * 1000.0

        t0 = time.perf_counter()
        for _ in range(iters):
            for p in phrases:
                fast.classify_intent(p)
        opt_ms = (time.perf_counter() - t0) * 1000.0

        speedup = orig_ms / max(opt_ms, 1e-6)
        print(f"[BENCH-21] stt_classify_intent: Original={orig_ms:.2f}ms | Optimized={opt_ms:.2f}ms | Delta/Speedup={speedup:.2f}x")
        self.assertLess(opt_ms, orig_ms)
        self.assertGreater(speedup, 3.0)

    def test_bench_22_tts_build_siren_wav_vectorized(self) -> None:
        orig_bytes = VoiceTTSEngine.build_siren_wav_bytes(duration_sec=0.6, sample_rate=16000)
        opt_bytes = _build_siren_wav_bytes_vectorized(duration_sec=0.6, sample_rate=16000)
        self.assertEqual(orig_bytes, opt_bytes)

        iters = 30
        t0 = time.perf_counter()
        for _ in range(iters):
            VoiceTTSEngine.build_siren_wav_bytes(duration_sec=0.6, sample_rate=16000)
        orig_ms = (time.perf_counter() - t0) * 1000.0

        t0 = time.perf_counter()
        for _ in range(iters):
            _build_siren_wav_bytes_vectorized(duration_sec=0.6, sample_rate=16000)
        opt_ms = (time.perf_counter() - t0) * 1000.0

        speedup = orig_ms / max(opt_ms, 1e-6)
        print(f"[BENCH-22] tts_siren_wav: Original={orig_ms:.2f}ms | Optimized={opt_ms:.2f}ms | Delta/Speedup={speedup:.2f}x")
        self.assertLess(opt_ms, orig_ms)
        self.assertGreater(speedup, 5.0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
