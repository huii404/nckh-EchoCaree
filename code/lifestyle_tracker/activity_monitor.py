"""
Phân hệ Theo dõi Lối sống & Hoạt động bên ngoài (Lifestyle & Activity Tracker).
Khung sườn tích hợp: yzhao062/pyod (BSD-2-Clause, IsolationForest / LOF).

Nâng cấp:
- Xử lý lệch giờ thức dậy qua nửa đêm (wrap-around 24h).
- Tách mức độ cảnh báo: `NORMAL` / `REMINDER` (nhắc nhẹ) / `NEEDS_CHECK` (cần người thân xác minh).
- Báo rõ `pyod_status` ("not_loaded" vs "normal" vs "anomaly"), không gắn nhãn PyOD khi chưa có model.
"""

from datetime import datetime
from pathlib import Path
import pickle
from typing import Any, Dict, List, Optional

import numpy as np


class LifestyleMonitor:
    DEFAULT_MODEL_PATH = Path(__file__).resolve().parents[2] / "models" / "lifestyle_pyod.pkl"
    FEATURE_NAMES = ["distance_km", "wakeup_delay_min", "max_inactive_min", "med_adherence_rate"]

    def __init__(
        self,
        baseline_config: Dict[str, Any],
        model_path: Optional[str] = None,
        auto_load: bool = False,
    ):
        self.baseline_config = dict(baseline_config)
        self.typical_wakeup = baseline_config.get("typical_wakeup_time")
        self.wakeup_grace_min = self._valid_nonnegative(baseline_config.get("wakeup_grace_minutes"), 45)
        self.typical_sleep = baseline_config.get("typical_sleep_time")
        self.daily_goal_km = self._valid_positive(baseline_config.get("daily_distance_goal_km"), 2.0)
        self.max_inactivity_min = self._valid_nonnegative(baseline_config.get("max_daytime_inactivity_minutes"), 180)

        self.pyod_model = None
        self.pyod_scaler = None
        self.pyod_threshold: Optional[float] = None
        self.pyod_model_type: Optional[str] = None
        self.pyod_metadata: Dict[str, Any] = {}

        if model_path is not None:
            self.load_pyod_model(model_path)
        elif auto_load and self.DEFAULT_MODEL_PATH.exists():
            self.load_pyod_model(str(self.DEFAULT_MODEL_PATH))

    def _clear_pyod_state(self) -> None:
        self.pyod_model = None
        self.pyod_scaler = None
        self.pyod_threshold = None
        self.pyod_model_type = None
        self.pyod_metadata = {}

    @staticmethod
    def _valid_nonnegative(value: Any, default: float) -> float:
        try:
            parsed = float(value)
        except (TypeError, ValueError):
            return default
        return parsed if np.isfinite(parsed) and parsed >= 0 else default

    @classmethod
    def _valid_positive(cls, value: Any, default: float) -> float:
        parsed = cls._valid_nonnegative(value, default)
        return parsed if parsed > 0 else default

    def load_pyod_model(self, path: Optional[str] = None) -> bool:
        """Nạp bundle PyOD (scaler, model, threshold) từ đĩa. Trả về False nếu file không hợp lệ."""
        target = Path(path) if path else self.DEFAULT_MODEL_PATH
        if not target.exists() or not target.is_file():
            self._clear_pyod_state()
            return False

        obj: Any = None
        try:
            with target.open("rb") as f:
                obj = pickle.load(f)
        except Exception:
            try:
                import joblib  # type: ignore

                obj = joblib.load(target)
            except Exception:
                self._clear_pyod_state()
                return False

        if isinstance(obj, dict):
            model = obj.get("pyod_model")
            if model is None:
                self._clear_pyod_state()
                return False
            self.pyod_model = model
            self.pyod_scaler = obj.get("scaler")
            thresh = obj.get("threshold")
            if thresh is not None:
                self.pyod_threshold = float(thresh)
            else:
                raw_thresh = getattr(model, "threshold_", None)
                self.pyod_threshold = float(raw_thresh) if raw_thresh is not None else None
            self.pyod_model_type = obj.get("model_type") or type(model).__name__.lower()
            self.pyod_metadata = {
                k: v for k, v in obj.items() if k not in {"pyod_model", "scaler"}
            }
            return True

        if hasattr(obj, "predict"):
            self.pyod_model = obj
            self.pyod_scaler = None
            raw_thresh = getattr(obj, "threshold_", None)
            self.pyod_threshold = float(raw_thresh) if raw_thresh is not None else None
            self.pyod_model_type = type(obj).__name__.lower()
            self.pyod_metadata = {}
            return True

        self._clear_pyod_state()
        return False

    def save_pyod_model(self, path: Optional[str] = None) -> str:
        """Lưu bundle PyOD hiện tại bằng pickle (tương thích cả pickle.load lẫn joblib.load)."""
        if self.pyod_model is None:
            raise RuntimeError("Chưa có mô hình PyOD để lưu (self.pyod_model is None).")

        target = Path(path) if path else self.DEFAULT_MODEL_PATH
        target.parent.mkdir(parents=True, exist_ok=True)
        bundle = {
            "model_type": self.pyod_model_type or type(self.pyod_model).__name__.lower(),
            "scaler": self.pyod_scaler,
            "pyod_model": self.pyod_model,
            "threshold": (
                float(self.pyod_threshold)
                if self.pyod_threshold is not None
                else float(getattr(self.pyod_model, "threshold_", 0.0))
            ),
            "feature_names": list(self.FEATURE_NAMES),
            "baseline_config": dict(self.baseline_config),
            "metrics": self.pyod_metadata.get("metrics", {}),
            "version": self.pyod_metadata.get("version", "1.0"),
            "created_at": self.pyod_metadata.get("created_at") or datetime.now().isoformat(),
        }
        with target.open("wb") as f:
            pickle.dump(bundle, f)
        return str(target)

    @staticmethod
    def _time_to_minutes(hhmm: str) -> int:
        try:
            parts = str(hhmm).split(":")
            if len(parts) != 2:
                raise ValueError
            h, m = map(int, parts)
        except (TypeError, ValueError) as exc:
            raise ValueError("Time must use HH:MM format") from exc
        if not (0 <= h <= 23 and 0 <= m <= 59):
            raise ValueError("Time must be within 00:00 and 23:59")
        return h * 60 + m

    @classmethod
    def _wakeup_delay_minutes(cls, actual_hhmm: str, typical_hhmm: str) -> int:
        """Tính độ lệch giờ thức dậy (phút), xử lý vòng qua nửa đêm trong khoảng [-720, +720]."""
        diff = cls._time_to_minutes(actual_hhmm) - cls._time_to_minutes(typical_hhmm)
        if diff > 720:
            diff -= 1440
        elif diff < -720:
            diff += 1440
        return diff

    def fit_pyod_baseline(
        self,
        history_feature_matrix: List[List[float]],
        model_type: str = "iforest",
        contamination: float = 0.05,
        n_neighbors: int = 10,
        random_state: int = 42,
        use_scaler: bool = True,
    ) -> bool:
        """Huấn luyện mô hình PyOD (`iforest` hoặc `lof`) trên lịch sử lối sống cá nhân hóa (>= 7 ngày)."""
        mtype = model_type.strip().lower()
        if mtype not in ("iforest", "lof"):
            raise ValueError(f"model_type '{model_type}' không hợp lệ (chỉ hỗ trợ 'iforest' hoặc 'lof').")
        if len(history_feature_matrix) < 7:
            return False
        try:
            from pyod.models.iforest import IForest  # type: ignore
            from pyod.models.lof import LOF  # type: ignore
            from sklearn.preprocessing import StandardScaler  # type: ignore

            x = np.asarray(history_feature_matrix, dtype=float)
            scaler = None
            if use_scaler:
                scaler = StandardScaler()
                x_fit = scaler.fit_transform(x)
            else:
                x_fit = x

            if mtype == "iforest":
                model = IForest(
                    contamination=contamination,
                    n_estimators=150,
                    random_state=random_state,
                )
            else:
                k = min(n_neighbors, max(2, len(x_fit) - 1))
                model = LOF(
                    n_neighbors=k,
                    contamination=contamination,
                    novelty=True,
                )

            model.fit(x_fit)
            self.pyod_model = model
            self.pyod_scaler = scaler
            self.pyod_threshold = float(model.threshold_)
            self.pyod_model_type = mtype
            return True
        except ImportError:
            return False

    def evaluate_daily_activity(
        self,
        distance_km: Optional[float],
        minutes_since_last_activity: Optional[int],
        is_daytime: bool = True,
        actual_wakeup_time: Optional[str] = None,
        is_phone_charging: bool = False,
        medication_adherence_rate: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Đánh giá mức độ vận động, giờ thức dậy, uống thuốc & mô hình PyOD (nếu đã nạp)."""
        reminders: List[str] = []
        check_alerts: List[str] = []

        # 1. Bất động ban ngày -> cần hỏi thăm xác minh
        effective_threshold = self.max_inactivity_min + (60 if is_phone_charging else 0)
        if minutes_since_last_activity is not None and is_daytime and minutes_since_last_activity >= effective_threshold:
            check_alerts.append(
                f"Không ghi nhận hoạt động trong {minutes_since_last_activity} phút ban ngày. Cần hỏi thăm xác minh!"
            )

        # 2. Quá giờ thức dậy quen thuộc -> cần hỏi thăm xác minh
        wakeup_delay_min: Optional[int] = None
        if actual_wakeup_time:
            if self.typical_wakeup:
                wakeup_delay_min = self._wakeup_delay_minutes(actual_wakeup_time, self.typical_wakeup)
            if wakeup_delay_min is not None and wakeup_delay_min > self.wakeup_grace_min:
                check_alerts.append(
                    f"Thức dậy trễ hơn thói quen {wakeup_delay_min} phút (chuẩn {self.typical_wakeup})."
                )

        # 3. Tỷ lệ uống thuốc thấp -> mức nhắc nhở (REMINDER), không tự kích hoạt bất thường khẩn cấp
        if medication_adherence_rate is not None and medication_adherence_rate < 0.8:
            reminders.append(
                f"Tỷ lệ uống thuốc đúng giờ giảm ({int(medication_adherence_rate * 100)}%). Nhắc người bệnh & lưu ý người thân."
            )

        try:
            parsed_distance = float(distance_km)
        except (TypeError, ValueError):
            parsed_distance = None
        distance_value = (
            parsed_distance
            if parsed_distance is not None and np.isfinite(parsed_distance) and parsed_distance >= 0
            else None
        )

        # 4. Đánh giá bằng mô hình PyOD (chỉ khi model thực sự đã được nạp/train)
        pyod_status = "not_loaded"
        pyod_anomaly = False
        pyod_score: Optional[float] = None
        if (
            self.pyod_model is not None
            and distance_value is not None
            and wakeup_delay_min is not None
            and minutes_since_last_activity is not None
            and medication_adherence_rate is not None
        ):
            pyod_inactive_min = float(max(0, minutes_since_last_activity - (60 if is_phone_charging else 0)))
            x = np.asarray(
                [[float(distance_km), float(wakeup_delay_min), pyod_inactive_min, float(medication_adherence_rate)]],
                dtype=float,
            )
            if self.pyod_scaler is not None:
                x = self.pyod_scaler.transform(x)

            if hasattr(self.pyod_model, "decision_function"):
                pyod_score = float(self.pyod_model.decision_function(x)[0])
            if self.pyod_threshold is not None and np.isfinite(self.pyod_threshold) and pyod_score is not None and np.isfinite(pyod_score):
                pyod_anomaly = pyod_score > float(self.pyod_threshold)
            elif pyod_score is not None and not np.isfinite(pyod_score):
                pyod_anomaly = True
            elif self.pyod_threshold is None or not np.isfinite(self.pyod_threshold):
                pyod_anomaly = False
            else:
                pyod_anomaly = int(self.pyod_model.predict(x)[0]) == 1

            pyod_status = "anomaly" if pyod_anomaly else "normal"
            if pyod_anomaly:
                check_alerts.append("Mô hình PyOD phát hiện sai lệch bất thường so với chuỗi thói quen nhiều ngày.")
        elif self.pyod_model is not None:
            pyod_status = "input_missing"

        progress_pct = round((distance_value / max(self.daily_goal_km, 0.1)) * 100, 1) if distance_value is not None else None
        has_observation = (
            distance_value is not None
            or minutes_since_last_activity is not None
            or actual_wakeup_time is not None
            or medication_adherence_rate is not None
        )
        severity = "UNKNOWN" if not has_observation else (
            "NEEDS_CHECK" if check_alerts else ("REMINDER" if reminders else "NORMAL")
        )
        all_alerts = check_alerts + reminders

        return {
            "timestamp": datetime.now().isoformat(),
            "distance_km": distance_value,
            "goal_progress_pct": progress_pct,
            "wakeup_delay_min": wakeup_delay_min,
            "medication_adherence_rate": medication_adherence_rate,
            "pyod_status": pyod_status,
            "pyod_anomaly": pyod_anomaly,
            "pyod_score": pyod_score,
            "pyod_model_type": self.pyod_model_type,
            "severity": severity,
            "has_anomaly": len(check_alerts) > 0 if has_observation else None,
            "reminders": reminders,
            "alerts": all_alerts,
        }
