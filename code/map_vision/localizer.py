"""
Ước lượng vị trí người dùng trong nhà dựa trên mốc cố định
(Indoor Landmark-based Localization — Least-Squares Trilateration).

Hỗ trợ 3 chế độ:
1. >= 3 mốc không đồng tuyến: Linearized Least-Squares initial guess + `scipy.optimize.least_squares`.
2. == 2 mốc không đồng tuyến: Giao điểm 2 đường tròn (Circle-Circle Intersection)
   + khử đối xứng gương bất biến hướng bằng góc kẹp có dấu + tinh chỉnh `least_squares`.
3. < 2 mốc hoặc mốc đồng tuyến (SVD guard): Fallback ước lượng vector an toàn (`confidence="low"`),
   không bao giờ ném `LinAlgError`.
"""

import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

try:
    import numpy as np
except ImportError:  # pragma: no cover
    np = None  # type: ignore[assignment]

try:
    from scipy.optimize import least_squares as scipy_least_squares
except ImportError:  # pragma: no cover
    scipy_least_squares = None  # type: ignore[assignment]

from .drift_detector import _canonical_label, _is_valid_number
from .map_converter import validate_indoor_map


def _wrap_to_pi(rad: float) -> float:
    return (rad + math.pi) % (2.0 * math.pi) - math.pi


class IndoorLandmarkLocalizer:
    """Định vị người dùng trong phòng từ các mốc cố định (`static_landmarks`)."""

    def __init__(self, reference_map_path: str):
        self.map_path = Path(reference_map_path)
        self.map_data: Dict[str, Any] = {}
        self.landmarks: Dict[str, Tuple[float, float]] = {}
        self.room_bounds: Optional[Tuple[float, float]] = None
        self.map_valid: bool = False
        self.map_errors: List[str] = []
        self._load_reference_map()

    def _load_reference_map(self) -> None:
        if not self.map_path.exists():
            self.map_valid = False
            self.map_errors = [f"Không tìm thấy file bản đồ: {self.map_path}"]
            return
        try:
            data = json.loads(self.map_path.read_text(encoding="utf-8"))
        except Exception as exc:
            self.map_valid = False
            self.map_errors = [f"Lỗi đọc JSON bản đồ: {exc}"]
            return

        self.map_valid, self.map_errors = validate_indoor_map(data)
        if not isinstance(data, dict):
            return
        if self.map_valid:
            self.map_data = data

        room_size = data.get("room_size_m")
        if isinstance(room_size, dict):
            w = room_size.get("width")
            l = room_size.get("length")
            if _is_valid_number(w) and _is_valid_number(l) and float(w) > 0.0 and float(l) > 0.0:
                self.room_bounds = (float(w), float(l))

        for obj in data.get("static_landmarks", []):
            if not isinstance(obj, dict):
                continue
            canon = _canonical_label(obj.get("label", ""))
            pos = obj.get("position_m", [])
            if (
                canon
                and isinstance(pos, (list, tuple))
                and len(pos) == 2
                and _is_valid_number(pos[0])
                and _is_valid_number(pos[1])
            ):
                self.landmarks.setdefault(canon, (float(pos[0]), float(pos[1])))

    def _vector_estimate(self, lx: float, ly: float, distance_m: float, angle_deg: float) -> Tuple[float, float]:
        rad = math.radians(angle_deg)
        return (lx - distance_m * math.sin(rad), ly - distance_m * math.cos(rad))

    def _refine_least_squares(
        self,
        p0: Tuple[float, float],
        anchors: List[Tuple[float, float]],
        dists: List[float],
        weights: List[float],
    ) -> Tuple[float, float]:
        if np is None or scipy_least_squares is None:
            return p0

        def _residuals(xy: Any) -> Any:
            x, y = float(xy[0]), float(xy[1])
            return np.array(
                [
                    math.sqrt(w) * (math.hypot(x - lx, y - ly) - d)
                    for (lx, ly), d, w in zip(anchors, dists, weights)
                ],
                dtype=np.float64,
            )

        try:
            res = scipy_least_squares(
                _residuals,
                x0=np.array([p0[0], p0[1]], dtype=np.float64),
                method="trf",
                loss="linear",
            )
            if np.all(np.isfinite(res.x)):
                return (float(res.x[0]), float(res.x[1]))
        except Exception:
            pass
        return p0

    def _rms_residual(
        self,
        xy: Tuple[float, float],
        anchors: List[Tuple[float, float]],
        dists: List[float],
    ) -> float:
        if not anchors:
            return 0.0
        sq = [(math.hypot(xy[0] - lx, xy[1] - ly) - d) ** 2 for (lx, ly), d in zip(anchors, dists)]
        return math.sqrt(sum(sq) / len(sq))

    def _solve_collinear(
        self,
        matched: List[Dict[str, Any]],
        anchors: List[Tuple[float, float]],
        dists: List[float],
    ) -> Tuple[Tuple[float, float], float]:
        with_angles = [m for m in matched if m["angle_deg"] is not None]
        if with_angles:
            estimates = [
                self._vector_estimate(m["lx"], m["ly"], m["distance_m"], float(m["angle_deg"]))
                for m in matched
            ] if all(m["angle_deg"] is not None for m in matched) else [
                self._vector_estimate(m["lx"], m["ly"], m["distance_m"], float(m["angle_deg"]))
                for m in with_angles
            ]
            avg_x = sum(p[0] for p in estimates) / len(estimates)
            avg_y = sum(p[1] for p in estimates) / len(estimates)
            spread_m = max(math.hypot(px - avg_x, py - avg_y) for px, py in estimates)
            return (avg_x, avg_y), spread_m

        if np is not None and len(anchors) >= 2:
            try:
                x0, y0 = anchors[0]
                d0 = dists[0]
                rows = []
                rhs = []
                for (xi, yi), di in zip(anchors[1:], dists[1:]):
                    rows.append([2.0 * (xi - x0), 2.0 * (yi - y0)])
                    rhs.append((d0 ** 2 - di ** 2) - (x0 ** 2 - xi ** 2) - (y0 ** 2 - yi ** 2))
                sol, *_ = np.linalg.lstsq(
                    np.array(rows, dtype=np.float64),
                    np.array(rhs, dtype=np.float64),
                    rcond=None,
                )
                if np.all(np.isfinite(sol)):
                    xy = (float(sol[0]), float(sol[1]))
                    return xy, self._rms_residual(xy, anchors, dists)
            except Exception:
                pass

        cx = sum(p[0] for p in anchors) / len(anchors)
        cy = sum(p[1] for p in anchors) / len(anchors)
        return (cx, cy), self._rms_residual((cx, cy), anchors, dists)

    def _score_two_landmark_candidate(
        self,
        cand: Tuple[float, float],
        matched: List[Dict[str, Any]],
        v_avg: Optional[Tuple[float, float]],
        prior_position: Optional[Tuple[float, float]],
    ) -> Tuple[float, bool]:
        cx, cy = cand
        penalty = 0.0
        disambiguated = False

        a1 = matched[0]["angle_deg"]
        a2 = matched[1]["angle_deg"]
        if a1 is not None and a2 is not None and abs(a1 - a2) > 1.0:
            v1x, v1y = matched[0]["lx"] - cx, matched[0]["ly"] - cy
            v2x, v2y = matched[1]["lx"] - cx, matched[1]["ly"] - cy
            cross = v1x * v2y - v1y * v2x
            dot = v1x * v2x + v1y * v2y
            cand_delta = math.atan2(cross, dot)
            obs_delta = math.radians(a1 - a2)
            penalty += 10.0 * abs(_wrap_to_pi(cand_delta - obs_delta))
            disambiguated = True

        if v_avg is not None:
            penalty += 2.0 * math.hypot(cx - v_avg[0], cy - v_avg[1])
            disambiguated = True

        if prior_position is not None and all(math.isfinite(float(v)) for v in prior_position):
            penalty += 5.0 * math.hypot(cx - prior_position[0], cy - prior_position[1])
            disambiguated = True

        if self.room_bounds is not None:
            w, l = self.room_bounds
            dx = max(0.0, -cx, cx - w)
            dy = max(0.0, -cy, cy - l)
            out_dist = math.hypot(dx, dy)
            if out_dist > 0.0:
                penalty += 20.0 + out_dist
                disambiguated = True

        return penalty, disambiguated

    def estimate_user_position(
        self,
        observations: List[Dict[str, Any]],
        prior_position: Optional[Tuple[float, float]] = None,
    ) -> Optional[Dict[str, Any]]:
        """
        observations: `[{"label": "door", "distance_m": 2.5, "angle_deg": -10.0}, ...]`
        Trả về `{x_m, y_m, spread_m, matched_landmarks, confidence, method}` hoặc `None`.
        """
        if not observations or not isinstance(observations, list):
            return None

        deduped: Dict[str, Dict[str, Any]] = {}
        order: List[str] = []
        for obs in observations:
            if not isinstance(obs, dict):
                continue
            raw_label = obs.get("label", "")
            canon = _canonical_label(raw_label)
            if not canon or canon not in self.landmarks:
                continue
            dist_val = obs.get("distance_m")
            if not _is_valid_number(dist_val) or float(dist_val) <= 0.0:
                continue

            d = float(dist_val)
            ang_raw = obs.get("angle_deg")
            angle_deg = float(ang_raw) if _is_valid_number(ang_raw) else None

            conf_raw = obs.get("confidence", obs.get("score", 1.0))
            weight = max(0.05, min(1.0, float(conf_raw))) if _is_valid_number(conf_raw) else 1.0

            lx, ly = self.landmarks[canon]
            entry = {
                "label": str(raw_label),
                "canon": canon,
                "lx": lx,
                "ly": ly,
                "distance_m": d,
                "angle_deg": angle_deg,
                "weight": weight,
            }
            if canon not in deduped:
                deduped[canon] = entry
                order.append(canon)
            elif weight > deduped[canon]["weight"]:
                deduped[canon] = entry

        if not order:
            return None

        matched = [deduped[k] for k in order]
        matched_labels = [m["label"] for m in matched]
        anchors = [(m["lx"], m["ly"]) for m in matched]
        dists = [m["distance_m"] for m in matched]
        weights = [m["weight"] for m in matched]

        # Regime 1: < 2 mốc cố định
        if len(matched) == 1:
            m = matched[0]
            ang = m["angle_deg"] if m["angle_deg"] is not None else 0.0
            x_est, y_est = self._vector_estimate(m["lx"], m["ly"], m["distance_m"], ang)
            return {
                "x_m": round(x_est, 2),
                "y_m": round(y_est, 2),
                "spread_m": 0.0,
                "matched_landmarks": matched_labels,
                "confidence": "low",
                "method": "single_landmark_fallback",
            }

        # Kiểm tra đồng tuyến cho N == 2 và N >= 3
        is_collinear = False
        if len(matched) == 2:
            d_base = math.hypot(anchors[1][0] - anchors[0][0], anchors[1][1] - anchors[0][1])
            if d_base < 1e-6:
                is_collinear = True
        else:
            if np is not None:
                pts = np.array(anchors, dtype=np.float64)
                centered = pts - pts.mean(axis=0)
                try:
                    _, singular_vals, _ = np.linalg.svd(centered, full_matrices=False)
                    if singular_vals[0] < 1e-6 or (singular_vals[1] / max(float(singular_vals[0]), 1e-9)) < 0.05:
                        is_collinear = True
                except Exception:
                    is_collinear = True
            else:
                (x0, y0), (x1, y1), *rest = anchors
                dx, dy = x1 - x0, y1 - y0
                base = math.hypot(dx, dy)
                is_collinear = base < 1e-6 or all(
                    abs(dx * (py - y0) - dy * (px - x0)) / max(base, 1e-9) < 0.05
                    for px, py in rest
                )

        if is_collinear:
            (x_est, y_est), spread_m = self._solve_collinear(matched, anchors, dists)
            return {
                "x_m": round(x_est, 2),
                "y_m": round(y_est, 2),
                "spread_m": round(spread_m, 2),
                "matched_landmarks": matched_labels,
                "confidence": "low",
                "method": "collinear_fallback",
            }

        if np is None and scipy_least_squares is None and len(matched) >= 3:
            # Without numerical solvers, combine independent landmark vectors
            # when available; otherwise report a low-confidence centroid fallback.
            estimates = [
                self._vector_estimate(m["lx"], m["ly"], m["distance_m"], float(m["angle_deg"]))
                for m in matched if m["angle_deg"] is not None
            ]
            points = estimates or anchors
            x_est = sum(p[0] for p in points) / len(points)
            y_est = sum(p[1] for p in points) / len(points)
            spread_m = self._rms_residual((x_est, y_est), anchors, dists)
            return {
                "x_m": round(x_est, 2),
                "y_m": round(y_est, 2),
                "spread_m": round(spread_m, 2),
                "matched_landmarks": matched_labels,
                "confidence": "low",
                "method": "vector_fallback" if estimates else "centroid_fallback",
            }

        # Regime 3: Chính xác 2 mốc không đồng tuyến
        if len(matched) == 2:
            (x1, y1), (x2, y2) = anchors
            d1, d2 = dists
            d_base = math.hypot(x2 - x1, y2 - y1)
            a = (d1 ** 2 - d2 ** 2 + d_base ** 2) / (2.0 * d_base)
            h_sq = d1 ** 2 - a ** 2
            ux = (x2 - x1) / d_base
            uy = (y2 - y1) / d_base
            px = x1 + a * ux
            py = y1 + a * uy

            if h_sq >= 0.0:
                h = math.sqrt(h_sq)
                cands = [
                    (px + h * (-uy), py + h * ux),
                    (px - h * (-uy), py - h * ux),
                ]
            else:
                cands = [(px, py)]

            v_ests = [
                self._vector_estimate(m["lx"], m["ly"], m["distance_m"], float(m["angle_deg"]))
                for m in matched
                if m["angle_deg"] is not None
            ]
            v_avg = (
                (sum(p[0] for p in v_ests) / len(v_ests), sum(p[1] for p in v_ests) / len(v_ests))
                if v_ests
                else None
            )

            scored = []
            for c in cands:
                pen, disamb = self._score_two_landmark_candidate(c, matched, v_avg, prior_position)
                scored.append((pen, disamb, c))
            scored.sort(key=lambda item: item[0])

            best_pen, disamb_flag, c_win = scored[0]
            margin_ok = len(scored) == 1 or (scored[1][0] - best_pen) > 0.5
            x_est, y_est = self._refine_least_squares(c_win, anchors, dists, weights)
            spread_m = self._rms_residual((x_est, y_est), anchors, dists)
            confidence = "medium" if (spread_m <= 0.6 and disamb_flag and margin_ok) else "low"

            return {
                "x_m": round(x_est, 2),
                "y_m": round(y_est, 2),
                "spread_m": round(spread_m, 2),
                "matched_landmarks": matched_labels,
                "confidence": confidence,
                "method": "circle_intersection_least_squares",
            }

        # Regime 2: >= 3 mốc không đồng tuyến (Least-Squares Trilateration)
        p0_xy: Tuple[float, float] = (
            sum(p[0] for p in anchors) / len(anchors),
            sum(p[1] for p in anchors) / len(anchors),
        )
        if np is not None:
            try:
                x0, y0 = anchors[0]
                d0 = dists[0]
                a_mat = np.array(
                    [[2.0 * (xi - x0), 2.0 * (yi - y0)] for xi, yi in anchors[1:]],
                    dtype=np.float64,
                )
                b_vec = np.array(
                    [
                        (d0 ** 2 - di ** 2) - (x0 ** 2 - xi ** 2) - (y0 ** 2 - yi ** 2)
                        for (xi, yi), di in zip(anchors[1:], dists[1:])
                    ],
                    dtype=np.float64,
                )
                sol, *_ = np.linalg.lstsq(a_mat, b_vec, rcond=None)
                if np.all(np.isfinite(sol)):
                    p0_xy = (float(sol[0]), float(sol[1]))
            except Exception:
                pass

        x_est, y_est = self._refine_least_squares(p0_xy, anchors, dists, weights)
        spread_m = self._rms_residual((x_est, y_est), anchors, dists)
        if spread_m <= 0.35:
            confidence = "high"
        elif spread_m <= 1.0:
            confidence = "medium"
        else:
            confidence = "low"

        return {
            "x_m": round(x_est, 2),
            "y_m": round(y_est, 2),
            "spread_m": round(spread_m, 2),
            "matched_landmarks": matched_labels,
            "confidence": confidence,
            "method": "least_squares_trilateration",
        }
