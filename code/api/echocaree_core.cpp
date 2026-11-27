#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <deque>
#include <mutex>
#include <vector>

#ifdef _WIN32
#define EXPORT __declspec(dllexport)
#else
#define EXPORT
#endif

extern "C" {

// ============================================================================
// 1. Fast Sensor Signal Processor (EMA + Step Counter + 2-Phase Fall Detector)
// ============================================================================
struct SensorState {
    double ema_alpha;
    double step_peak_threshold;
    double step_reset_threshold;
    double min_step_interval_sec;
    double fall_impact_threshold;
    double fall_stillness_window_sec;
    double fall_max_window_sec;

    double ema_mag;
    int initialized;
    int step_armed;
    int64_t total_steps;
    double last_step_ts;
    double last_sample_ts;

    double impact_ts;
    double stillness_start_ts;
    int fall_suspected;
};

EXPORT void sensor_init(
    SensorState* st,
    double ema_alpha,
    double step_peak_threshold,
    double step_reset_threshold,
    double min_step_interval_sec,
    double fall_impact_threshold,
    double fall_stillness_window_sec,
    double fall_max_window_sec
) {
    if (!st) return;
    st->ema_alpha = ema_alpha;
    st->step_peak_threshold = step_peak_threshold;
    st->step_reset_threshold = step_reset_threshold;
    st->min_step_interval_sec = min_step_interval_sec;
    st->fall_impact_threshold = fall_impact_threshold;
    st->fall_stillness_window_sec = fall_stillness_window_sec;
    st->fall_max_window_sec = fall_max_window_sec;

    st->ema_mag = 9.80665;
    st->initialized = 0;
    st->step_armed = 1;
    st->total_steps = 0;
    st->last_step_ts = -1e9;
    st->last_sample_ts = -1e9;
    st->impact_ts = -1e9;
    st->stillness_start_ts = -1e9;
    st->fall_suspected = 0;
}

EXPORT int64_t sensor_process_batch(
    SensorState* st,
    const double* ax,
    const double* ay,
    const double* az,
    const double* timestamps,
    int n
) {
    if (!st || !ax || !ay || !az || !timestamps || n <= 0) {
        return st ? st->total_steps : 0;
    }

    const double gravity = 9.80665;
    const double stillness_tol = 1.8;

    for (int i = 0; i < n; ++i) {
        double x = ax[i], y = ay[i], z = az[i], ts = timestamps[i];
        if (!std::isfinite(x) || !std::isfinite(y) || !std::isfinite(z) || !std::isfinite(ts)) {
            continue;
        }

        double dt = (st->last_sample_ts < -1e8) ? 0.1 : (ts - st->last_sample_ts);
        st->last_sample_ts = ts;

        double raw_mag = std::sqrt(x * x + y * y + z * z);
        if (st->ema_alpha >= 1.0) {
            st->ema_mag = raw_mag;
            st->initialized = 1;
        } else if (!st->initialized || dt > 1.0) {
            st->ema_mag = raw_mag;
            st->initialized = 1;
        } else {
            double dt_clamped = std::min(std::max(dt, 0.01), 0.30);
            double alpha_eff = 1.0 - std::pow(1.0 - st->ema_alpha, dt_clamped / 0.1);
            st->ema_mag = alpha_eff * raw_mag + (1.0 - alpha_eff) * st->ema_mag;
        }

        bool is_impact = (raw_mag >= st->fall_impact_threshold);

        // Step detection with hysteresis + refractory period
        if (!is_impact && st->step_armed && st->ema_mag >= st->step_peak_threshold) {
            if ((ts - st->last_step_ts) >= st->min_step_interval_sec) {
                st->total_steps += 1;
                st->last_step_ts = ts;
                st->step_armed = 0;
            }
        } else if (st->ema_mag <= st->step_reset_threshold) {
            st->step_armed = 1;
        }

        // 2-phase fall detection: high impact followed by short stillness
        if (raw_mag >= st->fall_impact_threshold) {
            st->impact_ts = ts;
            st->stillness_start_ts = -1e9;
        } else if (st->impact_ts > -1e8) {
            double dt_impact = ts - st->impact_ts;
            if (dt_impact > st->fall_max_window_sec) {
                st->impact_ts = -1e9;
                st->stillness_start_ts = -1e9;
            } else if (std::fabs(raw_mag - gravity) <= stillness_tol) {
                if (st->stillness_start_ts < -1e8) {
                    st->stillness_start_ts = ts;
                } else if ((ts - st->stillness_start_ts) >= st->fall_stillness_window_sec) {
                    st->fall_suspected = 1;
                }
            } else {
                st->stillness_start_ts = -1e9;
            }
        }
    }
    return st->total_steps;
}

// ============================================================================
// 2. Fast Depth ROI Core Median (O(N) via std::nth_element)
// ============================================================================
EXPORT float depth_roi_median(
    const float* depth_map,
    int width,
    int height,
    int x1,
    int y1,
    int x2,
    int y2,
    float core_ratio
) {
    if (!depth_map || width <= 0 || height <= 0) return -1.0f;
    if (core_ratio <= 0.0f || core_ratio > 1.0f) core_ratio = 0.35f;

    int bx1 = std::max(0, std::min(x1, width - 1));
    int by1 = std::max(0, std::min(y1, height - 1));
    int bx2 = std::max(bx1 + 1, std::min(x2, width));
    int by2 = std::max(by1 + 1, std::min(y2, height));

    int bw = bx2 - bx1;
    int bh = by2 - by1;
    int cw = std::max(1, static_cast<int>(bw * core_ratio));
    int ch = std::max(1, static_cast<int>(bh * core_ratio));

    int cx1 = bx1 + (bw - cw) / 2;
    int cy1 = by1 + (bh - ch) / 2;
    int cx2 = std::min(width, cx1 + cw);
    int cy2 = std::min(height, cy1 + ch);

    std::vector<float> vals;
    vals.reserve(static_cast<size_t>((cx2 - cx1) * (cy2 - cy1)));

    for (int y = cy1; y < cy2; ++y) {
        const float* row = depth_map + static_cast<size_t>(y) * width;
        for (int x = cx1; x < cx2; ++x) {
            float v = row[x];
            if (std::isfinite(v) && v > 0.0f) {
                vals.push_back(v);
            }
        }
    }

    if (vals.empty()) return -1.0f;
    size_t mid = vals.size() / 2;
    std::nth_element(vals.begin(), vals.begin() + mid, vals.end());
    float m = vals[mid];
    if (vals.size() % 2 == 0) {
        auto max_left = std::max_element(vals.begin(), vals.begin() + mid);
        m = 0.5f * (m + *max_left);
    }
    return m;
}

// ============================================================================
// 3. Priority-Based Traffic Controller (Backpressure & Latest-Frame-Only)
// ============================================================================
struct Packet {
    int lane;
    int64_t frame_id;
    std::vector<uint8_t> payload;
};

struct TrafficController {
    std::mutex mtx;
    int cam_capacity;
    int interactive_capacity;

    std::deque<Packet> sos_q;
    std::deque<Packet> inter_q;
    std::deque<Packet> cam_q;

    int64_t dropped_cam = 0;
    int64_t dropped_inter = 0;
    int64_t total_pushed = 0;
};

EXPORT void* tc_create(int cam_capacity, int interactive_capacity) {
    auto* tc = new TrafficController();
    tc->cam_capacity = std::max(1, cam_capacity);
    tc->interactive_capacity = std::max(1, interactive_capacity);
    return tc;
}

EXPORT void tc_destroy(void* handle) {
    delete static_cast<TrafficController*>(handle);
}

EXPORT int tc_push(
    void* handle,
    int lane,
    int64_t frame_id,
    const uint8_t* data,
    int len
) {
    if (!handle || len < 0) return -1;
    auto* tc = static_cast<TrafficController*>(handle);

    Packet pkt;
    pkt.lane = lane;
    pkt.frame_id = frame_id;
    if (data && len > 0) {
        pkt.payload.assign(data, data + len);
    }

    std::lock_guard<std::mutex> lock(tc->mtx);
    tc->total_pushed += 1;

    if (lane == 0) {
        // Lane 0 (SOS): never drop
        tc->sos_q.push_back(std::move(pkt));
        return 0;
    } else if (lane == 1) {
        // Lane 1 (Interactive): bounded, drop oldest if saturated
        if (static_cast<int>(tc->inter_q.size()) >= tc->interactive_capacity) {
            tc->inter_q.pop_front();
            tc->dropped_inter += 1;
        }
        tc->inter_q.push_back(std::move(pkt));
        return 0;
    } else {
        // Lane 2 (Camera BG): Latest-Frame-Only ring buffer
        if (static_cast<int>(tc->cam_q.size()) >= tc->cam_capacity) {
            tc->cam_q.pop_front();
            tc->dropped_cam += 1;
        }
        tc->cam_q.push_back(std::move(pkt));
        return 0;
    }
}

EXPORT int tc_pop(
    void* handle,
    int* out_lane,
    int64_t* out_frame_id,
    uint8_t* out_buf,
    int buf_cap,
    int* out_len
) {
    if (!handle) return -1;
    auto* tc = static_cast<TrafficController*>(handle);

    std::lock_guard<std::mutex> lock(tc->mtx);
    std::deque<Packet>* target = nullptr;
    if (!tc->sos_q.empty()) {
        target = &tc->sos_q;
    } else if (!tc->inter_q.empty()) {
        target = &tc->inter_q;
    } else if (!tc->cam_q.empty()) {
        target = &tc->cam_q;
    }

    if (!target) return 0;

    const Packet& front = target->front();
    const int required_len = static_cast<int>(front.payload.size());
    if (out_len) *out_len = required_len;
    if (buf_cap < required_len) return -2;

    Packet pkt = std::move(target->front());
    target->pop_front();

    if (out_lane) *out_lane = pkt.lane;
    if (out_frame_id) *out_frame_id = pkt.frame_id;
    int copy_len = static_cast<int>(pkt.payload.size());
    if (out_len) *out_len = copy_len;
    if (out_buf && buf_cap > 0 && copy_len > 0) {
        int n = std::min(buf_cap, copy_len);
        std::memcpy(out_buf, pkt.payload.data(), static_cast<size_t>(n));
    }
    return 1;
}

EXPORT void tc_stats(
    void* handle,
    int64_t* out_sos_queued,
    int64_t* out_inter_queued,
    int64_t* out_cam_queued,
    int64_t* out_dropped_cam,
    int64_t* out_dropped_inter,
    int64_t* out_total_pushed
) {
    if (!handle) return;
    auto* tc = static_cast<TrafficController*>(handle);
    std::lock_guard<std::mutex> lock(tc->mtx);
    if (out_sos_queued) *out_sos_queued = static_cast<int64_t>(tc->sos_q.size());
    if (out_inter_queued) *out_inter_queued = static_cast<int64_t>(tc->inter_q.size());
    if (out_cam_queued) *out_cam_queued = static_cast<int64_t>(tc->cam_q.size());
    if (out_dropped_cam) *out_dropped_cam = tc->dropped_cam;
    if (out_dropped_inter) *out_dropped_inter = tc->dropped_inter;
    if (out_total_pushed) *out_total_pushed = tc->total_pushed;
}

}  // extern "C"
