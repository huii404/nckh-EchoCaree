"""Demo floor-plan dead reckoning and collision checks, independent of camera detections.

The device compass heading is used as the direction of each detected step. This
assumes the phone is carried aligned with the travel direction; it does not
estimate a user's body heading or intent and can drift when the phone is rotated.
"""

import math


def advance_pose(map_data, pose, steps, heading_deg, stride_m=0.65):
    width = float(map_data["room_size_m"]["width"])
    length = float(map_data["room_size_m"]["length"])
    x, y = pose
    radians = math.radians(heading_deg)
    target = (x + steps * stride_m * math.sin(radians), y + steps * stride_m * math.cos(radians))
    segments = map_data.get("walls", [])
    radius = 0.22

    def distance_to_segment(point, start, end):
        ax, ay = start
        bx, by = end
        dx, dy = bx - ax, by - ay
        t = max(0.0, min(1.0, ((point[0] - ax) * dx + (point[1] - ay) * dy) / max(dx * dx + dy * dy, 1e-9)))
        return math.hypot(point[0] - ax - t * dx, point[1] - ay - t * dy)

    distance = math.dist(pose, target)
    samples = max(1, math.ceil(distance / 0.08))
    current = pose
    for index in range(1, samples + 1):
        candidate = (x + (target[0] - x) * index / samples, y + (target[1] - y) * index / samples)
        if not (radius <= candidate[0] <= width - radius and radius <= candidate[1] <= length - radius):
            return current, "Tường biên"
        for wall in segments:
            if wall.get("collidable") is False:
                continue
            if distance_to_segment(candidate, wall["from_m"], wall["to_m"]) < radius + float(wall.get("thickness_m", 0.12)) / 2:
                return current, wall.get("label", "Tường")
        for fixture in map_data.get("fixtures", []):
            if fixture.get("collidable") is False:
                continue
            fx, fy = fixture["position_m"]
            if fixture.get("shape") == "circle":
                blocked = math.dist(candidate, (fx, fy)) < radius + float(fixture["radius_m"])
            else:
                half_w = float(fixture["width_m"]) / 2
                half_l = float(fixture["length_m"]) / 2
                blocked = abs(candidate[0] - fx) < radius + half_w and abs(candidate[1] - fy) < radius + half_l
            if blocked:
                return current, fixture.get("label", "Đồ nội thất")
        current = candidate
    return current, None
