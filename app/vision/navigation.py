from __future__ import annotations

import re
import unicodedata
from typing import Any


OBJECT_ALIASES = {
    "sofa": "couch", "ghe sofa": "couch", "xe hoi": "car", "oto": "car",
    "xe dap": "bicycle", "dien thoai": "cell phone", "di dong": "cell phone",
    "ly": "cup", "chai nuoc": "bottle", "ba lo": "backpack", "tui xach": "handbag",
    "cho": "dog", "meo": "cat", "ban": "dining table", "cay": "potted plant",
    "thuoc": "pill", "thuoc vien": "pill", "vien thuoc": "pill",
    "tien 1k": "1k", "tien 2k": "2k", "tien 5k": "5k", "tien 10k": "10k",
    "tien 20k": "20k", "tien 50k": "50k", "tien 100k": "100k",
    "tien 200k": "200k", "tien 500k": "500k",
    "1 nghin": "1k", "2 nghin": "2k", "5 nghin": "5k",
    "10 nghin": "10k", "20 nghin": "20k", "50 nghin": "50k",
    "100 nghin": "100k", "200 nghin": "200k", "500 nghin": "500k",
    "tien 1 nghin": "1k", "tien 2 nghin": "2k", "tien 5 nghin": "5k",
    "tien 10 nghin": "10k", "tien 20 nghin": "20k", "tien 50 nghin": "50k",
    "tien 100 nghin": "100k", "tien 200 nghin": "200k", "tien 500 nghin": "500k",
    "1 nghin dong": "1k", "2 nghin dong": "2k", "5 nghin dong": "5k",
    "10 nghin dong": "10k", "20 nghin dong": "20k", "50 nghin dong": "50k",
    "100 nghin dong": "100k", "200 nghin dong": "200k", "500 nghin dong": "500k",
}

LABELS_VI = {
    "person":"người", "bicycle":"xe đạp", "car":"ô tô", "motorcycle":"xe máy",
    "airplane":"máy bay", "bus":"xe buýt", "train":"tàu hỏa", "truck":"xe tải",
    "boat":"thuyền", "traffic light":"đèn giao thông", "fire hydrant":"trụ cứu hỏa",
    "stop sign":"biển dừng", "parking meter":"đồng hồ đỗ xe", "bench":"ghế băng",
    "bird":"chim", "cat":"mèo", "dog":"chó", "horse":"ngựa", "sheep":"cừu",
    "cow":"bò", "elephant":"voi", "bear":"gấu", "zebra":"ngựa vằn", "giraffe":"hươu cao cổ",
    "backpack":"ba lô", "umbrella":"ô", "handbag":"túi xách", "tie":"cà vạt",
    "suitcase":"va li", "frisbee":"đĩa ném", "skis":"ván trượt tuyết", "snowboard":"ván trượt tuyết",
    "sports ball":"bóng", "kite":"diều", "baseball bat":"gậy bóng chày",
    "baseball glove":"găng bóng chày", "skateboard":"ván trượt", "surfboard":"ván lướt sóng",
    "tennis racket":"vợt tennis", "bottle":"chai", "wine glass":"ly rượu", "cup":"cốc",
    "fork":"nĩa", "knife":"dao", "spoon":"thìa", "bowl":"bát", "banana":"chuối",
    "apple":"táo", "sandwich":"bánh mì kẹp", "orange":"cam", "broccoli":"bông cải xanh",
    "carrot":"cà rốt", "hot dog":"bánh hot dog", "pizza":"pizza", "donut":"bánh vòng",
    "cake":"bánh kem", "chair":"ghế", "couch":"ghế sofa", "potted plant":"cây cảnh",
    "bed":"giường", "dining table":"bàn ăn", "toilet":"bồn cầu", "tv":"tivi",
    "laptop":"máy tính xách tay", "mouse":"chuột máy tính", "remote":"điều khiển",
    "keyboard":"bàn phím", "cell phone":"điện thoại", "microwave":"lò vi sóng",
    "oven":"lò nướng", "toaster":"máy nướng bánh", "sink":"bồn rửa", "refrigerator":"tủ lạnh",
    "book":"sách", "clock":"đồng hồ", "vase":"bình hoa", "scissors":"kéo",
    "teddy bear":"gấu bông", "hair drier":"máy sấy tóc", "toothbrush":"bàn chải đánh răng",
    "1k":"tờ 1 nghìn đồng", "2k":"tờ 2 nghìn đồng", "5k":"tờ 5 nghìn đồng",
    "10k":"tờ 10 nghìn đồng", "20k":"tờ 20 nghìn đồng", "50k":"tờ 50 nghìn đồng",
    "100k":"tờ 100 nghìn đồng", "200k":"tờ 200 nghìn đồng", "500k":"tờ 500 nghìn đồng", "pill":"thuốc viên",
}


def _normalize(text: str) -> str:
    decomposed = unicodedata.normalize("NFD", text.casefold().replace("đ", "d"))
    ascii_text = "".join(char for char in decomposed if unicodedata.category(char) != "Mn")
    return re.sub(r"[^a-z0-9 ]+", " ", ascii_text).strip()


def clean_target_phrase(text: str) -> str:
    """Remove common Vietnamese voice-command prefixes for concise guidance."""
    words = text.strip().split()
    normalized = _normalize(text)
    prefixes = ("cho toi tim ", "tim giup toi ", "hay tim ", "tim giup ", "tim ", "hay ")
    for prefix in prefixes:
        if normalized.startswith(prefix):
            count = len(prefix.split())
            return " ".join(words[count:]).strip() or text.strip()
    return text.strip()


def horizontal_region(center_x: float, frame_width: float) -> str:
    if frame_width <= 0:
        return "unknown"
    ratio = center_x / frame_width
    if ratio < 0.38:
        return "left"
    if ratio > 0.62:
        return "right"
    return "center"


def choose_guidance(detections: list[dict[str, Any]], target: str) -> dict[str, Any]:
    query = _normalize(target)
    prefixes = ("tim giup toi ", "hay tim ", "tim giup ", "tim ", "mot ", "cai ", "con ")
    while True:
        prefix = next((item for item in prefixes if query.startswith(item)), None)
        if prefix is None:
            break
        query = query[len(prefix):]
    query = OBJECT_ALIASES.get(query, query)
    candidates = []
    for detection in detections:
        labels = {_normalize(detection.get("label", "")), _normalize(detection.get("label_vi", ""))}
        if any(query and (query == label or (len(query) >= 3 and query in label)) for label in labels):
            candidates.append(detection)
    if not candidates:
        return {"state": "not_found", "target": target,
                "message": f"Chưa thấy {target}. Hãy quét camera từ từ."}

    item = max(candidates, key=lambda item: item["bbox"][2] - item["bbox"][0])
    if not item.get("confirmed", False):
        label = item.get("label_vi", target)
        return {"state": "confirming", "target": target, "track_id": item.get("track_id"),
                "message": f"Đang xác nhận {label}. Giữ camera ổn định."}

    label = item.get("label_vi", target)
    region = item.get("region")
    if region == "center":
        direction, message = "stop_and_check", f"Đã tìm thấy {label} ở giữa khung hình. Dừng lại và giữ camera ổn định để kiểm tra."
    elif region == "left":
        direction, message = "look_left", f"Đã tìm thấy {label} bên trái khung hình. Hướng camera nhẹ sang trái để nhìn rõ hơn."
    elif region == "right":
        direction, message = "look_right", f"Đã tìm thấy {label} bên phải khung hình. Hướng camera nhẹ sang phải để nhìn rõ hơn."
    else:
        return {"state": "uncertain", "target": target,
                "message": "Chưa xác định được hướng vật thể. Hãy giữ camera ổn định."}
    return {"state": "found", "target": target, "direction": direction, "message": message,
            "track_id": item.get("track_id"), "confidence": item.get("confidence")}


