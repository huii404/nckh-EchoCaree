"""
Lưu trữ nhật ký sự kiện WebSocket & Snapshot trạng thái cho Dashboard Demo / Trưng bày sản phẩm.
- Ghi nối tiếp (JSONL) từng mẫu cảm biến & sự kiện cảnh báo vào `train_data/raw/lifestyle_logs/`.
- Lưu và khôi phục snapshot trạng thái (`caregiver_state_snapshot.json`) khi khởi động lại server.
"""

import json
from datetime import datetime
from pathlib import Path
from typing import Dict, Any, List, Optional


class DemoEventLogger:
    def __init__(self, log_dir: Path):
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.snapshot_path = self.log_dir / "caregiver_state_snapshot.json"

    def _today_log_file(self) -> Path:
        date_str = datetime.now().strftime("%Y-%m-%d")
        return self.log_dir / f"ws_events_{date_str}.jsonl"

    def log_event(self, channel: str, payload: Any, response: Optional[Dict[str, Any]] = None) -> None:
        """Ghi 1 dòng JSONL vào file log theo ngày."""
        record = {
            "logged_at": datetime.now().isoformat(),
            "channel": channel,
            "payload": payload,
            "response": response,
        }
        with self._today_log_file().open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    def read_recent_logs(self, limit: int = 50) -> List[Dict[str, Any]]:
        """Đọc N dòng log gần nhất trong ngày để kiểm tra hoặc xuất báo cáo demo."""
        log_file = self._today_log_file()
        if not log_file.exists():
            return []
        lines = log_file.read_text(encoding="utf-8").splitlines()
        recent = lines[-max(1, limit):]
        parsed: List[Dict[str, Any]] = []
        for line in recent:
            try:
                parsed.append(json.loads(line))
            except json.JSONDecodeError:
                continue
        return parsed

    def save_snapshot(self, state: Dict[str, Any], total_steps: int) -> None:
        """Lưu trạng thái Dashboard ra file JSON để không bị mất khi tắt server."""
        data = {
            "saved_at": datetime.now().isoformat(),
            "total_steps": total_steps,
            "caregiver_state": state,
        }
        self.snapshot_path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")

    def load_snapshot(self) -> Optional[Dict[str, Any]]:
        """Khôi phục trạng thái Dashboard đã lưu trước đó (nếu có)."""
        if not self.snapshot_path.exists():
            return None
        try:
            return json.loads(self.snapshot_path.read_text(encoding="utf-8"))
        except Exception:
            return None
