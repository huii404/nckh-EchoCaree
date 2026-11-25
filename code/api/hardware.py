"""
Tự động kiểm tra cấu hình phần cứng (GPU rời CUDA, Apple MPS, iGPU DirectML, hoặc CPU-only)
và tối ưu số luồng tính toán để các model AI tận dụng tối đa tài nguyên sẵn có.
"""

from __future__ import annotations

import os
from typing import Any, Dict, Optional

_CACHED_HW_PROFILE: Optional[Dict[str, Any]] = None


def detect_hardware_profile(configure_threads: bool = True) -> Dict[str, Any]:
    """
    Phát hiện phần cứng tốt nhất hiện có trên máy:
    - GPU rời NVIDIA (CUDA) -> ưu tiên `cuda`, hỗ trợ FP16.
    - Apple Silicon (MPS) -> `mps`.
    - Windows iGPU (DirectML qua `torch_directml` hoặc ONNXRuntime DML nếu có) -> ghi nhận `igpu_dml`.
    - Chỉ có CPU -> cấu hình số luồng PyTorch hợp lý để tránh nghẽn FastAPI/PaddleOCR.
    """
    global _CACHED_HW_PROFILE
    if _CACHED_HW_PROFILE is not None:
        return dict(_CACHED_HW_PROFILE)

    cpu_count = os.cpu_count() or 2
    optimal_threads = max(1, min(cpu_count - 1, 6)) if cpu_count > 2 else cpu_count

    torch_device = "cpu"
    stt_device = "cpu"
    accelerator = "cpu"
    gpu_name: Optional[str] = None
    fp16_supported = False

    try:
        import torch

        if torch.cuda.is_available():
            torch_device = "cuda"
            stt_device = "cuda"
            accelerator = "cuda_gpu"
            gpu_name = torch.cuda.get_device_name(0)
            fp16_supported = True
        elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            torch_device = "mps"
            accelerator = "apple_mps"
            gpu_name = "Apple Silicon MPS"
        else:
            # Kiểm tra iGPU/DirectML trên Windows nếu đã cài `torch_directml` hoặc `onnxruntime-directml`
            try:
                import torch_directml  # type: ignore

                _ = torch_directml.device()
                accelerator = "igpu_directml"
                gpu_name = "DirectML GPU/iGPU"
            except Exception:
                try:
                    import onnxruntime as ort  # type: ignore

                    if "DmlExecutionProvider" in ort.get_available_providers():
                        accelerator = "igpu_onnx_dml"
                        gpu_name = "ONNX DirectML iGPU"
                except Exception:
                    pass

            if configure_threads:
                try:
                    torch.set_num_threads(optimal_threads)
                except Exception:
                    pass
    except Exception:
        pass

    _CACHED_HW_PROFILE = {
        "torch_device": torch_device,
        "stt_device": stt_device,
        "accelerator": accelerator,
        "gpu_name": gpu_name,
        "cpu_count": cpu_count,
        "cpu_threads": optimal_threads,
        "fp16_supported": fp16_supported,
    }
    return dict(_CACHED_HW_PROFILE)
