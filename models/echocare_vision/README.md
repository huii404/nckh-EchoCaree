# EchoCare vision checkpoints

`echocare_merged_v2_best.pt` is the YOLOv8n candidate copied from the corrected 90-class fine-tune. It contains the 80 COCO classes followed by 9 VND denominations and the generic `pill` class. `app/config.py` selects it by default when present; `ECHOCARE_MODEL_PATH` can override it, and `models/echocare_vision/active.txt` takes precedence over the bundled default when no environment override is set.

Validation snapshot for this candidate:
- Combined held-out test: mAP50 0.440, mAP50-95 0.318.
- Specialist classes averaged mAP50 0.537; `pill` 0.393 and `50k` 0.115.
- On the same 496-image COCO replay test subset, merged model mAP50 was 0.424 versus 0.476 for the original COCO checkpoint.

The checkpoint is available for local EchoCare use, but these results are an early baseline and indicate weak classes. To return to the original detector, set `ECHOCARE_MODEL_PATH=models/echocare_vision/yolov8n-coco.pt`.

Model checkpoints are excluded from Git by `models/**/*.pt`; keep the source dataset and model license terms with any redistributed artifact.

## Optional relative depth model

EchoCare can optionally attach qualitative per-object depth using [Depth Anything V2](https://github.com/DepthAnything/Depth-Anything-V2) Small. Install a matching PyTorch/torchvision build, then `pip install -r requirements-depth.txt`; place its Small checkpoint at `models/depth_anything_v2/depth_anything_v2_vits.pth` and enable `ECHOCARE_DEPTH_ENABLED=true`. See the root README for frame interval/input-size settings. The Small checkpoint is Apache-2.0 upstream; the repository code and weights are not vendored here. Relative depth is not a metric distance or safe navigation measurement.
