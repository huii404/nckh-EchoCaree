import sys
import csv
import random
from pathlib import Path
import cv2
import torch
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "code"))

from vnd_currency.currency_recognizer import VNDCurrencyRecognizer

def test_currency():
    csv_path = REPO_ROOT / "train_data" / "raw" / "vnd_currency" / "splits.csv"
    if not csv_path.exists():
        print("splits.csv not found!")
        return

    with open(csv_path, "r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    print(f"Total rows in splits.csv: {len(rows)}")
    test_rows = [r for r in rows if r["split"] == "test"]
    print(f"Total test rows: {len(test_rows)}")

    # Test recognizer with OCR disabled to evaluate pure CNN
    rec_no_ocr = VNDCurrencyRecognizer(enable_ocr=False)
    rec_no_ocr._ensure_model()
    print("Classes in model:", rec_no_ocr._class_names)

    random.seed(42)
    sampled = random.sample(test_rows, min(50, len(test_rows)))

    correct_cnn = 0
    conf_list = []
    margin_list = []

    for r in sampled:
        img_p = REPO_ROOT / r["filepath"]
        if not img_p.exists():
            img_p = Path(r["filepath"])
        bgr = cv2.imread(str(img_p))
        if bgr is None:
            continue
        gt = int(r["denomination_vnd"])
        res = rec_no_ocr.predict(bgr)
        pred = res.get("denomination_vnd")
        conf = float(res.get("confidence") or 0.0)
        # also get fast visual
        f_denom, f_conf, f_margin = rec_no_ocr.predict_fast_visual(bgr)
        conf_list.append(f_conf)
        margin_list.append(f_margin)
        ok = (pred == gt)
        if ok:
            correct_cnn += 1
        print(f"GT: {gt:>6} | Pred: {str(pred):>6} | f_conf: {f_conf:.3f} | f_margin: {f_margin:.3f} | OK: {ok}")

    print(f"\nPure CNN Accuracy on tightly cropped test set: {correct_cnn}/{len(sampled)} ({correct_cnn/len(sampled)*100:.1f}%)")
    print(f"Average f_conf: {np.mean(conf_list):.3f}, Average f_margin: {np.mean(margin_list):.3f}")

    # Now test with OCR enabled (if paddleocr available)
    print("\n--- Now testing with default VNDCurrencyRecognizer (with OCR / gating) ---")
    rec_default = VNDCurrencyRecognizer(enable_ocr=True)
    correct_def = 0
    rejected_count = 0
    for r in sampled[:15]:
        img_p = REPO_ROOT / r["filepath"]
        if not img_p.exists():
            img_p = Path(r["filepath"])
        bgr = cv2.imread(str(img_p))
        gt = int(r["denomination_vnd"])
        res = rec_default.predict(bgr)
        pred = res.get("denomination_vnd")
        prompt = res.get("voice_prompt")
        ok = (pred == gt)
        if ok:
            correct_def += 1
        if pred is None:
            rejected_count += 1
        print(f"GT: {gt:>6} | Pred: {str(pred):>6} | OCR: {res.get('ocr_digits')} | Prompt: {prompt[:40]}... | OK: {ok}")

    print(f"Default Recognizer Result on 15 samples: Correct={correct_def}, Rejected={rejected_count}")

if __name__ == "__main__":
    test_currency()
