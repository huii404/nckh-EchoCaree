import csv
from collections import defaultdict
from pathlib import Path
import cv2
import sys

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "code"))

from vnd_currency.currency_recognizer import VNDCurrencyRecognizer

def run_matrix():
    rec = VNDCurrencyRecognizer(enable_ocr=False)
    rec._ensure_model()

    csv_path = REPO_ROOT / "train_data" / "raw" / "vnd_currency" / "splits.csv"
    rows = [r for r in csv.DictReader(open(csv_path, encoding="utf-8")) if r["split"] == "test"]

    matrix = defaultdict(lambda: defaultdict(int))
    total_per_cls = defaultdict(int)

    for r in rows:
        gt = r["denomination_vnd"]
        bgr = cv2.imread(r["filepath"])
        if bgr is None:
            continue
        total_per_cls[gt] += 1
        f_denom, f_conf, _ = rec.predict_fast_visual(bgr)
        matrix[gt][str(f_denom)] += 1

    print("\nConfusion Matrix on Test Split (Tight crops):")
    classes = sorted(total_per_cls.keys(), key=lambda x: int(x))
    header = f"{'GT/Pred':>8} | " + " | ".join(f"{c:>6}" for c in classes) + " | Acc%"
    print(header)
    print("-" * len(header))
    
    total_corr = 0
    total_samples = 0
    for gt in classes:
        corr = matrix[gt][gt]
        tot = total_per_cls[gt]
        total_corr += corr
        total_samples += tot
        acc = corr / tot * 100 if tot else 0
        row_str = f"{gt:>8} | " + " | ".join(f"{matrix[gt][c]:>6}" for c in classes) + f" | {acc:5.1f}% ({corr}/{tot})"
        print(row_str)

    print("-" * len(header))
    overall_acc = (total_corr / total_samples * 100) if total_samples else 0.0
    print(f"Overall Accuracy: {total_corr}/{total_samples} ({overall_acc:.1f}%)")

if __name__ == "__main__":
    run_matrix()
