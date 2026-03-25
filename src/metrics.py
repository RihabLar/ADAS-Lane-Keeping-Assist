'''
Role: Logging and evaluation.

What goes here:

CSV writer: one row per frame with detection flags, confidences, lateral offset.

Functions to compute evaluation metrics (accuracy, stability, error).

Output: CSV file + optional plots.

'''

import csv
import numpy as np

def evaluate(csv_path):
    frame_ids = []
    left_detected, right_detected = [], []
    left_conf, right_conf = [], []
    lat_offsets = []

    with open(csv_path, "r") as f:
        reader = csv.DictReader(f)
        for row in reader:
            frame_ids.append(int(row["frame_id"]))
            left_detected.append(int(row["left_detected"]))
            right_detected.append(int(row["right_detected"]))
            left_conf.append(float(row["left_conf"]))
            right_conf.append(float(row["right_conf"]))
            try:
                lat_offsets.append(float(row["lat_offset_m"]))
            except ValueError:
                pass  # skip NaN

    total_frames = len(frame_ids)
    acc_left = sum(left_detected) / total_frames
    acc_right = sum(right_detected) / total_frames
    avg_conf_left = np.mean(left_conf)
    avg_conf_right = np.mean(right_conf)
    stability = np.std(lat_offsets) if lat_offsets else float("nan")
    mean_offset = np.mean(lat_offsets) if lat_offsets else float("nan")

    print("=== Evaluation Summary ===")
    print(f"Frames: {total_frames}")
    print(f"Left detection accuracy:  {acc_left*100:.1f}%")
    print(f"Right detection accuracy: {acc_right*100:.1f}%")
    print(f"Avg left confidence:  {avg_conf_left:.2f}")
    print(f"Avg right confidence: {avg_conf_right:.2f}")
    print(f"Mean lateral offset:  {mean_offset:.3f} m")
    print(f"Stability (std offset): {stability:.3f} m")

if __name__ == "__main__":
    # Example usage
    evaluate("outputs/per_frame_hough.csv")
