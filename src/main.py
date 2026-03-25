'''
Role: main run file.

Lane Keep Assist (LKA) - Main Pipeline

This script processes driving videos to detect and annotate lane boundaries,
computing left/right detection status, confidence scores, and vehicle metrics.

Usage:
    python src/main.py data/ideo.mp4
'''
# Process video pipeline
'''
1. Perspective transform → bird’s‑eye view     | warp.py
2. Preprocessing: color threshold to get lane pixels | preprocess.py
3. Histogram + sliding windows to extract lane centers | lane_fit.py
4. Polynomial fitting | lane_fit.py
5. Evaluate polynomial for smooth lane curves | lane.py
5. Curvature and lateral offset | lane_fit.py
6. Temporal smoothing - fallback to previous if detection fails | temporal.py
7. Confidence and detection flags | lane_fit.py
8. Project back + HUD (Heads-Up-Display) overlay + CSV | overlay.py
10. Write outputs
11. Show progress
12. Debug visualization
13. Cleanup
'''

import cv2
import csv
import os
import sys
import numpy as np
from preprocess import hsv_threshold
from warp import get_warp_matrices, warp_image
from lane_fit import (detect_lanes, fit_polynomial, evaluate_polynomial,
                      curvature_radius, lateral_offset)
from temporal import LaneMemory, Smoother
from overlay import draw_lane_overlay, draw_hud, draw_steering_indicator, draw_lane_lines
import time
import numpy as np

offsets = []
frame_times = []
detections = []  # store (left_detected, right_detected)

def count_flickers(seq):
    """Count how many times detection disappears and reappears."""
    flickers = 0
    for i in range(1, len(seq) - 1):
        if seq[i-1] and not seq[i] and seq[i+1]:
            flickers += 1
    return flickers



def process_video(video_path,
                  src_points=None,
                  out_csv="outputs/per_frame.csv",
                  out_video="outputs/annotated.mp4",
                  show_debug=False):
    """
    Main pipeline for lane detection and annotation.

    Args:
        video_path: Path to input video
        src_points: 4 source points for perspective transform (optional)
        out_csv: Output CSV path
        out_video: Output video path
        show_debug: Show debug windows

    Returns:
        None
    """
    print(f"Opening video: {video_path}")
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"Cannot open video: {video_path}")
        return

    os.makedirs("outputs", exist_ok=True)

    # Get video properties
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    print(f"Video: {w}x{h} @ {fps:.1f} fps, {total_frames} frames")

    # Video writer (output at 640x480 to match processing size)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(out_video, fourcc, fps, (640, 480))

    # CSV writer
    csvfile = open(out_csv, "w", newline="")
    writer_csv = csv.writer(csvfile)
    writer_csv.writerow(["frame_id", "left_detected", "right_detected",
                         "left_conf", "right_conf", "lat_offset_m",
                         "curvature_m", "steering_angle_deg"])

    # Initialize temporal smoothing
    lane_memory = LaneMemory()

    # Get perspective transform matrices
    M, Minv = get_warp_matrices(src_points, dst_size=(640, 480))

    frame_id = 0

    smoother_left = Smoother(alpha=0.9)
    smoother_right = Smoother(alpha=0.9)


    print("Processing frames...")

    while True:
        ret, frame = cap.read()
        if not ret or frame is None:
            break

        start_time = time.perf_counter()

        # Resize to 640x480 (src_points are calibrated for this size)
        frame = cv2.resize(frame, (640, 480))

        # 1. Perspective transform
        warped = warp_image(frame, M, size=(640, 480))

        # 2. Preprocessing - HSV thresholding
        mask = hsv_threshold(warped)

        # 3. Lane detection - sliding window search
        state, mask_viz = detect_lanes(mask)

        # 4. Temporal smoothing - fallback to previous if detection fails
        left_x, right_x = lane_memory.update_and_fallback(state.left_x, state.right_x)
        
        # Update state with fallback values
        state.left_x = left_x
        state.right_x = right_x

        # Check minimum points
        min_length = min(len(left_x), len(right_x))

        if min_length < 3:
            # Not enough points - skip frame visualization but write to CSV
            print(f"Frame {frame_id}: Insufficient points (left={len(left_x)}, right={len(right_x)})")

            writer_csv.writerow([
                frame_id, 0, 0, 0.0, 0.0, "nan", "nan", "nan"
            ])

            # Draw HUD showing no detection
            result = draw_hud(frame, False, False, 0.0, 0.0)
            writer.write(result)

            if show_debug:
                cv2.imshow("Original", frame)
                cv2.imshow("Warped", warped)
                cv2.imshow("Mask", mask)
                cv2.imshow("Sliding Windows", mask_viz)
                cv2.imshow("Result", result)
                if cv2.waitKey(30) & 0xFF == ord('q'):
                    break

            frame_id += 1
            continue

        # 5. Polynomial fitting

        ploty_fit = np.array([480 - i * 40 for i in range(min_length)])
        left_fit = fit_polynomial(left_x[:min_length], ploty_fit)
        right_fit = fit_polynomial(right_x[:min_length], ploty_fit)

        # Smooth polynomial coefficients
        if left_fit is not None:
            left_fit = smoother_left.smooth(left_fit)
        if right_fit is not None:
            right_fit = smoother_right.smooth(right_fit)


        if left_fit is None or right_fit is None:
            print(f"Frame {frame_id}: Polynomial fit failed")
            writer_csv.writerow([
                frame_id, 0, 0, 0.0, 0.0, "nan", "nan", "nan"
            ])
            writer.write(frame)
            frame_id += 1
            continue

        # 6. Evaluate polynomial for smooth lane curves
        # Use detected range with dense points for smooth visualization
        y_min = 480
        y_max = 200
        ploty = np.linspace(y_min, y_max, num=50)  # 50 points for smooth curve
        left_fitx = evaluate_polynomial(left_fit, ploty)
        right_fitx = evaluate_polynomial(right_fit, ploty)

        # Clip to image bounds
        left_fitx = np.clip(left_fitx, 0, 639)
        right_fitx = np.clip(right_fitx, 0, 639)

        # 7. Compute metrics
        y_eval = 480
        left_curv = curvature_radius(left_fit, y_eval)
        right_curv = curvature_radius(right_fit, y_eval)
        avg_curvature = (left_curv + right_curv) / 2

        # Lateral offset
        left_base = left_fitx[-1] if len(left_fitx) > 0 else 320
        right_base = right_fitx[-1] if len(right_fitx) > 0 else 320
        offset = lateral_offset(left_base, right_base, 320)
        offsets.append(offset if not np.isnan(offset) else 0.0)
        detections.append((state.left_detected, state.right_detected))

        # Steering angle
        steering_angle = np.arctan(offset / max(avg_curvature, 1)) * 180 / np.pi

        # 8. Update confidence based on actual detection
        state.left_confidence = min(1.0, len(left_x) / 12)   # 12 is the maximum number of points needed for full confidence.
        state.right_confidence = min(1.0, len(right_x) / 12) # 12 is the maximum number of points needed for full confidence.
        state.left_detected = state.left_confidence >= 0.25   # 0.25 is for the minimum confidence score to be considered as detected.
        state.right_detected = state.right_confidence >= 0.25   

        # 9. Visualization (alpha=0.5 for stronger green overlay like temp.py)
        result = draw_lane_overlay(frame, left_fitx, right_fitx, ploty, Minv, alpha=0.5)
        result = draw_lane_lines(result, left_fitx, right_fitx, ploty, Minv,
                                 state.left_detected, state.right_detected)
        result = draw_steering_indicator(result, steering_angle)
        result = draw_hud(result, state.left_detected, state.right_detected,
                         state.left_confidence, state.right_confidence,
                         avg_curvature, offset, steering_angle)
        

        # 10. Write outputs
        writer.write(result)

        writer_csv.writerow([
            frame_id,
            int(state.left_detected),
            int(state.right_detected),
            f"{state.left_confidence:.3f}",
            f"{state.right_confidence:.3f}",
            f"{offset:.3f}" if not np.isnan(offset) else "nan",
            f"{avg_curvature:.1f}" if not np.isinf(avg_curvature) else "inf",
            f"{steering_angle:.2f}" if not np.isnan(steering_angle) else "nan"
        ])

        # Show progress
        if frame_id % 30 == 0:
            print(f"Processed {frame_id}/{total_frames} frames "
                  f"(L:{state.left_detected} R:{state.right_detected})")

        # Debug visualization
        if show_debug:
            cv2.imshow("Original", frame)
            cv2.imshow("Warped", warped)
            cv2.imshow("Mask", mask)
            cv2.imshow("Sliding Windows", mask_viz)
            cv2.imshow("Result", result)

            if cv2.waitKey(30) & 0xFF == ord('q'):
                break
        end_time = time.perf_counter()
        frame_times.append(end_time - start_time)

        frame_id += 1

    print("\n Quality Metrics Summary")

    if offsets:
        print(f"Temporal stability (std-dev of offset): {np.std(offsets):.3f} m")

    if frame_times:
        print(f"Average latency per frame: {np.mean(frame_times)*1000:.1f} ms")

    # Detection accuracy requires ground truth labels to compare against.
    # For now, you can at least report detection rate:
    det_rate_left = np.mean([d[0] for d in detections]) * 100
    det_rate_right = np.mean([d[1] for d in detections]) * 100
    print(f"Left side detected in {det_rate_left:.1f}% of frames")
    print(f"Right side detected in {det_rate_right:.1f}% of frames")

    print("Curve quality metric not computed (needs ground truth polylines/masks).")

    # Flicker rate
    left_seq = [d[0] for d in detections]
    right_seq = [d[1] for d in detections]

    flickers_left = count_flickers(left_seq)
    flickers_right = count_flickers(right_seq)

    duration_s = frame_id / fps if fps > 0 else 1
    rate_left = flickers_left / duration_s * 10
    rate_right = flickers_right / duration_s * 10

    print(f"Left flickers: {flickers_left} ({rate_left:.2f} per 10s)")
    print(f"Right flickers: {flickers_right} ({rate_right:.2f} per 10s)")

    # Cleanup
    cap.release()
    writer.release()
    csvfile.close()
    cv2.destroyAllWindows()

    print(f"Done! Processed {frame_id} frames")
    print(f"Video saved to: {out_video}")
    print(f"CSV saved to: {out_csv}")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python src/main.py <video_path> [--debug]")
        print("Example: python src/main.py data/test_video.mp4 --debug")
        sys.exit(1)

    video_path = sys.argv[1]
    show_debug = "--debug" in sys.argv

    #src_points = np.float32([(249, 232), (89, 477), (343, 230), (572, 475)])   # video 1
    '''
     if lower is None:
        lower = np.array([0, 0, 128]) 
    if upper is None:
        upper = np.array([180, 255, 255])
    '''
    #src_points = np.float32([[246, 308], [45, 470], [385, 299], [624, 475]]) # video 2

    '''
     if lower is None:
        lower = np.array([0, 0, 158]) 
    if upper is None:
        upper = np.array([171, 21, 255]) 
    '''
    
    src_points = np.float32([(242, 326), (66, 467), (329, 323), (518, 469)]) # video 3
    '''
        if lower is None:
        lower = np.array([0, 0, 222]) 
    if upper is None:
        upper = np.array([180, 255, 255]) 
    '''
    #src_points = np.float32([(279, 262), (38, 455), (423, 260), (623, 457)]) # video 4
    '''
     if lower is None:
        lower = np.array([0, 0, 209]) 
    if upper is None:
        upper = np.array([180, 255, 255]) 
    
    '''

    process_video(video_path, src_points=src_points, show_debug=show_debug)


'''
Metric	main.py	metrics.py
Detection rate	Yes (left/right %)	Yes (left/right %)
Temporal stability	Yes (std-dev of offset)	Yes (std-dev of offset)
Average confidence	No	Yes (left/right)
Mean lateral offset	No	Yes
Latency	Yes (ms per frame)	No
Flicker rate	Yes (per 10s)	No
Total frames	No	Yes
'''