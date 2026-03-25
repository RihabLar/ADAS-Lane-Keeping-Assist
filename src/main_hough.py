#!/usr/bin/env python3
'''
Hough itself just finds strong straight lines, but I constrain it to lanes by 
(1) cropping to a trapezoidal road ROI, (2) using Canny so lane markings are dominant edges, 
(3) tuning Hough parameters for long, continuous segments, 
(4) keeping only lines with the right orientation (positive for left, negative for right), 
and (5) temporally smoothing and requiring multiple supporting segments. That combination makes the algorithm focus on the lane boundaries.
'''


import cv2
import numpy as np
import csv
import os

# Global state for temporal smoothing
prev_left_fit = None   # np.array([slope, intercept])
prev_right_fit = None  # np.array([slope, intercept])

# Helpers
"""Canny edge + Gaussian blur means only strong, clean edges remain; 
white lane markings tend to be strong vertical-ish edges in the road area, so they stand out in the accumulator."""

def canny(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) 
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blur, 50, 150)
    return edges

"""
I mask a trapezoid (lane-shaped) on the lower part of the image (approx. where lanes are), and zero out everything else.
That means Hough will not see edges from the sky, cars, buildings, etc.—only edges in that trapezoid can vote."""

def region_of_interest(image):
    h, w = image.shape[:2]
    # Trapezoid ROI adapted to frame size
    verts = np.array([[
        (int(0),          int(h)),
        (int(0.45 * w),   int(0.6 * h)),
        (int(0.55 * w),   int(0.6 * h)),
        (int(w),          int(h))
    ]], dtype=np.int32)

    mask = np.zeros_like(image)
    cv2.fillPoly(mask, verts, 255)
    return cv2.bitwise_and(image, mask)

def make_coordinates(image, line_parameters):
    # Robust conversion from y=mx+b to segment endpoints at two y's
    if line_parameters is None:
        return None

    slope, intercept = float(line_parameters[0]), float(line_parameters[1])
    if not np.isfinite([slope, intercept]).all():
        return None
    if abs(slope) < 1e-6:
        return None  # avoid blow-up on near-horizontal

    h, w = image.shape[:2]
    y1 = h
    y2 = int(h * 0.6)

    x1 = (y1 - intercept) / slope
    x2 = (y2 - intercept) / slope

    if not np.isfinite([x1, x2]).all():
        return None

    x1 = int(np.clip(round(x1), 0, w - 1))
    x2 = int(np.clip(round(x2), 0, w - 1))
    y1 = int(np.clip(y1, 0, h - 1))
    y2 = int(np.clip(y2, 0, h - 1))

    return np.array([x1, y1, x2, y2], dtype=np.int32)

def average_slope_intercept(image, lines, alpha=0.8, min_segments=4):
    """
    Compute stabilized left/right lines:
    - average slope/intercept over Hough segments
    - exponential smoothing with previous fits
    - safe fallbacks when detection is weak
    """
    global prev_left_fit, prev_right_fit

    left_fits, right_fits = [], []

    if lines is not None:
        for line in lines:
            x1, y1, x2, y2 = line.reshape(4)
            if x2 == x1:
                continue  # skip vertical segments
            # Fit y = m x + b (more stable than fitting x vs y here)
            '''
            After Hough, I compute slope m for each segment and:
                - Treat positive slope as “left lane candidate”
                - Treat negative slope as “right lane candidate”
                - (Skip vertical / near-horizontal segments)
            '''
            m, b = np.polyfit((x1, x2), (y1, y2), 1)   
            if not np.isfinite([m, b]).all():
                continue
            # In image coords: left lane tends to have positive slope, right lane negative
            if m > 0:
                left_fits.append((m, b))
            elif m < 0:
                right_fits.append((m, b))
            '''
            if abs(m) < 1e-3:
                continue  # skip near-horizontal lines
            x_at_bottom = (image.shape[0] - b) / m

            image_center_x = image.shape[1] / 2

            if x_at_bottom < image_center_x:
                left_fits.append((m, b))
            else:
                right_fits.append((m, b))'''


    left_line = right_line = None
    '''
    - I require at least min_segments=4 before accepting a lane, then average and exponentially smooth with the previous frame.
    - Random non-lane edges won’t consistently appear with the right slope and position across many frames, so they get filtered out over time.
    '''
    # Left side
    if len(left_fits) >= min_segments:
        new_left = np.mean(left_fits, axis=0)
        if prev_left_fit is not None:
            new_left = alpha * prev_left_fit + (1 - alpha) * new_left
        prev_left_fit = new_left
        left_line = make_coordinates(image, prev_left_fit)
    elif prev_left_fit is not None:
        # fallback to previous fit
        left_line = make_coordinates(image, prev_left_fit)

    # Right side
    if len(right_fits) >= min_segments:
        new_right = np.mean(right_fits, axis=0)
        if prev_right_fit is not None:
            new_right = alpha * prev_right_fit + (1 - alpha) * new_right
        prev_right_fit = new_right
        right_line = make_coordinates(image, prev_right_fit)
    elif prev_right_fit is not None:
        right_line = make_coordinates(image, prev_right_fit)

    # Package only valid lines
    lines_out = []
    if left_line is not None:
        lines_out.append(left_line)
    if right_line is not None:
        lines_out.append(right_line)

    return np.array(lines_out, dtype=np.int32) if lines_out else None

def display_lines(image, lines):
    line_image = np.zeros_like(image)
    if lines is None:
        return line_image
    h, w = image.shape[:2]
    for x1, y1, x2, y2 in lines:
        # bounds check for safety
        if not (0 <= x1 < w and 0 <= x2 < w and 0 <= y1 < h and 0 <= y2 < h):
            continue
        cv2.line(line_image, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 0), 8)
    return line_image

def detect_lanes_hough(frame):
    """
    Returns:
      overlay (BGR), edges (GRAY), left_detected, right_detected, conf_left, conf_right, lateral_offset_m
    """
    h, w = frame.shape[:2]
    #1. Control what kind of edges are strong enough to be considered as lane edges.
    edges = canny(frame)
    #2. Mask out everything that’s not in the lane area.
    cropped = region_of_interest(edges)
    
    """
    HoughLinesP:
    - Looks at the edge pixels in cropped (from Canny).
    - In internal Hough space, these pixels vote for line hypotheses (parameterized by rho and theta).
    - It uses a probabilistic strategy (doesn’t exhaustively use every pixel) to be faster
  
    minLineLength=25, maxLineGap=20, threshold=30 mean:
    Ignore very tiny or noisy segments.
    Require enough supporting votes to consider something a “real” line.
    In practice, long, consistent lane markings survive these thresholds best.
    """
    #3. Hough transform to find lines in the edge image.
    lines = cv2.HoughLinesP(
        cropped,
        rho=2, # accumulator bin size in pixels
        theta=np.pi / 180, # accumulator bin size in radians, angular resolution
        threshold=30,     # minimum number of votes for a line to be considered
        minLineLength=25,   # minimum length of a line to be considered
        maxLineGap=20       # maximum gap between segments to be considered a single line
    )


    #4. Filter by geometry to keep left/right lanes only
    #   Temporally smooth and require multiple segments
    averaged_lines = average_slope_intercept(frame, lines, alpha=0.85, min_segments=4)
    line_image = display_lines(frame, averaged_lines)

    overlay = cv2.addWeighted(frame, 0.9, line_image, 1.0, 1.0)

    # Detection flags and confidences
    left_detected = 1 if averaged_lines is not None and len(averaged_lines) >= 1 else 0
    right_detected = 1 if averaged_lines is not None and len(averaged_lines) == 2 else 0

    # Confidence heuristic: number of segments normalized
    conf_left = 0.0
    conf_right = 0.0
    if lines is not None:
        # Count candidates by slope sign
        left_cnt = 0
        right_cnt = 0
        for line in lines:
            x1, y1, x2, y2 = line.reshape(4)
            if x2 == x1:
                continue
            m, _ = np.polyfit((x1, x2), (y1, y2), 1)
            if m > 0:
                left_cnt += 1
            elif m < 0:
                right_cnt += 1
        conf_left = min(1.0, left_cnt / 20.0)
        conf_right = min(1.0, right_cnt / 20.0)

    # Lateral offset estimate at bottom row using previous fits if available
    lateral_offset_m = np.nan
    if prev_left_fit is not None and prev_right_fit is not None:
        x_left = (h - prev_left_fit[1]) / prev_left_fit[0]
        x_right = (h - prev_right_fit[1]) / prev_right_fit[0]
        if np.isfinite([x_left, x_right]).all():
            lane_center = 0.5 * (x_left + x_right)
            img_center = w / 2.0
            lane_width_px = max(1.0, abs(x_right - x_left))
            meters_per_pix_x = 3.7 / lane_width_px  # approx lane width
            lateral_offset_m = (lane_center - img_center) * meters_per_pix_x

    # HUD
    hud = f"Left: {'YES' if left_detected else 'NO'} | Right: {'YES' if right_detected else 'NO'} | Conf: {(conf_left+conf_right)/2:.2f}"
    cv2.rectangle(overlay, (10, 10), (10 + 520, 10 + 36), (0, 0, 0), -1)
    cv2.putText(overlay, hud, (18, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)

    return overlay, edges, left_detected, right_detected, conf_left, conf_right, lateral_offset_m

# Main loop
def run(video_path,
        out_video="outputs/annotated_hough.mp4",
        out_csv="outputs/per_frame_hough.csv",
        save_video=True,
        show_windows=True):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise IOError(f"Cannot open video {video_path}")

    os.makedirs("outputs", exist_ok=True)

    # Prepare writer if saving video
    writer = None
    if save_video:
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        writer = cv2.VideoWriter(out_video, fourcc, fps, (w, h))

    # CSV
    csvfile = open(out_csv, "w", newline="")
    writer_csv = csv.writer(csvfile)
    writer_csv.writerow(["frame_id", "left_detected", "right_detected", "left_conf", "right_conf", "lat_offset_m"])

    frame_id = 0
    while True:
        ok, frame = cap.read()
        if not ok or frame is None:
            break

        overlay, edges, ldet, rdet, lconf, rconf, offset = detect_lanes_hough(frame)

        if save_video:
            writer.write(overlay)

        writer_csv.writerow([
            frame_id, ldet, rdet,
            f"{lconf:.3f}", f"{rconf:.3f}",
            f"{offset:.3f}" if np.isfinite(offset) else "nan"
        ])
        frame_id += 1

        if show_windows:
            cv2.imshow("Annotated", overlay)
            cv2.imshow("Edges", edges)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

    cap.release()
    if save_video and writer is not None:
        writer.release()
    csvfile.close()
    if show_windows:
        cv2.destroyAllWindows()
    print(f"Done. Outputs saved to {out_video} and {out_csv}")

if __name__ == "__main__":
    run("data/test_video_3_curve.mp4", show_windows=True, save_video=True)

