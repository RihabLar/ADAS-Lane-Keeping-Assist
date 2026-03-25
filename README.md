# ADAS Lane Keep Assist (LKA) Implementation

This repository contains a classical computer vision baseline for **Lane Keep Assist (LKA)**, developed as part of the **Intelligent Field Robotic Systems (IFROS)** program. The project implements and compares two distinct pipelines—**Hough Transform** and **Sliding Window Polynomial Fitting**—to evaluate their effectiveness in real-world driving scenarios.

## 1. Project Overview
The goal of this assignment is to develop a reliable lane detection system capable of identifying lane boundaries in real-time. By detecting these boundaries, the system can provide the necessary perception for corrective steering or driver alerts to prevent unintended lane departures.

## 2. Technical Methodologies

### Method A: Hough Transform (Linear Baseline)
A geometry-driven approach that identifies straight lane lines using edge detection and line voting.
* **Preprocessing**: Grayscale conversion and Gaussian blur to reduce image noise.
* **Edge Detection**: Canny algorithm to extract strong gradients from lane markings.
* **ROI Masking**: A trapezoidal region of interest focuses detection on the lower portion of the frame.
* **Hough Line Transform**: Detects straight line segments which are then filtered by slope to distinguish left vs. right lanes.
* **Temporal Smoothing**: Exponential smoothing is applied to the slope and intercept to reduce frame-to-frame flicker.

### Method B: Sliding Window + Polynomial Fit (Advanced)
A more robust geometric pipeline that explicitly models curved lanes by identifying lane pixels in a bird's-eye view.
* **Thresholding**: Combines HLS color thresholding (isolating white/yellow paint) and Sobel gradients to create a binary mask.
* **Perspective Transform**: Warps the camera view into a top-down "bird's-eye" perspective where lanes appear parallel.
* **Histogram Analysis**: Uses a pixel intensity histogram to locate the base of each lane.
* **Sliding Windows**: Iteratively collects lane pixels and centers windows based on the mean x-position of detected pixels.
* **2nd Order Polynomial Fitting**: Fits a curve to the collected pixels for high-accuracy tracking.

---

## 3. Visual Results

### Method A Comparison (Hough Transform)
The linear Hough Transform performs well on straight highways but breaks down in adverse weather conditions.

| Straight Road (Success) | Rainy Road (Failure) |
| :--- | :--- |
| ![Hough Straight](assets/hough_straight.png) | ![Hough Rain](assets/hough_rain.png) |
| *Stable detection with clear markings.* | *Crossing "X" lines and missing segments due to noise.* |

### Method B Comparison (Sliding Window)
The advanced Sliding Window approach maintains 100% detection stability, successfully tracking the lanes even in heavy rain.

| Straight Road (Result) | Rainy Road (Result) |
| :--- | :--- |
| ![Sliding Straight](assets/sliding_straight.png) | ![Sliding Rain](assets/sliding_rain.png) |
| *Accurate curve fitting with HUD metrics.* | *Robust detection maintained despite water reflections.* |

---

## 4. Performance Metrics (Method B)
Evaluation was performed across four distinct video clips.

| Video | Condition | Stability (m) | Latency (ms) | Detection Rate |
| :--- | :--- | :--- | :--- | :--- |
| **Clip 1** | Normal Daylight | 0.067 | 40.7 | 100% |
| **Clip 2** | Normal Daylight | 0.076 | 44.5 | 100% |
| **Clip 3** | Daylight Curves | 0.225 | 42.8 | 100% |
| **Clip 4** | Rainy Conditions | 0.223 | 41.7 | 100% |

**Key Finding**: Method B met all real-time requirements (≈23-25 FPS) while maintaining zero flicker events.

---

## 5. Getting Started

### Prerequisites
* Python 3.10+
* OpenCV (`opencv-python`)
* NumPy
* Pandas

### Installation & Usage
1.  **Clone the repo**:
    ```bash
    git clone [https://github.com/yourusername/ADAS-LKA.git](https://github.com/yourusername/ADAS-LKA.git)
    cd ADAS-LKA
    ```

2.  **Install dependencies**:
    ```bash
    pip install -r requirements.txt
    ```

3.  **Run detection (from the root folder)**:
    ```bash
    # To run the Hough Transform baseline
    python src/main_hough.py
    
    # To run the Sliding Window pipeline
    python src/main.py
    
    # To tune the HLS/HSV thresholds
    python src/tune_hsv.py
    ```

---

## 6. Project Info
* **Author**: Rihab Laroussi
* **Supervisor**: Zoltán Istenes
* **Date**: November 2025
* [cite_start]**Date**: November 2025 [cite: 12]

---

