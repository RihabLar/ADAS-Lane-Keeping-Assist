Here is the complete, high-quality **README.md** for your project. [cite_start]This version incorporates the technical details, performance metrics, and the image placeholders for your output screenshots[cite: 6, 17].

---

# ADAS Lane Keep Assist (LKA) Implementation

[cite_start]This repository contains a classical computer vision baseline for **Lane Keep Assist (LKA)**, developed as part of the **Intelligent Field Robotic Systems (IFROS)** program[cite: 3, 6]. [cite_start]The project implements and compares two distinct pipelines—**Hough Transform** and **Sliding Window Polynomial Fitting**—to evaluate their effectiveness in real-world driving scenarios[cite: 17, 18].

## 1. Project Overview
[cite_start]The goal of this assignment is to develop a reliable lane detection system capable of identifying lane boundaries in real-time[cite: 14, 22]. [cite_start]By detecting these boundaries, the system can provide the necessary perception for corrective steering or driver alerts to prevent unintended lane departures[cite: 15].

## 2. Technical Methodologies

### Method A: Hough Transform (Linear Baseline)
[cite_start]A geometry-driven approach that identifies straight lane lines using edge detection and line voting[cite: 19].
* [cite_start]**Preprocessing**: Grayscale conversion and Gaussian blur to reduce image noise[cite: 26].
* [cite_start]**Edge Detection**: Canny algorithm to extract strong gradients from lane markings[cite: 27].
* [cite_start]**ROI Masking**: A trapezoidal region of interest focuses detection on the lower portion of the frame[cite: 28].
* [cite_start]**Hough Line Transform**: Detects straight line segments which are then filtered by slope to distinguish left vs. right lanes[cite: 30, 31].
* [cite_start]**Temporal Smoothing**: Exponential smoothing is applied to the slope and intercept to reduce frame-to-frame flicker[cite: 32, 59].

### Method B: Sliding Window + Polynomial Fit (Advanced)
[cite_start]A more robust geometric pipeline that explicitly models curved lanes by identifying lane pixels in a bird's-eye view[cite: 20, 64].
* [cite_start]**Thresholding**: Combines **HLS color thresholding** (isolating white/yellow paint) and **Sobel gradients** to create a binary mask[cite: 67].
* [cite_start]**Perspective Transform**: Warps the camera view into a top-down "bird's-eye" perspective[cite: 68].
* [cite_start]**Histogram Analysis**: Uses a pixel intensity histogram to locate the base of each lane[cite: 70].
* [cite_start]**Sliding Windows**: Iteratively collects lane pixels and centers windows based on the mean x-position of detected pixels[cite: 71].
* [cite_start]**2nd Order Polynomial Fitting**: Fits a curve ($ax^2 + bx + c$) to the collected pixels for high-accuracy tracking[cite: 72, 124].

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
[cite_start]Evaluation was performed across four distinct video clips[cite: 78, 85].

| Video | Condition | Stability (m) | Latency (ms) | Detection Rate |
| :--- | :--- | :--- | :--- | :--- |
| **Clip 1** | Normal Daylight | 0.067 | 40.7 | [cite_start]100% [cite: 91] |
| **Clip 2** | Normal Daylight | 0.076 | 44.5 | [cite_start]100% [cite: 91] |
| **Clip 3** | Daylight Curves | 0.225 | 42.8 | [cite_start]100% [cite: 91] |
| **Clip 4** | Rainy Conditions | 0.223 | 41.7 | [cite_start]100% [cite: 91] |

[cite_start]**Key Finding**: Method B met all real-time requirements (23-25 FPS) while maintaining zero flicker events[cite: 88, 92, 93].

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
    git clone https://github.com/yourusername/ADAS-LKA.git
    cd ADAS-LKA
    ```
2.  **Install dependencies**:
    ```bash
    pip install -r requirements.txt
    ```
3.  **Run detection**:
    ```bash
    # To run the Sliding Window pipeline
    python main.py --method sliding_window --input data/clip3.mp4
    ```

---

## 6. Project Info
* [cite_start]**Author**: Rihab Laroussi [cite: 8]
* [cite_start]**Supervisor**: Zoltán Istenes [cite: 10]
* [cite_start]**Date**: November 2025 [cite: 12]

---

