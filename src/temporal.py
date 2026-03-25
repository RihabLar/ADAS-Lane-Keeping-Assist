'''
Role: Temporal smoothing.

What goes here:

Exponential smoothing or simple Kalman filter on polynomial coefficients.

If current detection is weak, fall back to previous good fit.

Output: Smoothed LaneState.

'''

import numpy as np

class Smoother:
    """Exponential smoothing for lane polynomial coefficients"""
    # Exponential smoothing is a technique to smooth out noise in data by giving more weight to recent values.
    # This is done to make the lane detection more stable and less sensitive to noise.
    # alpha is the smoothing factor, 0.9 means 90% of the previous value and 10% of the current value.
    # 0.9 is a good default value, but can be tuned to the data.
    def __init__(self, alpha=0.9):
        self.prev = None
        self.alpha = alpha

    def smooth(self, current):
        if current is None:
            return self.prev
        if self.prev is None or len(self.prev) != len(current):
            self.prev = current.copy()
        else:
            self.prev = self.alpha * self.prev + (1 - self.alpha) * current
        return self.prev

class LaneMemory:
    # LaneMemory is a class to store the previous lane detection results.
    # It is used to fallback to the previous good fit if the current detection is weak.
    # min_points is the minimum number of points needed to update the previous lane detection results.
    # 10 is a good default value, but can be tuned to the data.
    def __init__(self, min_points=10):
        self.prev_left_x = []
        self.prev_right_x = []
        self.min_points = min_points

    def update_and_fallback(self, left_x, right_x):
        # Only update if enough points are detected
        if len(left_x) == 0 and len(self.prev_left_x) > 0:
            left_x = self.prev_left_x
        else:
            self.prev_left_x = left_x


        if len(right_x) >= self.min_points:
            self.prev_right_x = right_x
        else:
            right_x = self.prev_right_x

        return left_x, right_x
