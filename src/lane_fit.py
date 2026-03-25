'''

Role: Lane pixel extraction and polynomial fitting.

What goes here:

Histogram to find base of left/right lanes.

Sliding window search to collect lane pixels.

Fit 2nd/3rd order polynomial

Reject fits with too few pixels or extreme curvature.

Package results into a LaneState object (coefficients, pixel counts).

Output: LaneState with left/right polynomials.


'''


import cv2
import numpy as np
import warnings

class LaneState:
    """Container for lane detection results"""
    def __init__(self):
        self.left_fit = None
        self.right_fit = None
        self.left_x = []
        self.right_x = []
        self.left_y = []
        self.right_y = []
        self.left_detected = False
        self.right_detected = False
        self.left_confidence = 0.0
        self.right_confidence = 0.0

def find_lane_base_histogram(mask):
    """
    Find the base x-positions of left and right lanes using histogram.

    Args:
        mask: Binary warped image

    Returns:
        left_base, right_base: x-coordinates of lane bases
    """
    # 1. Histogram across the bottom half of the warped binary image to find the x‑positions where lane pixels are densest 
    # Takes the bottom half of the warped (bird’s-eye) binary mask.
    # Sums pixels vertically (along y) for each x-position.
    # Finds peaks in x where lane pixels are most dense → these are the starting x-positions for the sliding windows.

    histogram = np.sum(mask[mask.shape[0]//2:, :], axis=0) # bottom half of the warped binary mask
    midpoint = int(histogram.shape[0] / 2)  # sum vertically along y for each x-position
    left_base = np.argmax(histogram[:midpoint]) # x-position wiht the most pixels in the left half of the histogram
    right_base = np.argmax(histogram[midpoint:]) + midpoint # x-position wiht the most pixels in the right half of the histogram
    return left_base, right_base

def sliding_window_search(mask, left_base, right_base, window_height=40, window_width=50):
    """
    Perform sliding window search to find lane pixels.

    Args:
        mask: Binary warped image
        left_base: Starting x position for left lane
        right_base: Starting x position for right lane
        window_height: Height of each sliding window
        window_width: Half-width of window (searches base±width)

    Returns:
        lx, rx: Lists of x-coordinates for left and right lanes
        msk: Copy of mask with search windows drawn
    """
    y = mask.shape[0] - 8  # Start from near bottom
    lx = []
    rx = []

    msk = cv2.cvtColor(mask.copy(), cv2.COLOR_GRAY2BGR) if len(mask.shape) == 2 else mask.copy()
    # 2. After histogram, finds lef_base and right_base,slide windows vertically from bottom to top, checking for lane pixels in each window
    # start from near bottom, define a small rectrangle around the current base, compute contour (white lane pixels) centroids,
    # update left_base and right_base to centroid value, then move window center to the new base. This is how you follow each lane line.
    while y > 0:
        # Left lane window
        img = mask[max(0, y-window_height):y, max(0, left_base-window_width):min(mask.shape[1], left_base+window_width)]
        contours, _ = cv2.findContours(img, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
        for contour in contours:
            M = cv2.moments(contour)
            if M["m00"] != 0:   
                cx = int(M["m10"] / M["m00"])
                lx.append(left_base - window_width + cx)
                left_base = left_base - window_width + cx
                break        
        # Right lane window
        img = mask[max(0, y-window_height):y, max(0, right_base-window_width):min(mask.shape[1], right_base+window_width)]
        contours, _ = cv2.findContours(img, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
        for contour in contours:
            M = cv2.moments(contour)
            if M["m00"] != 0:
                cx = int(M["m10"] / M["m00"])
                rx.append(right_base - window_width + cx)
                right_base = right_base - window_width + cx
                break

        # Draw rectangles on visualization
        cv2.rectangle(msk, (left_base-window_width, y), (left_base+window_width, y-window_height), (255, 255, 255), 2)
        cv2.rectangle(msk, (right_base-window_width, y), (right_base+window_width, y-window_height), (255, 255, 255), 2)

        '''
        Bird's-eye view (binary mask):
        y=480  [    |lane|    |lane|    ]  ← Start here (histogram found bases)
        y=440  [    |lane|    |lane|    ]  ← Window 1: find centroid, update base
        y=400  [    |lane|    |lane|    ]  ← Window 2: find centroid, update base
        y=360  [    |lane|    |lane|    ]  ← Window 3: find centroid, update base
        ...
        y=0    [    |lane|    |lane|    ]  ← Continue until top
        '''

        y -= window_height
    return lx, rx, msk

def fit_polynomial(x, y, deg=2):
    """Fit polynomial with warning suppression"""

    # 3. After finding lane pixels, fit a 2nd order polynomial to the x,y coordinates of the lane pixels in bird's-eye view.
    # This is done to convert the discrete points into a smooth curve that represents the lines in the bird's-eye view.
    # 2nd order cause the road is typically a smooth curve.
    if len(x) < 3 or len(y) < 3:
        return None
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', np.RankWarning)
        return np.polyfit(y, x, deg)

def evaluate_polynomial(fit, y_vals):
    """Evaluate polynomial fit at given y values"""
    #4. After fitting, we have the poly coefficients [a,b,c] and the model f(y) = a*y^2 + b*y + c. 
    # Evaluation is done by plugging in y values to the model to get x values.
    # chose 50 points evenly spaced y-values from y_min to y_max, then evaluate the polynomial at each y value to get x values.
    if fit is None:
        return None
    return fit[0] * y_vals**2 + fit[1] * y_vals + fit[2] # least squares polynomial fit

def compute_confidence(num_points, min_points=3, max_points=12):
    """
    Compute confidence score based on number of detected points.

    Args:
        num_points: Number of lane points detected
        min_points: Minimum points needed
        max_points: Points needed for full confidence

    Returns:
        Confidence score between 0.0 and 1.0
    """
    # Confidence score is a measure of how confident we are in the lane detection.
    # It is calculated based on the number of points detected.
    # If the number of points is less than the minimum points needed, the confidence score is 0.
    # If the number of points is greater than the maximum points needed, the confidence score is 1.
    # If the number of points is between the minimum and maximum points needed, the confidence score is a linear interpolation between 0 and 1.
    if num_points < min_points:
        return 0.0
    return min(1.0, num_points / max_points)

def curvature_radius(fit, y_eval, ym_per_pix=30/720, xm_per_pix=3.7/640):
    """Calculate radius of curvature in meters"""
    # How sharp the road curves ? sharper curves require lower speeds to navigate, helps anticipate steering needs.
    # from the fitted polynomial, we can calculate the radius of curvature at the given y-value.
    # after scaling to meters with ym_per_pix and xm_per_pix, we can use the formula to calculate the radius of curvature.
    # this is done to know how much the road is curving at the given y-value.
    if fit is None:
        return np.inf
    A = fit[0] * xm_per_pix / (ym_per_pix**2)
    B = fit[1] * xm_per_pix / ym_per_pix
    if abs(2*A) < 1e-6:
        return np.inf
    return ((1 + (2*A*y_eval*ym_per_pix + B)**2)**1.5) / abs(2*A)

def lateral_offset(left_x, right_x, img_center, xm_per_pix=3.7/640):
    """Calculate lateral offset from lane center in meters"""
    # How far is the car from the lane center ? this helps the steering angle calculation.  
    # LKA needs this to adjust the steering angle to keep the car in the lane. For safety, it should not be too far from the lane center.
    # + means vehicle is to the right of the lane center, - means vehicle is to the left of the lane center, 0 means centered.
    # take left and right lane positions at the bottom of the image, compute the lane center vs camera center position, 
    # and convert pixels to meters using xm_per_pix
    lane_center = (left_x + right_x) / 2
    return (img_center - lane_center) * xm_per_pix

def detect_lanes(mask):
    """
    Complete lane detection pipeline on warped binary mask.

    Args:
        mask: Binary warped image (bird's eye view)

    Returns:
        LaneState object with detection results
    """

    state = LaneState()

    # Find lane bases
    left_base, right_base = find_lane_base_histogram(mask)

    # Sliding window search
    lx, rx, msk = sliding_window_search(mask, left_base, right_base)

    state.left_x = lx
    state.right_x = rx

    # Compute confidence
    state.left_confidence = compute_confidence(len(lx))
    state.right_confidence = compute_confidence(len(rx))

    # Detection flags
    state.left_detected = state.left_confidence >= 0.25
    state.right_detected = state.right_confidence >= 0.25

    return state, msk
