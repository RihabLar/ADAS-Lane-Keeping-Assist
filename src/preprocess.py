'''
Role: Image preprocessing and ROI selection.

What goes here:

Crop ROI (lower half of frame).

Convert to HLS, threshold S channel (lane paint).

Apply Sobel-x gradient on L channel.

Combine masks (color + gradient).

Optional: HSV V-channel threshold for shadows.

Output: Binary mask of candidate lane pixels.

'''

import cv2
import numpy as np
 

def hsv_threshold(img, lower=None, upper=None):
    """
    Apply HSV thresholding to detect lane lines (white/yellow).

    Args:
        img: BGR image
        lower: Lower HSV bound (H, S, V). If None, uses default.
        upper: Upper HSV bound (H, S, V). If None, uses default.

    Returns:
        Binary mask with lane pixels as white
    """
    # HSV (Hue, Saturation, Value) is a color space that is more robust to lighting conditions than RGB.
    # Convert from BGR to HSV color space
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    # Threshold the HSV image to get only white/yellow colors
    if lower is None:
        lower = np.array([0, 0, 222]) 
        
    if upper is None:
        upper = np.array([180, 255, 255]) 

    mask = cv2.inRange(hsv, lower, upper)
    return mask

def hsv_threshold_trackbar(img, l_h, l_s, l_v, u_h, u_s, u_v):
    """
    Apply HSV thresholding with trackbar values for tuning.

    Args:
        img: BGR image
        l_h, l_s, l_v: Lower bounds for H, S, V
        u_h, u_s, u_v: Upper bounds for H, S, V

    Returns:
        Binary mask with lane pixels as white
    """

    # This keeps pixels with V ≥ 222, which typically includes white lane markings.
    # I used this trackbar to tune the HSV threshold values for white/yellow lane lines by myself.

    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    lower = np.array([l_h, l_s, l_v])
    upper = np.array([u_h, u_s, u_v])
    mask = cv2.inRange(hsv, lower, upper)
    return mask


'''

H (Hue): The color type (0–180 in OpenCV, wraps around)
0 = red, 30 = yellow, 60 = green, 120 = cyan, 150 = blue, 180 = magenta
S (Saturation): Color intensity (0–255)
0 = grayscale, 255 = fully saturated
V (Value): Brightness/lightness (0–255)
0 = black, 255 = brightest

White/yellow lanes are bright (high V), so thresholding V helps isolate them.
It’s more robust to lighting changes than RGB.
I can filter by color (H) and brightness (V) independently.

'''