'''
Role: Perspective transform (bird's-eye view).

What goes here:

Define 4 source points (trapezoid on road).

Define 4 destination points (rectangle).

Compute homography (cv2.getPerspectiveTransform).

Warp binary mask to top-down view.

Provide inverse transform for drawing back.

Output: Warped binary mask + matrices (M, Minv).

'''

import cv2
import numpy as np

def get_warp_matrices(src_pts, dst_size=(640,480)):
    dst_pts = np.float32([
        [0, 0], [0, dst_size[1]],
        [dst_size[0], 0], [dst_size[0], dst_size[1]]
    ])
    '''
    I define 4 source points on the road in the original camera view image (trapezoid) and map them to a rectangle in top‑down space bird's-eye view.
    Using Homography, I can transform any point in the original image  ( camera view plane) to the top‑down space (bird's-eye view plane).
    '''
    M = cv2.getPerspectiveTransform(src_pts, dst_pts)
    Minv = cv2.getPerspectiveTransform(dst_pts, src_pts)
    return M, Minv

def warp_image(img, M, size=(640,480)):
    '''
    Then I warp the image forward to bird's-eye for lane fitting, 
    and use the inverse homography to project the fitted lanes back to the camera view for visualization.
    '''
    return cv2.warpPerspective(img, M, size)
