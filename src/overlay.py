'''
Role: Visualization and HUD.

What goes here:

Project fitted polylines back to camera view.

Draw left lane (green), right lane (blue).

If missing, draw dashed gray.

Fill ego-lane polygon (optional).

Add HUD text: Left: YES/NO | Right: YES/NO | Conf: 0.00–1.00.

Output: Annotated frame , csv file.
'''
import cv2
import numpy as np


import cv2
import numpy as np

def project_points_to_cam(x_vals, y_vals, Minv):
    # map the pipeline output (bird's-eye view) back to the camera view.
    if x_vals is None or y_vals is None or len(x_vals) == 0:
        return None
    pts_bev = np.vstack([x_vals, y_vals]).T.astype(np.float32).reshape(-1, 1, 2)
    pts_cam = cv2.perspectiveTransform(pts_bev, Minv).reshape(-1, 2)
    return [(int(x), int(y)) for x, y in pts_cam]

def draw_lane_overlay(frame, left_fitx, right_fitx, ploty, Minv, alpha=0.3):
    h, w = frame.shape[:2]
    if left_fitx is None or right_fitx is None or ploty is None:
        return frame
    if len(left_fitx) != len(ploty) or len(right_fitx) != len(ploty):
        return frame

    # Ensure ploty is strictly ascending and reorder x accordingly
    order = np.argsort(ploty)
    y_sorted = ploty[order]
    left_sorted = left_fitx[order]
    right_sorted = right_fitx[order]

    # Optional: light smoothing on x series to damp small oscillations
    # (3-point moving average; keep boundaries safe)
    def smooth1d(x):
        if len(x) < 5: return x
        xs = x.copy()
        xs[1:-1] = (x[:-2] + x[1:-1] + x[2:]) / 3.0
        return xs
    left_sorted = smooth1d(left_sorted)
    right_sorted = smooth1d(right_sorted)

    # Project polylines to camera space
    left_cam = project_points_to_cam(left_sorted, y_sorted, Minv)
    right_cam = project_points_to_cam(right_sorted, y_sorted, Minv)
    if not left_cam or not right_cam:
        return frame

    # Build polygon: left ascending + right descending
    poly_pts = np.array(left_cam + right_cam[::-1], dtype=np.int32).reshape(-1, 1, 2)

    # Fill polygon directly in camera view
    overlay = frame.copy()
    cv2.fillPoly(overlay, [poly_pts], (0, 255, 0))
    result = cv2.addWeighted(frame, 1.0, overlay, alpha, 0)
    return result

def draw_lane_lines(img, left_fitx, right_fitx, ploty, Minv,
                    left_detected=True, right_detected=True):
    # Stack points into shape (N,1,2) for cv2.polylines
    pts_left = np.array([np.transpose(np.vstack([left_fitx, ploty]))], dtype=np.float32)
    pts_right = np.array([np.transpose(np.vstack([right_fitx, ploty]))], dtype=np.float32)

    # Combine into one array for warpPerspective
    pts = np.vstack((pts_left, np.flipud(pts_right)))
 
    # Warp back to original perspective , this is to project polylines for colored lines
    pts = cv2.perspectiveTransform(pts.reshape(-1,1,2), Minv)

    # Split back into left/right
    mid = len(ploty)
    pts_left_unwarped = pts[:mid].astype(np.int32)
    pts_right_unwarped = pts[mid:].astype(np.int32)

    # Draw lines
    if left_detected:
        cv2.polylines(img, [pts_left_unwarped], False, (0,0,255), 3)  # red
    if right_detected:
        cv2.polylines(img, [pts_right_unwarped], False, (255,0,0), 3)  # blue

    return img



def draw_steering_indicator(frame, steering_angle):
    """
    Draw a steering angle indicator line from bottom center.

    Args:
        frame: Frame to draw on
        steering_angle: Steering angle in degrees

    Returns:
        Frame with steering indicator
    """
    h, w = frame.shape[:2]
    center_x = w // 2
    center_y = h

    line_length = 100
    end_x = int(center_x + line_length * np.sin(np.radians(steering_angle)))
    end_y = int(center_y - line_length * np.cos(np.radians(steering_angle)))

    #cv2.line(frame, (center_x, center_y), (end_x, end_y), (255, 0, 0), 3)

    return frame



def draw_hud(frame, left_detected, right_detected, left_conf, right_conf,
             curvature=None, offset=None, steering_angle=None):
    overlay = frame.copy()
    cv2.rectangle(overlay, (10, 10), (460, 140), (0, 0, 0), -1)
    frame = cv2.addWeighted(overlay, 0.4, frame, 0.6, 0)

    status = f"Left: {'YES' if left_detected else 'NO'} | Right: {'YES' if right_detected else 'NO'} | Conf: L {left_conf:.2f} R {right_conf:.2f}"
    cv2.putText(frame, status, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,255), 2)

    y = 75
    if curvature is not None:
        cv2.putText(frame, f"Curvature: {curvature:.1f} m", (20, y), 0, 0.7, (255,255,255), 2); y += 30
    if offset is not None:
        cv2.putText(frame, f"Offset: {offset:.2f} m", (20, y), 0, 0.7, (255,255,255), 2); y += 30
    if steering_angle is not None:
        cv2.putText(frame, f"Angle: {steering_angle:.1f} deg", (20, y), 0, 0.7, (255,255,255), 2)

    return frame

