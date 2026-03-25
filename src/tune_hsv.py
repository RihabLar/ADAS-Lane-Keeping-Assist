"""
HSV Threshold Tuning Tool

Use this tool to find the optimal HSV threshold values for your video.
The values will be printed at the end - copy them to main.py or preprocess.py.

Usage:
    python src/tune_hsv.py data/your_video.mp4
"""

import cv2
import numpy as np
import sys

def nothing(x):
    pass

if len(sys.argv) < 2:
    print("Usage: python src/tune_hsv.py <video_path>")
    sys.exit(1)

video_path = sys.argv[1]

# Open video
vidcap = cv2.VideoCapture(video_path)
success, image = vidcap.read()

if not success or image is None:
    print("Error: Could not read video!")
    exit()

# Create trackbar window
cv2.namedWindow("Trackbars")
cv2.createTrackbar("L - H", "Trackbars", 0, 180, nothing)
cv2.createTrackbar("L - S", "Trackbars", 0, 255, nothing)
cv2.createTrackbar("L - V", "Trackbars", 180, 255, nothing)
cv2.createTrackbar("U - H", "Trackbars", 180, 180, nothing)
cv2.createTrackbar("U - S", "Trackbars", 80, 255, nothing)
cv2.createTrackbar("U - V", "Trackbars", 255, 255, nothing)

# Default perspective transform points (matches main.py)
src_points = np.float32([(279, 262), (38, 455), (423, 260), (623, 457)])
dst_points = np.float32([[0, 0], [0, 480], [640, 0], [640, 480]])
M = cv2.getPerspectiveTransform(src_points, dst_points)

frame_count = 0                 

print("=" * 60)
print("HSV Threshold Tuning Tool")
print("=" * 60)
print("Instructions:")
print("  - Adjust the trackbars until the mask shows white lane lines")
print("  - Press SPACE to advance to the next frame")
print("  - Press 'q' to quit and save values")
print("  - The mask should show only the lane lines in white")
print("=" * 60)             

while success:
    frame = cv2.resize(image, (640, 480))

    # Apply perspective transform
    warped = cv2.warpPerspective(frame, M, (640, 480))

    # Get trackbar values
    l_h = cv2.getTrackbarPos("L - H", "Trackbars")
    l_s = cv2.getTrackbarPos("L - S", "Trackbars")
    l_v = cv2.getTrackbarPos("L - V", "Trackbars")
    u_h = cv2.getTrackbarPos("U - H", "Trackbars")
    u_s = cv2.getTrackbarPos("U - S", "Trackbars")
    u_v = cv2.getTrackbarPos("U - V", "Trackbars")

    # Apply HSV threshold
    hsv = cv2.cvtColor(warped, cv2.COLOR_BGR2HSV)
    lower = np.array([l_h, l_s, l_v])
    upper = np.array([u_h, u_s, u_v])
    mask = cv2.inRange(hsv, lower, upper)

    # Show windows
    cv2.imshow("Original Frame", frame)
    cv2.imshow("Warped (Bird's Eye)", warped)
    cv2.imshow("Mask (Adjust until lanes are white)", mask)

    # Show current values
    cv2.putText(frame, f"Frame: {frame_count}", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
    cv2.putText(frame, f"L: [{l_h},{l_s},{l_v}] U: [{u_h},{u_s},{u_v}]", (10, 60),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

    key = cv2.waitKey(1) & 0xFF

    if key == ord('q'):
        break
    elif key == ord(' '):
        # Advance to next frame
        success, image = vidcap.read()
        frame_count += 1
        if not success:
            print("End of video reached")
            break

# Print final values
print("\n" + "=" * 60)
print("Final HSV Values:")
print("=" * 60)
l_h = cv2.getTrackbarPos("L - H", "Trackbars")
l_s = cv2.getTrackbarPos("L - S", "Trackbars")
l_v = cv2.getTrackbarPos("L - V", "Trackbars")
u_h = cv2.getTrackbarPos("U - H", "Trackbars")
u_s = cv2.getTrackbarPos("U - S", "Trackbars")
u_v = cv2.getTrackbarPos("U - V", "Trackbars")

print(f"Lower HSV: [{l_h}, {l_s}, {l_v}]")
print(f"Upper HSV: [{u_h}, {u_s}, {u_v}]")
print("\nCopy these to your code:")
print(f"lower = np.array([{l_h}, {l_s}, {l_v}])")
print(f"upper = np.array([{u_h}, {u_s}, {u_v}])")
print("\nOr update preprocess.py line 39-41 with these defaults")
print("=" * 60)

vidcap.release()
cv2.destroyAllWindows()
