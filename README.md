import cv2
import numpy as np

# Load the eye image
image = cv2.imread('eye_sample.jpg')   # 👈 Replace with your image path
output = image.copy()

# Convert to grayscale
gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

# Apply Gaussian Blur to reduce noise
gray = cv2.GaussianBlur(gray, (9, 9), 2)

# Use Hough Circle Transform to detect circles (iris region)
circles = cv2.HoughCircles(
    gray,                      # Input image
    cv2.HOUGH_GRADIENT,        # Detection method
    dp=1,                      # Inverse ratio of accumulator resolution
    minDist=50,                # Minimum distance between detected circles
    param1=100,                # Upper threshold for Canny edge detector
    param2=30,                 # Accumulator threshold for circle centers
    minRadius=20,              # Minimum iris radius
    maxRadius=80               # Maximum iris radius
)

# If circles are detected, draw the largest (or first) one
if circles is not None:
    circles = np.uint16(np.around(circles))
    for i in circles[0, :]:
        # Draw the outer circle (Iris)
        cv2.circle(output, (i[0], i[1]), i[2], (0, 255, 0), 2)
        # Draw the center of the circle (Pupil center)
        cv2.circle(output, (i[0], i[1]), 2, (0, 0, 255), 3)

# Show the results
cv2.imshow('Original Image', image)
cv2.imshow('Detected Iris', output)
cv2.waitKey(0)
cv2.destroyAllWindows()
