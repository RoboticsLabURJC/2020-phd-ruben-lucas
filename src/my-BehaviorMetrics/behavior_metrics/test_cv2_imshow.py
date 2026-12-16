import cv2
import numpy as np
import time

print("Testing cv2.imshow...")
img = np.zeros((480, 640, 3), dtype=np.uint8)
cv2.imshow("Test Window", img)
cv2.waitKey(100)
print("Test completed.")
