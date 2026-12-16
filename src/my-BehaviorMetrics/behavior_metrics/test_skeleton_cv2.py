import numpy as np
import time
import cv2

mask = np.random.randint(0, 2, (720, 1280), dtype=np.uint8) * 255
t0 = time.time()
skeleton = cv2.ximgproc.thinning(mask)
t1 = time.time()
print(f"cv2 thinning time: {(t1-t0)*1000:.1f}ms")
