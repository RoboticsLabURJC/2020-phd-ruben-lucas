import numpy as np
import time
from skimage.morphology import skeletonize

mask = np.random.randint(0, 2, (720, 1280), dtype=np.uint8) * 255
t0 = time.time()
skeletonize(mask // 255)
t1 = time.time()
print(f"skimage skeletonize time: {(t1-t0)*1000:.1f}ms")
