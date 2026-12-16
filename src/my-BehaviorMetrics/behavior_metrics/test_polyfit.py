import numpy as np
from sklearn.linear_model import LinearRegression, RANSACRegressor
import time

y = np.linspace(100, 500, 100)
x = 0.001 * y**2 + 0.5 * y + 100 + np.random.normal(0, 5, 100)

weights = np.ones_like(y)

t0 = time.time()
for _ in range(20):
    Z = np.column_stack((y**2, y))
    base = LinearRegression()
    ransac = RANSACRegressor(estimator=base, min_samples=5, residual_threshold=15.0, random_state=42)
    ransac.fit(Z, x, sample_weight=weights)
t1 = time.time()

t2 = time.time()
for _ in range(20):
    np.polyfit(y, x, 2, w=weights)
t3 = time.time()

print(f"RANSAC time: {(t1-t0)*1000:.1f}ms")
print(f"Polyfit time: {(t3-t2)*1000:.1f}ms")
