"""Capital Bikeshare demand forecasting and model operations."""

import os

# Keep a small CPU deployment from oversubscribing its OpenMP thread pool.
os.environ.setdefault("OMP_NUM_THREADS", "1")
