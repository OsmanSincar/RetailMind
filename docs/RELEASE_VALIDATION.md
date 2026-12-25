# v1.0.0 local validation

- Python 3.12: **21/21** original real-data tests passed (19.53 s); **5/5** dataset-independent tests passed (5.39 s).
- The preparation and mining commands ran from the cached original UCI ZIP into a separate output directory (50.65 s and 5.732 s). All nine rebuilt Parquet tables matched the original outputs using a numeric tolerance of 1e-10, and the current dashboard artifacts were not replaced.
- Original archive SHA-256: `f5385cbb54bbebf7196389109c6b0621faab0c304e3702548165e71c84aede8b`.
- Fresh source download could not be repeated from the local validation shell because DNS resolution failed. The official cached archive was used instead; CI is configured to download the dataset afresh.
- Five pages were viewed in Chrome. Five original 1920 × 911 viewport PNGs are in `docs/screenshots/`. Downloaded monthly sales and cleaning-step CSVs matched their source reports (the cleaning export succeeded on retry).
- The existing local virtual environment inherits system packages, and `pip check` reports an unrelated global OpenCV/NumPy incompatibility. OpenCV is not a RetailMind dependency. A fresh isolated environment and Docker use the pinned project dependencies only; CI runs `pip check` independently.

The recorded runtimes are hardware/environment-specific observations, not universal benchmarks.
