"""Streaming reproduction of the source project's single-channel test metrics."""

import numpy as np
from skimage.metrics import structural_similarity


def thresholds(dataset):
    if dataset == "imerg":
        return {f"csi_{t}mm/h": v for t, v in
                zip((0.1, 0.5, 1, 2, 5), (0.15, 0.3247, 0.4, 0.4753, 0.5747))}
    name, pixels = {"hko7": ("hko", (73, 109, 146, 182, 219)),
                    "sc_128": ("sc", (86, 106, 126, 146, 166))}[dataset]
    return {f"csi_{name}_{t}dbz": v / 255 for t, v in zip((10, 20, 30, 40, 50), pixels)}


class Scores:
    def __init__(self, dataset):
        self.cuts = thresholds(dataset)
        self.totals = dict.fromkeys(("ssim", *self.cuts), 0.0)
        self.n = 0
        self.squared = np.zeros((128, 128), np.float32)

    def update(self, prediction, target):
        if prediction.shape != target.shape or prediction.shape[1:] != (10, 1, 128, 128):
            raise ValueError("Expected matching [B,10,1,128,128] arrays")
        if not np.isfinite(prediction).all() or not np.isfinite(target).all():
            raise FloatingPointError("Non-finite forecast or target")
        for p, y in zip(prediction.reshape(-1, 128, 128), target.reshape(-1, 128, 128)):
            self.n += 1
            # OpenSTL computes spatially summed MSE before clipping.
            self.squared += (p - y) ** 2
            p = p.clip(0, 1)
            # scikit-image 0.19 defaulted to [-1,1] for floating-point data.
            self.totals["ssim"] += structural_similarity(p.T, y.T, data_range=2.0)
            for key, threshold in self.cuts.items():
                forecast, observed = p >= threshold, y >= threshold
                hits = np.count_nonzero(forecast & observed)
                union = np.count_nonzero(forecast | observed)
                self.totals[key] += hits / (union + 1)  # Source frame-wise smoothing.

    def compute(self):
        if not self.n:
            raise ValueError("No test frames")
        return {"mse": float((self.squared / self.n).sum()),
                **{k: float(v / self.n) for k, v in self.totals.items()}}
