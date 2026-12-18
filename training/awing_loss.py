"""Adaptive Wing loss for heat-map regression on mesh faces.

Wang, Bo, Fuxin, "Adaptive Wing Loss for Robust Face Alignment via Heatmap
Regression", ICCV 2019.

    AWing(y, y_hat) = omega * ln(1 + |(y - y_hat) / eps|^(alpha - y))   if |y - y_hat| < theta
                    = A * |y - y_hat| - C                                  otherwise
    A = omega * (1 / (1 + (theta/eps)^(alpha-y))) * (alpha-y) * (theta/eps)^(alpha-y-1) / eps
    C = theta * A - omega * ln(1 + (theta/eps)^(alpha-y))

The exponent (alpha - y) depends on the target: on background faces (y ~ 0)
the loss behaves like |error|^2.1 (small errors are ignored, as in MSE), on
foreground faces (y ~ 1) like |error|^1.1, so small errors near the peak keep
a large gradient. This sharpens the peak, which is what landmark decoding
(argmax over faces) depends on.

Weighted loss map (paper Sec. 4.2, adapted to meshes): faces where the target
heat-map is >= threshold get weight (W + 1), all others weight 1. On images the
paper dilates the H >= 0.2 mask with a 3x3 kernel; on a mesh there is no pixel
grid, so a lower threshold plays the role of the dilation (H >= 0.1 <=> the
face is within ~1.6 mm geodesic distance of the landmark for sigma = 0.75 mm).
"""
import torch
import torch.nn as nn


class AdaptiveWingLoss(nn.Module):
    def __init__(self, alpha=2.1, omega=14.0, epsilon=1.0, theta=0.5):
        super().__init__()
        self.alpha = alpha
        self.omega = omega
        self.epsilon = epsilon
        self.theta = theta

    def forward(self, prediction, target):
        """Element-wise loss (no reduction); prediction/target same shape."""
        prediction = prediction.float()
        target = target.float()
        delta = (target - prediction).abs()
        power = self.alpha - target
        ratio = self.theta / self.epsilon
        A = (self.omega * (1.0 / (1.0 + ratio ** power)) * power
             * ratio ** (power - 1.0) / self.epsilon)
        C = self.theta * A - self.omega * torch.log1p(ratio ** power)
        small = self.omega * torch.log1p((delta / self.epsilon) ** power)
        large = A * delta - C
        return torch.where(delta < self.theta, small, large)


def heatmap_weight_map(target, weight=10.0, threshold=0.1):
    """Paper weighted loss map on mesh faces: W * M + 1, M = (target >= threshold)."""
    return 1.0 + weight * (target >= threshold).float()
