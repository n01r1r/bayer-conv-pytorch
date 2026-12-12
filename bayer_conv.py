import torch
from torch import nn
from torch.nn import functional as F


class BayerConv2d(nn.Module):
    """Apply one learned kernel per Bayer phase to an NCHW tensor."""

    # Kernel order is R, green on the red row, green on the blue row, B.
    PHASES = {
        "RGGB": (0, 1, 2, 3),
        "GRBG": (1, 0, 3, 2),
        "GBRG": (2, 3, 0, 1),
        "BGGR": (3, 2, 1, 0),
    }

    def __init__(self, in_channels, out_channels, kernel_size=5, bias=False):
        super().__init__()
        if type(kernel_size) is not int or kernel_size < 1 or kernel_size % 2 == 0:
            raise ValueError("kernel_size must be a positive odd integer")
        if in_channels < 1 or out_channels < 1:
            raise ValueError("in_channels and out_channels must be positive")

        self.radius = kernel_size // 2
        self.kernels = nn.ModuleList(
            nn.Conv2d(in_channels, out_channels, kernel_size, stride=2, bias=bias)
            for _ in range(4)
        )

    def forward(self, x, pattern="RGGB"):
        """Return features at the input resolution using one pattern per batch."""
        if x.ndim != 4 or min(x.shape[-2:]) == 0:
            raise ValueError("x must have shape (N, C, H, W) with positive H and W")
        try:
            phases = self.PHASES[pattern]
        except KeyError:
            raise ValueError("pattern must be RGGB, GRBG, GBRG, or BGGR") from None

        height, width = x.shape[-2:]
        r = self.radius
        # Round up on the bottom and right so all phase grids have the same size.
        right, bottom = r + width % 2, r + height % 2
        # REFLECT_101 preserves CFA parity on axes of length >= 2.
        if right < width and bottom < height:
            padded = F.pad(x, (r, right, r, bottom), mode="reflect")
        else:
            # PyTorch reflect padding requires padding < input size.
            # Use repeated reflection for small inputs, as in OpenCV.
            def reflect101_indices(n, after):
                i = torch.arange(-r, n + after, device=x.device)
                if n == 1:
                    return torch.zeros_like(i)
                period = 2 * (n - 1)
                t = i.remainder(period)
                return torch.minimum(t, period - t)

            rows = reflect101_indices(height, bottom)
            cols = reflect101_indices(width, right)
            padded = x.index_select(-2, rows).index_select(-1, cols)
        outputs = [
            self.kernels[kernel](padded[..., phase // 2 :, phase % 2 :])
            for phase, kernel in enumerate(phases)
        ]
        packed = torch.stack(outputs, dim=2).flatten(1, 2)
        return F.pixel_shuffle(packed, 2)[..., :height, :width]
