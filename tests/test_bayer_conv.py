import unittest
from itertools import product

import torch
from torch import nn
from torch.nn import functional as F

from bayer_conv import BayerConv2d


PATTERNS = ("RGGB", "GRBG", "GBRG", "BGGR")
TOLERANCE = {"rtol": 1e-12, "atol": 1e-12}


def pixel_reference(x, kernels, pattern):
    """Evaluate the sum over input channels and neighbors at each pixel."""
    kernel_size = kernels[0].weight.shape[-1]
    padded = F.pad(x, (kernel_size // 2,) * 4)
    height, width = x.shape[-2:]
    red_row, red_col = divmod(pattern.index("R"), 2)
    rows = []
    for row in range(height):
        pixels = []
        for col in range(width):
            kernel = kernels[2 * ((row - red_row) % 2) + (col - red_col) % 2]
            patch = padded[..., row : row + kernel_size, col : col + kernel_size]
            pixel = (patch[:, None] * kernel.weight).sum(dim=(2, 3, 4))
            if kernel.bias is not None:
                pixel = pixel + kernel.bias
            pixels.append(pixel)
        rows.append(torch.stack(pixels, dim=-1))
    return torch.stack(rows, dim=-2)


class BayerConv2dTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # A single thread avoids parallel overhead for these small CPU tensors.
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)

    def test_forward_and_backward_match_pixel_reference(self):
        rng = torch.Generator().manual_seed(0)
        shapes = ((4, 6), (4, 5), (3, 6), (3, 5), (1, 1))
        for pattern, size, (height, width) in product(PATTERNS, (1, 3, 5), shapes):
            with self.subTest(pattern=pattern, kernel_size=size, shape=(height, width)):
                layer = BayerConv2d(2, 3, size, bias=(height + width) % 2 == 0).double()
                x = torch.randn(
                    2, 2, height, width, dtype=torch.float64, generator=rng
                ).requires_grad_()
                with torch.no_grad():
                    for param in layer.parameters():
                        param.copy_(torch.randn(param.shape, dtype=x.dtype, generator=rng))

                actual = layer(x, pattern)
                expected = pixel_reference(x, layer.kernels, pattern)
                torch.testing.assert_close(actual, expected, **TOLERANCE)

                upstream = torch.randn(expected.shape, dtype=x.dtype, generator=rng)
                inputs = (x, *layer.parameters())
                grad_actual = torch.autograd.grad(actual, inputs, upstream)
                # A 1x1 input has three phases absent from the reference graph.
                grad_expected = torch.autograd.grad(
                    expected, inputs, upstream, materialize_grads=True
                )
                torch.testing.assert_close(grad_actual, grad_expected, **TOLERANCE)

    def test_identical_kernels_match_conv2d(self):
        rng = torch.Generator().manual_seed(1)
        layer = BayerConv2d(2, 3, 5, bias=True).double()
        conv = nn.Conv2d(2, 3, 5, padding=2).double()
        with torch.no_grad():
            for param in conv.parameters():
                param.copy_(torch.randn(param.shape, dtype=param.dtype, generator=rng))
            for kernel in layer.kernels:
                kernel.load_state_dict(conv.state_dict())

        x = torch.randn(2, 2, 5, 4, dtype=torch.float64, generator=rng)
        expected = conv(x)
        for pattern in PATTERNS:
            with self.subTest(pattern=pattern):
                torch.testing.assert_close(layer(x, pattern), expected, **TOLERANCE)

    def test_invalid_arguments(self):
        for size in (-1, 0, 2, 3.0, True):
            with self.subTest(kernel_size=size):
                with self.assertRaisesRegex(ValueError, "positive odd integer"):
                    BayerConv2d(1, 1, size)
        layer = BayerConv2d(1, 1)
        with self.assertRaisesRegex(ValueError, "pattern"):
            layer(torch.zeros(1, 1, 2, 2), "RGBG")
        for shape in ((1, 2, 2), (1, 1, 0, 2), (1, 1, 2, 0)):
            with self.subTest(shape=shape):
                with self.assertRaisesRegex(ValueError, "positive H and W"):
                    layer(torch.zeros(shape))


if __name__ == "__main__":
    unittest.main()
