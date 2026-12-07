# Bayer Convolution — PyTorch

An unofficial, standalone PyTorch implementation of Bayer Convolution
(BayerConv), introduced by Yu et al. at ICIP 2026. It applies a different
learned kernel to each Bayer color filter array (CFA) phase and returns a feature
map at the input resolution.

## Install

Install [PyTorch](https://pytorch.org/get-started/locally/), the only dependency.
Run the example from this directory or copy `bayer_conv.py` into your project.

## Usage

```python
import torch
from bayer_conv import BayerConv2d

conv = BayerConv2d(1, 32, kernel_size=5)
raw = torch.randn(1, 1, 256, 256)
features = conv(raw, pattern="RGGB")
assert features.shape == (1, 32, 256, 256)
```

- Input is an unpacked tensor of shape `(N, C_in, H, W)`. A raw mosaic has
  `C_in=1`. Positive odd and even values of `H` and `W` are supported.
- Output has shape `(N, C_out, H, W)`. Each channel contains learned features.
- Use `RGGB` (the default), `GRBG`, `GBRG`, or `BGGR` for the whole batch.
  Read the top-left 2×2 CFA tile in row-major order to select the pattern.
  Recheck the pattern after a crop that changes the CFA origin.
- Choose a positive odd integer for `kernel_size`. The layer uses zero
  padding and an effective stride of 1. Set `bias=True` to enable a separate
  bias for each phase.

## Operation

At zero-based coordinate `(h, w)`, the parity index is
$q(h,w)=2(h\bmod 2)+(w\bmod 2)$. The Bayer pattern maps this index to a kernel
$p(h,w)\in\{R,G_r,G_b,B\}$. The green phases $G_r$ and $G_b$ are on the red
and blue rows, respectively. For kernel radius $r=(K-1)/2$,

$$
Y_{n,o,h,w} = b^{p(h,w)}_o +
\sum_{c=1}^{C_{\mathrm{in}}}\sum_{i,j=-r}^{r}
W^{p(h,w)}_{o,c,i+r,j+r}\,X_{n,c,h+i,w+j}.
$$

Each output uses every input channel and every sample in its local window.
Samples outside the image and disabled biases contribute zero. The layer stores
four `Conv2d` modules in `conv.kernels`, ordered `R, G_r, G_b, B`. It computes
one stride-2 convolution per phase and uses PixelShuffle to interleave the
results. Standard PyTorch autograd handles differentiation.

## Tests

```sh
python -m unittest discover -s tests -v
```

The CPU float64 tests compare outputs and input, weight, and bias gradients
against a direct pixelwise calculation. They cover the four patterns, kernel
sizes 1, 3, and 5, odd and even boundaries, and a single-pixel input. They
also check equivalence to `Conv2d` with identical kernels and biases. The
validation covers operator correctness. Runtime and denoising quality are
outside its scope.

## Citation

Jaeseong Yu, Hongjae Lee, Myungjun Son, and Seung-Won Jung.
“Bayer Convolution for Raw Image Processing.” 2026 IEEE International
Conference on Image Processing (ICIP).
[DOI: 10.1109/ICIP61757.2026.11630251](https://doi.org/10.1109/ICIP61757.2026.11630251).

The implementation is released under the [MIT License](LICENSE).
