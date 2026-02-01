# jzip

Near-lossless compression for unit-norm embedding vectors using spherical coordinates, 1.5x compression ratio.

> [!NOTE]
> Near-lossless means the reconstruction error is below 1e-7 (the float32 machine epsilon). So indistinguishable at float32 precision, but we still can't call it bit-exact. [Read our paper for more details](https://jina.ai/embedding-compression.pdf).

![jzip pipeline](pipeline.png)



## Build

Requires zstd library.

```bash
# macOS
brew install zstd

# Ubuntu/Debian
apt install libzstd-dev

# Build CLI tool
make
```

## Python Installation

Install the Python bindings to use jzip directly with NumPy arrays:

```bash
pip install .

# Or for development
pip install -e .
```

## Python Usage

```python
import numpy as np
from jzip import cartesian_to_spherical, spherical_to_cartesian

# Create unit-normalized vectors
x = np.random.randn(1000, 128).astype(np.float32)
x /= np.linalg.norm(x, axis=1, keepdims=True)

# Convert to spherical angles (n, d) -> (n, d-1)
angles = cartesian_to_spherical(x)

# Convert back to Cartesian (n, d-1) -> (n, d)
x_reconstructed = spherical_to_cartesian(angles)

# Reconstruction error is ~7e-8
error = np.abs(x - x_reconstructed).max()
```

The functions automatically handle dtype conversion (float64 → float32) and non-contiguous arrays.

## CLI Usage

```bash
# Compress: input.bin (N vectors of D dimensions) -> output.jz
jzip -c input.bin output.jz N D [LEVEL]

# Decompress: output.jz -> output.bin
jzip -d output.jz output.bin
```

LEVEL is the zstd compression level (1-22, default: 1). Higher levels are slower with negligible compression gain because the spherical transform already minimizes entropy.

## Example

```bash
# Compress 1000 vectors of 384 dimensions
jzip -c embeddings.bin compressed.jz 1000 384

# Compress with higher zstd level (slower, same ratio)
jzip -c embeddings.bin compressed.jz 1000 384 19

# Decompress
jzip -d compressed.jz restored.bin
```

## Python/NumPy Integration

Using the Python bindings (recommended):

```python
from sentence_transformers import SentenceTransformer
from jzip import cartesian_to_spherical, spherical_to_cartesian
import numpy as np

model = SentenceTransformer('all-MiniLM-L6-v2')
embeddings = model.encode(texts).astype(np.float32)
embeddings /= np.linalg.norm(embeddings, axis=1, keepdims=True)

# Compress: store angles instead of full vectors (saves ~1/d of storage)
angles = cartesian_to_spherical(embeddings)
np.save('compressed.npy', angles)

# Decompress: reconstruct original embeddings
angles = np.load('compressed.npy')
embeddings = spherical_to_cartesian(angles)
```

Using the CLI with binary files:

```python
import numpy as np

# Export to binary for CLI
embeddings = embeddings.astype(np.float32)
embeddings /= np.linalg.norm(embeddings, axis=1, keepdims=True)
embeddings.tofile('embeddings.bin')
n, d = embeddings.shape  # use these for jzip -c

# After: jzip -c embeddings.bin out.jz N D
# After: jzip -d out.jz restored.bin
restored = np.fromfile('restored.bin', dtype=np.float32).reshape(n, d)
```

## File Format

Input: raw float32 binary (N x D floats, row-major)

Output: 16-byte header + zstd-compressed spherical angles

The input embeddings must be unit-normalized (L2 norm = 1).

## Algorithm

1. Convert Cartesian coordinates to spherical angles (N x D -> N x D-1)
2. Transpose angle matrix to group same-position angles
3. Byte-shuffle to group IEEE 754 exponent bytes
4. Compress with zstd

Decompression reverses these steps. Reconstruction error is ~7e-8, below float32 machine epsilon.
