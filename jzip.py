"""
jzip - Fast coordinate transformations for vector compression.

This module provides efficient implementations of Cartesian to hyperspherical
coordinate transformations, optimized for unit-normalized embedding vectors.
"""

import numpy as np
from _jzip import cartesian_to_spherical as _c2s, spherical_to_cartesian as _s2c

__all__ = ['cartesian_to_spherical', 'spherical_to_cartesian']


def cartesian_to_spherical(x: np.ndarray) -> np.ndarray:
    """
    Convert Cartesian coordinates to hyperspherical angles.

    Parameters
    ----------
    x : ndarray, shape (n, d)
        Input Cartesian coordinates. Should be unit-normalized vectors.
        Will be converted to float32 and made contiguous if needed.

    Returns
    -------
    angles : ndarray, shape (n, d-1), dtype float32
        Hyperspherical angles representing the input vectors.

    Examples
    --------
    >>> import numpy as np
    >>> from jzip import cartesian_to_spherical, spherical_to_cartesian
    >>>
    >>> # Create random unit vectors
    >>> x = np.random.randn(1000, 128).astype(np.float32)
    >>> x /= np.linalg.norm(x, axis=1, keepdims=True)
    >>>
    >>> # Convert to spherical coordinates
    >>> angles = cartesian_to_spherical(x)
    >>> print(angles.shape)  # (1000, 127)
    >>>
    >>> # Convert back to Cartesian
    >>> x_reconstructed = spherical_to_cartesian(angles)
    >>>
    >>> # Check reconstruction error
    >>> error = np.abs(x - x_reconstructed).max()
    >>> print(f"Max error: {error:.2e}")  # ~7e-8
    """
    x = np.ascontiguousarray(x, dtype=np.float32)
    if x.ndim != 2:
        raise ValueError(f"Input must be 2D, got {x.ndim}D")
    if x.shape[1] < 2:
        raise ValueError(f"Dimension must be at least 2, got {x.shape[1]}")
    return _c2s(x)


def spherical_to_cartesian(angles: np.ndarray, d: int = None) -> np.ndarray:
    """
    Convert hyperspherical angles to Cartesian coordinates.

    Parameters
    ----------
    angles : ndarray, shape (n, d-1)
        Input hyperspherical angles.
        Will be converted to float32 and made contiguous if needed.
    d : int, optional
        Output Cartesian dimension. If not provided, inferred as angles.shape[1] + 1.

    Returns
    -------
    x : ndarray, shape (n, d), dtype float32
        Unit-normalized Cartesian coordinates.

    Examples
    --------
    >>> import numpy as np
    >>> from jzip import spherical_to_cartesian
    >>>
    >>> # Create some angles
    >>> angles = np.random.uniform(0, np.pi, (100, 127)).astype(np.float32)
    >>>
    >>> # Convert to Cartesian coordinates (dimension = 128)
    >>> x = spherical_to_cartesian(angles)
    >>> print(x.shape)  # (100, 128)
    >>>
    >>> # Verify unit norm
    >>> norms = np.linalg.norm(x, axis=1)
    >>> print(f"Norms: {norms.min():.6f} to {norms.max():.6f}")
    """
    angles = np.ascontiguousarray(angles, dtype=np.float32)
    if angles.ndim != 2:
        raise ValueError(f"Input must be 2D, got {angles.ndim}D")

    if d is None:
        d = angles.shape[1] + 1
    elif d < 2:
        raise ValueError(f"Dimension must be at least 2, got {d}")
    elif d - 1 != angles.shape[1]:
        raise ValueError(
            f"Dimension mismatch: angles has {angles.shape[1]} columns "
            f"but d={d} requires {d-1}"
        )

    return _s2c(angles, d)
