"""Shared validation for OpenCV image frames."""

from typing import TypeGuard

import numpy as np
from numpy.typing import NDArray


def is_valid_frame(frame: object) -> TypeGuard[NDArray[np.uint8]]:
    """Check that an OpenCV frame has pixels and a supported image layout."""
    return (
        isinstance(frame, np.ndarray)
        and frame.dtype == np.uint8
        and frame.size > 0
        and (frame.ndim == 2 or (frame.ndim == 3 and frame.shape[2] in (1, 3, 4)))
    )
