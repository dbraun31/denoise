from dataclasses import dataclass
import numpy as np


@dataclass
class Frame:
    '''
    Basic data object to house EXR layers of a single frame
    Vector data is optional
    '''
    index: int
    light: dict[str, np.ndarray]
    color: dict[str, np.ndarray]
    other: dict[str, np.ndarray]
    combined: np.ndarray
    depth: np.ndarray
    albedo: np.ndarray
    normal: np.ndarray
    vector: np.ndarray | None = None

