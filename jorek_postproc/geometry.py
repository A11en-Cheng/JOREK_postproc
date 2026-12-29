"""
Device geometry definitions and mask management.

This module defines geometric regions (masks) for different tokamak devices,
supporting easy extension with new devices.
"""

import numpy as np
from typing import Dict, Tuple, Callable, Optional, Type
from abc import ABC, abstractmethod
from .data_models import DeviceGeometry

class BaseDevice(ABC):
    """
    Abstract base class for device definitions.
    """
    name: str
    default_xpoints: Optional[np.ndarray] = None

    @abstractmethod
    def get_masks_and_angles(
        self, 
        R: np.ndarray, 
        Z: np.ndarray, 
        debug: bool = False
    ) -> Tuple[Dict[str, np.ndarray], Dict[str, Tuple[int, int]]]:
        """
        Generate masks and view angles for the device.
        """
        pass

class EXL50UDevice(BaseDevice):
    name = "EXL50U"
    # Default X-points for EXL50-U: [R1, Z1], [R2, Z2]
    default_xpoints = np.array([
        [0.72, 0.877], 
        [0.72, -0.877]
    ])

    def get_masks_and_angles(self, R, Z, debug=False):
        masks = {
            'mask_UO': (R >= 0.6) & (R <= 1.1) & (Z >= 1.0) & (Z <= 1.6),
            'mask_LO': (R >= 0.6) & (R <= 1.1) & (Z <= -1.0) & (Z >= -1.6),
            'mask_UI': (R >= 0.3) & (R <= 0.6) & (Z <= 1.2) & (Z >= 0.75),
            'mask_LI': (R >= 0.3) & (R <= 0.6) & (Z <= -0.75) & (Z >= -1.2),
        }
        
        angles = {
            'mask_UO': (44, 15),    # Upper Outer
            'mask_LO': (-44, -15),  # Lower Outer
            'mask_UI': (24, 168),   # Upper Inner
            'mask_LI': (-24, -168), # Lower Inner
        }
        
        if debug:
            print("[Geometry] Created EXL50-U device masks")
        return masks, angles


def _distance_to_polyline(R, Z, points):
    """Return the shortest distance from each coordinate to a polyline."""
    distances = np.full(np.broadcast(R, Z).shape, np.inf, dtype=float)
    for start, end in zip(points[:-1], points[1:]):
        segment = end - start
        length_squared = np.dot(segment, segment)
        if length_squared == 0:
            distance_squared = (R - start[0]) ** 2 + (Z - start[1]) ** 2
        else:
            projection = ((R - start[0]) * segment[0] +
                          (Z - start[1]) * segment[1]) / length_squared
            projection = np.clip(projection, 0.0, 1.0)
            closest_R = start[0] + projection * segment[0]
            closest_Z = start[1] + projection * segment[1]
            distance_squared = (R - closest_R) ** 2 + (Z - closest_Z) ** 2
        distances = np.minimum(distances, distance_squared)
    return np.sqrt(distances)


class EHL2Device(BaseDevice):
    name = "EHL-2"
    # EHL-2 X points are retained as metadata, but its complex divertor
    # boundary should use the generic contour sorter in the reshaper.
    default_xpoints = np.array([
        [0.827, 1.393],
        [0.827, -1.394]
    ])

    _inner_lower = np.array([
        [0.505, -0.859], [0.567, -0.905], [0.585, -0.947],
        [0.598, -1.003], [0.613, -1.073], [0.623, -1.149],
        [0.633, -1.230], [0.614, -1.265], [0.600, -1.298],
        [0.600, -1.520], [0.719, -1.566], [0.782, -1.594],
        [0.859, -1.670], [0.878, -1.650], [0.797, -1.575],
        [0.745, -1.547], [0.612, -1.509], [0.612, -1.300],
        [0.625, -1.272], [0.646, -1.232], [0.640, -1.185],
        [0.639, -1.150], [0.632, -1.100], [0.625, -1.056],
        [0.614, -0.999], [0.600, -0.946], [0.584, -0.893],
        [0.521, -0.843], [0.505, -0.859],
    ])
    _outer_lower = np.array([
        [0.903, -1.704], [1.055, -2.100], [1.219, -2.100],
        [1.270, -2.100], [1.270, -1.871], [1.270, -1.663],
        [1.224, -1.568], [1.213, -1.495], [1.217, -1.418],
        [1.228, -1.359], [1.359, -1.261], [1.347, -1.247],
        [1.199, -1.345], [1.182, -1.422], [1.175, -1.497],
        [1.184, -1.559], [1.195, -1.607], [1.208, -1.639],
        [1.235, -1.672], [1.235, -1.781], [1.235, -2.050],
        [1.235, -2.050], [1.060, -2.050], [0.929, -1.691],
        [0.903, -1.704],
    ])

    def get_masks_and_angles(self, R, Z, debug=False):
        # The input coordinates are boundary samples, so a narrow distance band
        # selects each divertor leg without filling the space between legs.
        tolerance = 0.018
        inner_upper = self._inner_lower * np.array([1.0, -1.0])
        outer_upper = self._outer_lower * np.array([1.0, -1.0])
        masks = {
            'mask_LI': _distance_to_polyline(R, Z, self._inner_lower) <= tolerance,
            'mask_LO': _distance_to_polyline(R, Z, self._outer_lower) <= tolerance,
            'mask_UI': _distance_to_polyline(R, Z, inner_upper) <= tolerance,
            'mask_UO': _distance_to_polyline(R, Z, outer_upper) <= tolerance,
        }
        angles = {
            'mask_LI': (-35, -160),
            'mask_LO': (-50, -25),
            'mask_UI': (35, 160),
            'mask_UO': (50, 25),
        }
        if debug:
            print("[Geometry] Created EHL-2 device masks")
        return masks, angles


class ITERDevice(BaseDevice):
    name = "ITER"
    default_xpoints = None # ITER might not need default xpoints or they are different

    def get_masks_and_angles(self, R, Z, debug=False):
        masks = {
            'mask_UO': (R >= 3.0) & (R <= 3.5) & (Z >= 2.5) & (Z <= 3.0),
            'mask_LO': (R >= 3.0) & (R <= 3.5) & (Z <= -2.4) & (Z >= -3.0),
            'mask_UI': (R >= 2.2) & (R <= 2.5) & (Z <= 2.8) & (Z >= 2.3),
            'mask_LI': (R >= 2.2) & (R <= 2.5) & (Z <= -2.0) & (Z >= -2.8),
        }
        
        angles = {
            'mask_UO': (40, 45),     # Upper Outer
            'mask_LO': (-40, -45),   # Lower Outer
            'mask_UI': (24, 150),    # Upper Inner
            'mask_LI': (-20, -150),  # Lower Inner
        }
        
        if debug:
            print("[Geometry] Created ITER device masks")
        return masks, angles

# Registry for devices
_DEVICE_REGISTRY: Dict[str, BaseDevice] = {
    'EXL50U': EXL50UDevice(),
    'EHL2': EHL2Device(),
    'EHL-2': EHL2Device(),
    'ITER': ITERDevice(),
}

def get_device_instance(device_name: str) -> BaseDevice:
    """
    Get the device instance by name.
    """
    device_name_upper = device_name.upper()
    if device_name_upper in _DEVICE_REGISTRY:
        return _DEVICE_REGISTRY[device_name_upper]
    else:
        raise ValueError(f"Unknown device: {device_name}. Supported: {list(_DEVICE_REGISTRY.keys())}")

def get_device_geometry(
    device_name: str,
    R: np.ndarray,
    Z: np.ndarray,
    xpoints: Optional[np.ndarray] = None,
    debug: bool = False
) -> DeviceGeometry:
    """
    Get DeviceGeometry data object (backward compatibility wrapper).
    """
    device = get_device_instance(device_name)
    
    # Use provided xpoints or default from device
    final_xpoints = xpoints if xpoints is not None else device.default_xpoints
    
    # Generate masks if R and Z are provided
    if R is not None and Z is not None:
        masks, angles = device.get_masks_and_angles(R, Z, debug)
    else:
        masks, angles = {}, {}
        
    return DeviceGeometry(
        name=device.name,
        masks=masks,
        view_angles=angles,
        xpoints=final_xpoints
    )

def register_custom_device(
    device_name: str,
    device_class: Type[BaseDevice]
) -> None:
    """
    Register a custom device class.
    """
    _DEVICE_REGISTRY[device_name.upper()] = device_class()
    print(f"[Geometry] Custom device '{device_name}' registered")
