#    Copyright 2025 ROI-based nnUNet Extension
#    Based on nnUNet by Division of Medical Image Computing, DKFZ, Heidelberg, Germany
#
#    Licensed under the Apache License, Version 2.0 (the "License");
#    you may not use this file except in compliance with the License.

"""
ROI Extraction Module for nnU-Net

This module provides functions to extract Region of Interest (ROI) from medical images
based on segmentation labels, significantly reducing memory requirements during
training and inference.

Key Features:
- Extract ROI from ground truth labels (training)
- Add safety margins in physical space (mm)
- Preserve spatial transformation information for restoration
- Support for random center perturbation (training augmentation)
"""

import numpy as np
from typing import Tuple, List, Optional, Union
from scipy.ndimage import find_objects


def extract_roi_from_mask(
    mask: np.ndarray,
    foreground_labels: Union[List[int], int],
    margin_voxels: Tuple[int, int, int] = (10, 10, 10),
    min_size_voxels: Optional[Tuple[int, int, int]] = None,
    random_offset_std: Optional[float] = None,
    rng: Optional[np.random.RandomState] = None
) -> Tuple[Tuple[int, int, int], Tuple[int, int, int]]:
    """
    Extract ROI bounding box from segmentation mask.
    
    This function identifies the bounding box of foreground labels and adds margins
    to ensure the ROI includes sufficient context around the target region.
    
    Args:
        mask: Segmentation mask, shape (x, y, z) or (1, x, y, z)
        foreground_labels: Foreground class labels (e.g., [1, 2, 3] for tumor classes)
                          Can be a single int or list of ints
        margin_voxels: Safety margin in voxels (x, y, z)
        min_size_voxels: Minimum ROI size in voxels (x, y, z)
        random_offset_std: Standard deviation for random center offset (voxels)
                          Used during training to simulate localization uncertainty
        rng: Random number generator for reproducibility
    
    Returns:
        (bbox_min, bbox_max): ROI bounding box coordinates
                             bbox_min: (x_min, y_min, z_min)
                             bbox_max: (x_max, y_max, z_max) - exclusive end
    
    Example:
        >>> mask = np.zeros((100, 100, 50))
        >>> mask[40:60, 45:65, 20:30] = 1  # Tumor region
        >>> bbox_min, bbox_max = extract_roi_from_mask(mask, foreground_labels=1, 
        ...                                            margin_voxels=(5, 5, 5))
        >>> print(bbox_min, bbox_max)
        (35, 40, 15) (65, 70, 35)
    """
    # Remove channel dimension if present
    if mask.ndim == 4:
        mask = mask[0]
    
    # Convert single label to list
    if isinstance(foreground_labels, int):
        foreground_labels = [foreground_labels]
    
    # Create foreground mask combining all specified labels
    fg_mask = np.zeros_like(mask, dtype=bool)
    for label in foreground_labels:
        fg_mask |= (mask == label)
    
    if not fg_mask.any():
        # No foreground found - return full image as ROI
        print("WARNING: No foreground found in mask, using full image extent")
        return (0, 0, 0), mask.shape
    
    # Find bounding box using numpy (fast)
    nonzero_coords = np.array(np.where(fg_mask))
    bbox_min = nonzero_coords.min(axis=1)
    bbox_max = nonzero_coords.max(axis=1) + 1  # +1 for exclusive end
    
    # Apply random offset to center (training augmentation)
    if random_offset_std is not None and random_offset_std > 0:
        if rng is None:
            rng = np.random.RandomState()
        
        # Calculate current center
        center = (bbox_min + bbox_max) / 2
        # Add random offset
        offset = rng.randn(3) * random_offset_std
        center_new = center + offset
        
        # Recalculate bbox around new center
        roi_size = bbox_max - bbox_min
        bbox_min = np.round(center_new - roi_size / 2).astype(int)
        bbox_max = bbox_min + roi_size
    
    # Add safety margin
    bbox_min = np.maximum(bbox_min - np.array(margin_voxels), 0)
    bbox_max = np.minimum(bbox_max + np.array(margin_voxels), mask.shape)
    
    # Ensure minimum size
    if min_size_voxels is not None:
        for i in range(3):
            current_size = bbox_max[i] - bbox_min[i]
            if current_size < min_size_voxels[i]:
                expand = (min_size_voxels[i] - current_size) // 2
                remainder = (min_size_voxels[i] - current_size) % 2
                bbox_min[i] = max(0, bbox_min[i] - expand)
                bbox_max[i] = min(mask.shape[i], bbox_max[i] + expand + remainder)
    
    return tuple(bbox_min.tolist()), tuple(bbox_max.tolist())


def compute_margin_in_voxels(
    margin_mm: Tuple[float, float, float],
    spacing: Tuple[float, float, float]
) -> Tuple[int, int, int]:
    """
    Convert physical space margin (mm) to voxel space.
    
    Args:
        margin_mm: Margin in millimeters (x, y, z)
        spacing: Voxel spacing in mm (x, y, z)
    
    Returns:
        Margin in voxels (x, y, z)
    
    Example:
        >>> margin_mm = (20, 20, 30)
        >>> spacing = (0.5, 0.5, 3.0)
        >>> compute_margin_in_voxels(margin_mm, spacing)
        (40, 40, 10)
    """
    return tuple(max(1, int(np.ceil(m / s))) for m, s in zip(margin_mm, spacing))


def crop_to_roi(
    data: np.ndarray,
    bbox_min: Tuple[int, int, int],
    bbox_max: Tuple[int, int, int]
) -> np.ndarray:
    """
    Crop data to ROI based on bounding box.
    
    Args:
        data: Data array with shape (c, x, y, z)
        bbox_min: ROI start coordinates (x, y, z)
        bbox_max: ROI end coordinates (x, y, z) - exclusive
    
    Returns:
        Cropped data (c, x_roi, y_roi, z_roi)
    
    Example:
        >>> data = np.random.rand(1, 100, 100, 50)
        >>> bbox_min, bbox_max = (35, 40, 15), (65, 70, 35)
        >>> roi_data = crop_to_roi(data, bbox_min, bbox_max)
        >>> print(roi_data.shape)
        (1, 30, 30, 20)
    """
    return data[:,
                bbox_min[0]:bbox_max[0],
                bbox_min[1]:bbox_max[1],
                bbox_min[2]:bbox_max[2]]


def restore_to_full_size(
    roi_data: np.ndarray,
    bbox_min: Tuple[int, int, int],
    original_shape: Tuple[int, int, int],
    fill_value: Union[int, float] = 0
) -> np.ndarray:
    """
    Restore ROI data to original full size.
    
    This function is typically used during inference to restore the segmentation
    result from ROI back to the full image size.
    
    Args:
        roi_data: ROI data with shape (c, x_roi, y_roi, z_roi)
        bbox_min: ROI start position in original image (x, y, z)
        original_shape: Original image shape (x, y, z)
        fill_value: Value to fill non-ROI regions (typically 0 for background)
    
    Returns:
        Full-size data (c, x, y, z)
    
    Example:
        >>> roi_data = np.ones((1, 30, 30, 20))
        >>> bbox_min = (35, 40, 15)
        >>> original_shape = (100, 100, 50)
        >>> full_data = restore_to_full_size(roi_data, bbox_min, original_shape)
        >>> print(full_data.shape)
        (1, 100, 100, 50)
    """
    n_channels = roi_data.shape[0]
    full_data = np.full((n_channels, *original_shape), fill_value, dtype=roi_data.dtype)
    
    roi_shape = roi_data.shape[1:]
    full_data[:,
              bbox_min[0]:bbox_min[0] + roi_shape[0],
              bbox_min[1]:bbox_min[1] + roi_shape[1],
              bbox_min[2]:bbox_min[2] + roi_shape[2]] = roi_data
    
    return full_data


def compute_roi_statistics(
    original_shape: Tuple[int, int, int],
    roi_bbox_min: Tuple[int, int, int],
    roi_bbox_max: Tuple[int, int, int]
) -> dict:
    """
    Compute statistics about ROI size reduction.
    
    Args:
        original_shape: Original image shape (x, y, z)
        roi_bbox_min: ROI start coordinates (x, y, z)
        roi_bbox_max: ROI end coordinates (x, y, z)
    
    Returns:
        Dictionary with:
        - 'roi_shape': ROI shape
        - 'original_volume': Original volume (voxels)
        - 'roi_volume': ROI volume (voxels)
        - 'reduction_percent': Size reduction percentage
    
    Example:
        >>> stats = compute_roi_statistics((512, 512, 150), (200, 200, 50), (300, 300, 100))
        >>> print(f"Size reduction: {stats['reduction_percent']:.1f}%")
        Size reduction: 98.7%
    """
    roi_shape = tuple(roi_bbox_max[i] - roi_bbox_min[i] for i in range(3))
    original_volume = np.prod(original_shape)
    roi_volume = np.prod(roi_shape)
    reduction_percent = 100 * (1 - roi_volume / original_volume)
    
    return {
        'roi_shape': roi_shape,
        'original_volume': original_volume,
        'roi_volume': roi_volume,
        'reduction_percent': reduction_percent
    }


# Convenience function for complete ROI extraction workflow
def extract_and_crop_roi(
    data: np.ndarray,
    seg: Optional[np.ndarray],
    foreground_labels: Union[List[int], int],
    spacing: Tuple[float, float, float],
    margin_mm: Tuple[float, float, float] = (20.0, 20.0, 20.0),
    min_roi_size_mm: Tuple[float, float, float] = (64.0, 64.0, 64.0),
    random_offset_std_mm: Optional[float] = None,
    rng: Optional[np.random.RandomState] = None,
    verbose: bool = True
) -> Tuple[np.ndarray, Optional[np.ndarray], dict]:
    """
    Complete workflow: extract ROI from segmentation and crop data.
    
    This is a high-level convenience function that combines all steps:
    1. Convert physical margins to voxel space
    2. Extract ROI bounding box from segmentation
    3. Crop data and segmentation to ROI
    4. Store transformation information for restoration
    
    Args:
        data: Image data (c, x, y, z)
        seg: Segmentation (1, x, y, z) or None
        foreground_labels: Labels to use for ROI extraction
        spacing: Voxel spacing in mm (x, y, z)
        margin_mm: Safety margin in mm
        min_roi_size_mm: Minimum ROI size in mm
        random_offset_std_mm: Std for random center offset in mm (training augmentation)
        rng: Random number generator
        verbose: Print progress information
    
    Returns:
        cropped_data: ROI-cropped data
        cropped_seg: ROI-cropped segmentation (or None)
        roi_info: Dictionary with transformation information:
            - 'bbox_min': ROI start position
            - 'bbox_max': ROI end position
            - 'original_shape': Original data shape
            - 'roi_shape': ROI shape
            - 'reduction_percent': Size reduction %
    
    Example:
        >>> data = np.random.rand(1, 512, 512, 150)
        >>> seg = np.zeros((1, 512, 512, 150))
        >>> seg[0, 200:300, 250:350, 50:100] = 1  # Tumor region
        >>> roi_data, roi_seg, info = extract_and_crop_roi(
        ...     data, seg, foreground_labels=1, 
        ...     spacing=(0.5, 0.5, 3.0), margin_mm=(20, 20, 30)
        ... )
        >>> print(f"Reduced size by {info['reduction_percent']:.1f}%")
    """
    if seg is None:
        # No segmentation available - return full data
        if verbose:
            print("WARNING: No segmentation provided, cannot extract ROI")
        return data, seg, {'bbox_min': None, 'bbox_max': None, 
                          'original_shape': data.shape[1:], 'roi_shape': data.shape[1:],
                          'reduction_percent': 0.0}
    
    # Convert margins from mm to voxels
    margin_voxels = compute_margin_in_voxels(margin_mm, spacing)
    min_size_voxels = compute_margin_in_voxels(min_roi_size_mm, spacing)
    
    # Convert random offset from mm to voxels
    random_offset_std_voxels = None
    if random_offset_std_mm is not None:
        # Use average spacing for offset std
        avg_spacing = np.mean(spacing)
        random_offset_std_voxels = random_offset_std_mm / avg_spacing
    
    # Extract ROI bounding box
    bbox_min, bbox_max = extract_roi_from_mask(
        seg,
        foreground_labels,
        margin_voxels,
        min_size_voxels,
        random_offset_std_voxels,
        rng
    )
    
    # Store original shape
    original_shape = data.shape[1:]
    
    # Crop data and segmentation
    cropped_data = crop_to_roi(data, bbox_min, bbox_max)
    cropped_seg = crop_to_roi(seg, bbox_min, bbox_max) if seg is not None else None
    
    # Compute statistics
    stats = compute_roi_statistics(original_shape, bbox_min, bbox_max)
    
    # Create info dict
    roi_info = {
        'bbox_min': bbox_min,
        'bbox_max': bbox_max,
        'original_shape': original_shape,
        **stats
    }
    
    if verbose:
        print(f"ROI extraction: {original_shape} -> {stats['roi_shape']} "
              f"(size reduction: {stats['reduction_percent']:.1f}%)")
    
    return cropped_data, cropped_seg, roi_info

