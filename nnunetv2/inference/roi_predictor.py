#    Copyright 2025 ROI-based nnUNet Extension
#    Based on nnUNet by Division of Medical Image Computing, DKFZ, Heidelberg, Germany
#
#    Licensed under the Apache License, Version 2.0 (the "License");
#    you may not use this file except in compliance with the License.

"""
ROI-based Predictor for nnU-Net Inference

This module provides prediction utilities that work with ROI-based models.
It handles the restoration of predictions from ROI space back to full image space.

Note: This is a simplified version. For full inference pipeline integration,
      additional modifications to nnUNetPredictor may be required.
"""

import numpy as np
from typing import Tuple, List, Union, Optional
from pathlib import Path

from nnunetv2.preprocessing.roi_extraction import (
    extract_roi_from_mask,
    crop_to_roi,
    restore_to_full_size,
    compute_margin_in_voxels
)


class ROIPredictionHelper:
    """
    Helper class for ROI-based prediction workflow.
    
    This class assists in:
    1. Extracting ROI from coarse segmentation (inference)
    2. Restoring predictions to full size
    3. Managing spatial transformations
    
    Usage:
        # During inference
        helper = ROIPredictionHelper(margin_mm=(30, 30, 30))
        
        # Extract ROI from coarse segmentation
        roi_data, roi_info = helper.extract_roi_for_inference(
            data, coarse_seg, spacing
        )
        
        # Run prediction on ROI...
        roi_prediction = model.predict(roi_data)
        
        # Restore to full size
        full_prediction = helper.restore_prediction(roi_prediction, roi_info)
    """
    
    def __init__(self, 
                 foreground_labels: Union[List[int], int] = 1,
                 margin_mm: Tuple[float, float, float] = (30.0, 30.0, 30.0),
                 min_roi_size_mm: Tuple[float, float, float] = (80.0, 80.0, 80.0),
                 verbose: bool = True):
        """
        Initialize ROI Prediction Helper.
        
        Args:
            foreground_labels: Labels to extract ROI from
            margin_mm: Safety margin in mm (larger than training for safety)
            min_roi_size_mm: Minimum ROI size in mm
            verbose: Print information
        """
        self.foreground_labels = foreground_labels
        self.margin_mm = margin_mm
        self.min_roi_size_mm = min_roi_size_mm
        self.verbose = verbose
    
    def extract_roi_for_inference(
        self,
        data: np.ndarray,
        coarse_seg: np.ndarray,
        spacing: Tuple[float, float, float]
    ) -> Tuple[np.ndarray, dict]:
        """
        Extract ROI from data based on coarse segmentation.
        
        This is used during two-stage inference:
        Stage 1: Coarse segmentation (low-res or fast model)
        Stage 2: Fine segmentation on ROI (high-res model)
        
        Args:
            data: Image data (c, x, y, z)
            coarse_seg: Coarse segmentation (1, x, y, z)
            spacing: Voxel spacing in mm (x, y, z)
        
        Returns:
            roi_data: Cropped data
            roi_info: Dict with transformation info for restoration
        """
        # Convert margins to voxels
        margin_voxels = compute_margin_in_voxels(self.margin_mm, spacing)
        min_size_voxels = compute_margin_in_voxels(self.min_roi_size_mm, spacing)
        
        # Extract ROI bbox
        bbox_min, bbox_max = extract_roi_from_mask(
            coarse_seg,
            self.foreground_labels,
            margin_voxels,
            min_size_voxels,
            random_offset_std=None,  # No random offset during inference
            rng=None
        )
        
        # Store original shape
        original_shape = data.shape[1:]
        
        # Crop data
        roi_data = crop_to_roi(data, bbox_min, bbox_max)
        
        # Create info dict
        roi_info = {
            'bbox_min': bbox_min,
            'bbox_max': bbox_max,
            'original_shape': original_shape,
            'roi_shape': roi_data.shape[1:]
        }
        
        if self.verbose:
            reduction = 100 * (1 - np.prod(roi_info['roi_shape']) / np.prod(original_shape))
            print(f"ROI extraction for inference:")
            print(f"  Original shape: {original_shape}")
            print(f"  ROI shape: {roi_info['roi_shape']}")
            print(f"  Size reduction: {reduction:.1f}%")
        
        return roi_data, roi_info
    
    def restore_prediction(
        self,
        roi_prediction: np.ndarray,
        roi_info: dict,
        fill_value: int = 0
    ) -> np.ndarray:
        """
        Restore ROI prediction to full image size.
        
        Args:
            roi_prediction: Prediction on ROI (c, x_roi, y_roi, z_roi)
            roi_info: ROI information dict from extract_roi_for_inference
            fill_value: Background value (typically 0)
        
        Returns:
            Full-size prediction (c, x, y, z)
        """
        full_prediction = restore_to_full_size(
            roi_prediction,
            roi_info['bbox_min'],
            roi_info['original_shape'],
            fill_value
        )
        
        if self.verbose:
            print(f"Restored prediction to full size: {full_prediction.shape}")
        
        return full_prediction
    
    def extract_roi_from_manual_input(
        self,
        data: np.ndarray,
        spacing: Tuple[float, float, float],
        center_point: Optional[Tuple[int, int, int]] = None,
        bbox_points: Optional[Tuple[Tuple[int, int, int], Tuple[int, int, int]]] = None,
        roi_size_mm: Optional[Tuple[float, float, float]] = None
    ) -> Tuple[np.ndarray, dict]:
        """
        Extract ROI from manual user input (for interactive inference).
        
        User can provide:
        - center_point: Click on tumor center
        - bbox_points: Two diagonal points of bounding box
        - roi_size_mm: Fixed ROI size around center
        
        Args:
            data: Image data (c, x, y, z)
            spacing: Voxel spacing (x, y, z)
            center_point: Center point (x, y, z) in voxel coordinates
            bbox_points: Two bbox corners ((x1,y1,z1), (x2,y2,z2))
            roi_size_mm: ROI size in mm (used with center_point)
        
        Returns:
            roi_data: Cropped data
            roi_info: ROI information dict
        
        Example:
            >>> # User clicks on tumor at (250, 280, 75)
            >>> roi_data, roi_info = helper.extract_roi_from_manual_input(
            ...     data, spacing, center_point=(250, 280, 75), 
            ...     roi_size_mm=(100, 100, 80)
            ... )
        """
        original_shape = data.shape[1:]
        
        if center_point is not None:
            # Extract ROI around center point
            if roi_size_mm is None:
                # Use default: 2x margin
                roi_size_mm = tuple(2 * m for m in self.margin_mm)
            
            # Convert ROI size to voxels
            roi_size_voxels = tuple(
                int(roi_size_mm[i] / spacing[i]) for i in range(3)
            )
            
            # Calculate bbox
            half_size = tuple(s // 2 for s in roi_size_voxels)
            bbox_min = tuple(max(0, center_point[i] - half_size[i]) for i in range(3))
            bbox_max = tuple(min(original_shape[i], center_point[i] + half_size[i]) 
                           for i in range(3))
            
            if self.verbose:
                print(f"Manual ROI extraction (center point mode):")
                print(f"  Center: {center_point}")
                print(f"  ROI size (mm): {roi_size_mm}")
                print(f"  ROI size (voxels): {roi_size_voxels}")
        
        elif bbox_points is not None:
            # Use provided bounding box
            point1, point2 = bbox_points
            bbox_min = tuple(min(point1[i], point2[i]) for i in range(3))
            bbox_max = tuple(max(point1[i], point2[i]) for i in range(3))
            
            # Add safety margin
            margin_voxels = compute_margin_in_voxels(self.margin_mm, spacing)
            bbox_min = tuple(max(0, bbox_min[i] - margin_voxels[i]) for i in range(3))
            bbox_max = tuple(min(original_shape[i], bbox_max[i] + margin_voxels[i]) 
                           for i in range(3))
            
            if self.verbose:
                print(f"Manual ROI extraction (bbox mode):")
                print(f"  User bbox: {point1} -> {point2}")
                print(f"  With margin: {bbox_min} -> {bbox_max}")
        
        else:
            raise ValueError("Must provide either center_point or bbox_points")
        
        # Crop data
        roi_data = crop_to_roi(data, bbox_min, bbox_max)
        
        # Create info dict
        roi_info = {
            'bbox_min': bbox_min,
            'bbox_max': bbox_max,
            'original_shape': original_shape,
            'roi_shape': roi_data.shape[1:]
        }
        
        if self.verbose:
            reduction = 100 * (1 - np.prod(roi_info['roi_shape']) / np.prod(original_shape))
            print(f"  ROI shape: {roi_info['roi_shape']}")
            print(f"  Size reduction: {reduction:.1f}%")
        
        return roi_data, roi_info


def example_two_stage_inference():
    """
    Example of two-stage ROI-based inference workflow.
    
    This demonstrates the complete process:
    1. Stage 1: Coarse segmentation (full image, low-res or fast model)
    2. Stage 2: Fine segmentation (ROI only, high-res model)
    3. Combine results
    """
    print("="*60)
    print("Example: Two-Stage ROI Inference")
    print("="*60)
    
    # Simulate data
    print("\n[1] Load test image")
    data = np.random.rand(1, 512, 512, 150).astype(np.float32)
    spacing = (0.5, 0.5, 3.0)  # mm
    print(f"    Image shape: {data.shape}")
    print(f"    Spacing: {spacing} mm")
    
    # Stage 1: Coarse segmentation
    print("\n[2] Stage 1: Coarse segmentation (simulated)")
    coarse_seg = np.zeros((1, 512, 512, 150), dtype=np.int8)
    coarse_seg[0, 200:300, 250:350, 50:100] = 1  # Simulate tumor detection
    print(f"    Detected tumor region")
    
    # Stage 2: Extract ROI
    print("\n[3] Stage 2: Extract ROI for fine segmentation")
    helper = ROIPredictionHelper(
        foreground_labels=1,
        margin_mm=(30, 30, 30),
        verbose=True
    )
    
    roi_data, roi_info = helper.extract_roi_for_inference(data, coarse_seg, spacing)
    
    # Stage 2: Fine segmentation (simulated)
    print("\n[4] Run fine segmentation on ROI")
    # In practice: roi_prediction = fine_model.predict(roi_data)
    roi_prediction = np.random.randint(0, 4, size=roi_data.shape).astype(np.int8)
    print(f"    ROI prediction shape: {roi_prediction.shape}")
    
    # Restore to full size
    print("\n[5] Restore prediction to full size")
    full_prediction = helper.restore_prediction(roi_prediction, roi_info)
    print(f"    Final prediction shape: {full_prediction.shape}")
    
    print("\n✓ Two-stage inference complete!")
    print("="*60)


if __name__ == "__main__":
    # Run example
    example_two_stage_inference()

