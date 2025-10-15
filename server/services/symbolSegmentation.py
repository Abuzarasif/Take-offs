#!/usr/bin/env python3
"""
Instance Segmentation for Overlapping Symbols
Uses OpenCV morphological operations and watershed algorithm to separate touching/overlapping symbols
"""

import cv2
import numpy as np
import sys
from typing import List, Dict, Tuple

class SymbolSegmentation:
    """
    Segments overlapping symbols on infrastructure lines
    Uses distance transform + watershed for instance segmentation
    """
    
    def __init__(self):
        pass
    
    def find_symbol_regions(self, thick_blue_mask: np.ndarray) -> List[Dict]:
        """
        Find regions where symbols are located (thicker parts of blue lines)
        Returns list of bounding boxes for potential symbol locations
        """
        print("🔍 Finding symbol regions on blue infrastructure...", file=sys.stderr)
        
        # Morphological closing to connect nearby regions
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
        closed = cv2.morphologyEx(thick_blue_mask, cv2.MORPH_CLOSE, kernel)
        
        # Find contours of the closed mask
        contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        # Filter for regions that are likely symbol clusters
        # Symbols create thicker/wider areas compared to just lines
        regions = []
        for contour in contours:
            area = cv2.contourArea(contour)
            if area < 100:  # Too small to be a symbol
                continue
            
            x, y, w, h = cv2.boundingRect(contour)
            
            # Calculate aspect ratio and compactness
            aspect_ratio = max(w, h) / (min(w, h) + 1e-6)
            
            regions.append({
                'bbox': (x, y, w, h),
                'area': area,
                'aspect_ratio': aspect_ratio,
                'contour': contour
            })
        
        print(f"  Found {len(regions)} potential symbol regions", file=sys.stderr)
        return regions
    
    def segment_overlapping_symbols(self, blue_mask: np.ndarray, region_bbox: Tuple) -> List[Dict]:
        """
        Segment overlapping symbols within a region using watershed algorithm
        Returns individual symbol masks and their properties
        """
        x, y, w, h = region_bbox
        
        # Extract region of interest
        roi_mask = blue_mask[y:y+h, x:x+w].copy()
        
        if roi_mask.sum() == 0:
            return []
        
        # STEP 1: Distance transform - find centers of symbols
        dist_transform = cv2.distanceTransform(roi_mask, cv2.DIST_L2, 5)
        
        # STEP 2: Threshold to get sure foreground (symbol centers)
        _, sure_fg = cv2.threshold(dist_transform, 0.3 * dist_transform.max(), 255, 0)
        sure_fg = np.uint8(sure_fg)
        
        # STEP 3: Find unknown region (between symbols and background)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        sure_bg = cv2.dilate(roi_mask, kernel, iterations=3)
        unknown = cv2.subtract(sure_bg, sure_fg)
        
        # STEP 4: Label connected components (markers for watershed)
        _, markers = cv2.connectedComponents(sure_fg)
        markers = markers + 1  # Add 1 so background is not 0
        markers[unknown == 255] = 0  # Mark unknown regions as 0
        
        # STEP 5: Apply watershed
        roi_bgr = cv2.cvtColor(roi_mask, cv2.COLOR_GRAY2BGR)
        markers = cv2.watershed(roi_bgr, markers)
        
        # STEP 6: Extract individual symbols
        symbols = []
        unique_labels = np.unique(markers)
        
        for label in unique_labels:
            if label <= 1:  # Skip background (0) and border (-1)
                continue
            
            # Create mask for this symbol
            symbol_mask = np.zeros_like(roi_mask)
            symbol_mask[markers == label] = 255
            
            # Get bounding box of symbol
            contours, _ = cv2.findContours(symbol_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if not contours:
                continue
            
            symbol_contour = max(contours, key=cv2.contourArea)
            sx, sy, sw, sh = cv2.boundingRect(symbol_contour)
            
            # Convert to global coordinates
            global_x = x + sx
            global_y = y + sy
            
            # Calculate center
            center_x = global_x + sw // 2
            center_y = global_y + sh // 2
            
            symbols.append({
                'mask': symbol_mask,
                'bbox': (global_x, global_y, sw, sh),
                'center': (center_x, center_y),
                'area': cv2.contourArea(symbol_contour),
                'contour': symbol_contour
            })
        
        return symbols
    
    def extract_all_symbols(self, image: np.ndarray, thick_blue_mask: np.ndarray) -> List[Dict]:
        """
        Main pipeline: Find regions, segment overlapping symbols, extract each one
        Returns list of individual symbol dictionaries with crops and metadata
        """
        print("=" * 80, file=sys.stderr)
        print("🔬 INSTANCE SEGMENTATION: Separating overlapping symbols", file=sys.stderr)
        print("=" * 80, file=sys.stderr)
        
        # Step 1: Find regions where symbols might be
        regions = self.find_symbol_regions(thick_blue_mask)
        
        # Step 2: Segment overlapping symbols in each region
        all_symbols = []
        for i, region in enumerate(regions):
            print(f"\n🔬 Segmenting region {i+1}/{len(regions)}...", file=sys.stderr)
            
            symbols_in_region = self.segment_overlapping_symbols(
                thick_blue_mask, 
                region['bbox']
            )
            
            print(f"  Found {len(symbols_in_region)} individual symbols in this region", file=sys.stderr)
            
            # Step 3: Extract crops for each symbol
            for j, symbol in enumerate(symbols_in_region):
                sx, sy, sw, sh = symbol['bbox']
                
                # Add padding around symbol for better context
                pad = 20
                x1 = max(0, sx - pad)
                y1 = max(0, sy - pad)
                x2 = min(image.shape[1], sx + sw + pad)
                y2 = min(image.shape[0], sy + sh + pad)
                
                # Extract crop
                crop = image[y1:y2, x1:x2].copy()
                
                # Add crop to symbol data
                symbol['crop'] = crop
                symbol['crop_bbox'] = (x1, y1, x2 - x1, y2 - y1)
                symbol['id'] = f"region{i}_symbol{j}"
                
                all_symbols.append(symbol)
                
                print(f"    Symbol {j+1}: center={symbol['center']}, size={sw}x{sh}", file=sys.stderr)
        
        print(f"\n✅ Instance segmentation complete: {len(all_symbols)} individual symbols extracted", file=sys.stderr)
        return all_symbols
