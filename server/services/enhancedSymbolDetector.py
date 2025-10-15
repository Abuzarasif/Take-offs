#!/usr/bin/env python3
"""
Enhanced Symbol Detection using Legend-First Approach
Combines OpenAI Vision legend extraction with OpenCV template matching
Based on research from Businessware Tech, ai-geometry-validator, and GenCAD
"""

import cv2
import numpy as np
import sys
from typing import List, Dict, Tuple, Optional
from legendExtractor import LegendExtractor
from symbolSegmentation import SymbolSegmentation

class EnhancedSymbolDetector:
    """
    Advanced symbol detection with:
    1. Automatic legend extraction (OpenAI Vision)
    2. Rotation-invariant template matching (Businessware approach)
    3. Contour validation (ai-geometry-validator method)
    4. Multi-scale detection
    """
    
    def __init__(self):
        self.legend_extractor = LegendExtractor()
        self.symbol_segmentation = SymbolSegmentation()
        self.legend_symbols = []
        self.template_cache = {}
    
    def extract_legend_and_create_templates(self, image: np.ndarray) -> Dict:
        """
        Step 1: Extract legend symbols and create templates
        This replaces hardcoded templates with drawing-specific symbols
        """
        print("🎯 Step 1: Extracting legend from drawing...", file=sys.stderr)
        
        legend_data = self.legend_extractor.extract_all_legend_data(image)
        self.legend_symbols = legend_data['symbols']
        
        print(f"✅ Extracted {len(self.legend_symbols)} symbols from legend", file=sys.stderr)
        for symbol in self.legend_symbols:
            print(f"  - {symbol['description']}: {symbol['type']}", file=sys.stderr)
        
        return legend_data
    
    def rotation_invariant_template_match(self, image: np.ndarray, template_data: Dict, 
                                         thick_mask: np.ndarray, threshold: float = 0.65) -> List[Dict]:
        """
        Step 2: Rotation-invariant template matching (Businessware's 5-step process)
        
        Process:
        1. Detect position candidates
        2. Calculate rotation angles
        3. Normalize orientation  
        4. Match templates
        5. Score confidence
        """
        detections = []
        
        # Get base template and rotated variants
        rotated_templates = template_data.get('rotated_templates', [])
        if not rotated_templates:
            return []
        
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if len(image.shape) == 3 else image
        
        # Try each rotated template
        for template_info in rotated_templates:
            template = template_info['template']
            angle = template_info['angle']
            
            # Multi-scale matching (from research)
            for scale in [0.6, 0.8, 1.0, 1.2, 1.5, 1.8]:
                scaled_template = cv2.resize(template, None, fx=scale, fy=scale)
                
                if (scaled_template.shape[0] > gray.shape[0] or 
                    scaled_template.shape[1] > gray.shape[1]):
                    continue
                
                # Try both polarities (architect recommendation)
                result1 = cv2.matchTemplate(gray, scaled_template, cv2.TM_CCOEFF_NORMED)
                result2 = cv2.matchTemplate(255 - gray, scaled_template, cv2.TM_CCOEFF_NORMED)
                result = np.maximum(result1, result2)
                
                locations = np.where(result >= threshold)
                
                for pt in zip(*locations[::-1]):
                    confidence = result[pt[1], pt[0]]
                    
                    # Calculate center
                    center_x = pt[0] + scaled_template.shape[1] // 2
                    center_y = pt[1] + scaled_template.shape[0] // 2
                    
                    # Filter by thick line mask (with dilation)
                    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
                    dilated_mask = cv2.dilate(thick_mask, kernel, iterations=1)
                    
                    # Bounds check
                    if (center_y >= dilated_mask.shape[0] or center_x >= dilated_mask.shape[1] or
                        center_y < 0 or center_x < 0):
                        continue
                    
                    # Check center is on blue line
                    if dilated_mask[center_y, center_x] == 0:
                        continue
                    
                    # ADDITIONAL CHECK: Verify this is actually on infrastructure by checking
                    # if a significant portion of the detection area overlaps with blue lines
                    # This prevents matching logos/text that happen to have a blue pixel nearby
                    template_h, template_w = scaled_template.shape[:2]
                    roi_x1 = max(0, pt[0])
                    roi_y1 = max(0, pt[1])
                    roi_x2 = min(dilated_mask.shape[1], pt[0] + template_w)
                    roi_y2 = min(dilated_mask.shape[0], pt[1] + template_h)
                    
                    if roi_x2 > roi_x1 and roi_y2 > roi_y1:
                        roi_mask = dilated_mask[roi_y1:roi_y2, roi_x1:roi_x2]
                        overlap_ratio = np.sum(roi_mask > 0) / (roi_mask.size + 1e-6)
                        
                        # Require at least 30% overlap with blue infrastructure
                        if overlap_ratio < 0.3:
                            continue
                    
                    detections.append({
                        'center': (center_x, center_y),
                        'size': max(scaled_template.shape),
                        'confidence': float(confidence * 100),
                        'angle': angle,
                        'scale': scale,
                        'symbol_type': template_data['type'],
                        'description': template_data['description'],
                        'method': 'rotation_invariant_template'
                    })
        
        return detections
    
    def contour_validation(self, image: np.ndarray, detection: Dict, 
                          thick_mask: np.ndarray) -> Dict:
        """
        Step 3: Validate detection using contour analysis (ai-geometry-validator method)
        Uses shape descriptors and Hough transforms for geometric validation
        """
        center = detection['center']
        size = detection.get('size', 30)
        
        # Extract ROI around detection
        half_size = size // 2
        x1 = max(0, center[0] - half_size)
        y1 = max(0, center[1] - half_size)
        x2 = min(image.shape[1], center[0] + half_size)
        y2 = min(image.shape[0], center[1] + half_size)
        
        roi = image[y1:y2, x1:x2]
        gray_roi = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY) if len(roi.shape) == 3 else roi
        
        # Find contours in ROI
        _, binary = cv2.threshold(gray_roi, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        validation_score = 0.0
        shape_metrics = {}
        
        if contours:
            # Get largest contour
            largest_contour = max(contours, key=cv2.contourArea)
            area = cv2.contourArea(largest_contour)
            perimeter = cv2.arcLength(largest_contour, True)
            
            if perimeter > 0:
                # Calculate shape metrics
                circularity = 4 * np.pi * area / (perimeter * perimeter)
                
                # Hough circle detection for circular symbols
                circles = cv2.HoughCircles(gray_roi, cv2.HOUGH_GRADIENT, 1, 20,
                                          param1=50, param2=30, minRadius=5, maxRadius=50)
                
                has_circle = circles is not None and len(circles[0]) > 0
                
                # Line detection for X patterns
                edges = cv2.Canny(gray_roi, 50, 150)
                lines = cv2.HoughLinesP(edges, 1, np.pi/180, threshold=20, 
                                       minLineLength=10, maxLineGap=5)
                
                has_lines = lines is not None and len(lines) >= 2
                
                # Calculate validation score based on symbol type
                symbol_type = detection.get('symbol_type', '')
                
                if 'circle' in symbol_type or 'hydrant' in symbol_type:
                    # Expect high circularity
                    validation_score = circularity * 0.7 + (0.3 if has_circle else 0)
                elif 'x' in symbol_type.lower() or 'valve' in symbol_type:
                    # Expect lines forming X pattern
                    validation_score = 0.5 + (0.5 if has_lines else 0)
                else:
                    # General shape validation
                    validation_score = 0.6
                
                shape_metrics = {
                    'circularity': float(circularity),
                    'has_circle': bool(has_circle),
                    'has_lines': bool(has_lines),
                    'area': float(area),
                    'perimeter': float(perimeter)
                }
        
        # Add validation to detection
        detection['validation_score'] = float(validation_score)
        detection['shape_metrics'] = shape_metrics
        detection['validated'] = validation_score > 0.4
        
        return detection
    
    def improve_blue_line_mask(self, thick_mask: np.ndarray) -> np.ndarray:
        """
        Step 4: Improve blue line mask preprocessing (Research recommendation)
        Uses erosion/dilation to create clean centerline search zones
        """
        print("🔧 Improving blue line mask with morphological operations...", file=sys.stderr)
        
        # Erosion to get centerline
        kernel_erode = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        centerline = cv2.erode(thick_mask, kernel_erode, iterations=2)
        
        # Dilation to create search zone around centerline
        kernel_dilate = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
        search_zone = cv2.dilate(centerline, kernel_dilate, iterations=1)
        
        # Clean up with opening/closing
        kernel_clean = np.ones((3,3), np.uint8)
        search_zone = cv2.morphologyEx(search_zone, cv2.MORPH_CLOSE, kernel_clean)
        search_zone = cv2.morphologyEx(search_zone, cv2.MORPH_OPEN, kernel_clean)
        
        return search_zone
    
    def detect_symbols_with_segmentation(self, image: np.ndarray, thick_mask: np.ndarray) -> List[Dict]:
        """
        NEW: Instance segmentation-based detection for overlapping symbols
        Pipeline:
        1. Legend extraction (if not done)
        2. Instance segmentation to separate overlapping symbols
        3. AI classification of each segmented symbol
        4. Confidence filtering
        """
        print("🎯 Starting INSTANCE SEGMENTATION detection pipeline...", file=sys.stderr)
        
        # Extract legend if not already done
        if not self.legend_symbols:
            self.extract_legend_and_create_templates(image)
        
        # Get proposed symbols for reference
        proposed_symbols = [s for s in self.legend_symbols if s.get('proposed', False)]
        print(f"  Reference: {len(proposed_symbols)} proposed symbols in legend", file=sys.stderr)
        
        # Step 1: Use instance segmentation to find and separate overlapping symbols
        segmented_symbols = self.symbol_segmentation.extract_all_symbols(image, thick_mask)
        
        print(f"\n🔬 Segmented {len(segmented_symbols)} individual symbols", file=sys.stderr)
        
        # Step 2: Analyze each segmented symbol
        all_detections = []
        for i, symbol_data in enumerate(segmented_symbols):
            print(f"\n  Analyzing symbol {i+1}/{len(segmented_symbols)}...", file=sys.stderr)
            
            # Get symbol properties
            center = symbol_data['center']
            crop = symbol_data['crop']
            bbox = symbol_data['bbox']
            
            # Try template matching first (faster)
            matched = False
            best_match_score = 0
            best_match_type = None
            
            for legend_symbol in proposed_symbols:
                if legend_symbol.get('template') is None:
                    continue
                
                # Skip non-blue symbols
                visual = legend_symbol.get('visual', {})
                if visual.get('color', '').lower() != 'blue':
                    continue
                
                # Quick template match on the crop
                template = legend_symbol['template']
                crop_gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if len(crop.shape) == 3 else crop
                
                # Try multiple scales
                for scale in [0.8, 1.0, 1.2]:
                    scaled_template = cv2.resize(template, None, fx=scale, fy=scale)
                    
                    if (scaled_template.shape[0] > crop_gray.shape[0] or 
                        scaled_template.shape[1] > crop_gray.shape[1]):
                        continue
                    
                    result = cv2.matchTemplate(crop_gray, scaled_template, cv2.TM_CCOEFF_NORMED)
                    _, max_val, _, _ = cv2.minMaxLoc(result)
                    
                    if max_val > best_match_score:
                        best_match_score = max_val
                        best_match_type = legend_symbol
                        matched = max_val > 0.65
            
            if matched and best_match_type:
                print(f"    ✅ Template match: {best_match_type['description']} (score: {best_match_score:.2f})", file=sys.stderr)
                detection = {
                    'center': center,
                    'bbox': bbox,
                    'size': max(bbox[2], bbox[3]),
                    'confidence': float(best_match_score * 100),
                    'symbol_type': best_match_type['type'],
                    'description': best_match_type['description'],
                    'method': 'instance_segmentation_template',
                    'validated': True,
                    'segmentation_id': symbol_data['id']
                }
                all_detections.append(detection)
            else:
                # No template match - return anyway for AI validation downstream
                print(f"    ⚠️  No template match (best: {best_match_score:.2f}), passing to AI for classification", file=sys.stderr)
                detection = {
                    'center': center,
                    'bbox': bbox,
                    'size': max(bbox[2], bbox[3]),
                    'confidence': float(best_match_score * 50),  # Lower confidence for non-matches
                    'symbol_type': 'unknown',
                    'description': 'Segmented symbol - needs AI classification',
                    'method': 'instance_segmentation_ai_pending',
                    'validated': False,  # Will be validated by AI downstream
                    'segmentation_id': symbol_data['id']
                }
                all_detections.append(detection)
        
        print(f"\n✅ Instance segmentation pipeline complete: {len(all_detections)} symbols detected", file=sys.stderr)
        return all_detections
    
    def detect_symbols_on_infrastructure(self, image: np.ndarray, thick_mask: np.ndarray) -> List[Dict]:
        """
        Complete detection pipeline combining all research methods:
        1. Legend extraction (if not done)
        2. Rotation-invariant matching
        3. Contour validation  
        4. Confidence filtering
        """
        print("🎯 Starting enhanced symbol detection pipeline...", file=sys.stderr)
        
        # Extract legend if not already done
        if not self.legend_symbols:
            self.extract_legend_and_create_templates(image)
        
        # Improve mask
        improved_mask = self.improve_blue_line_mask(thick_mask)
        
        all_detections = []
        
        # Match each legend symbol - ONLY PROPOSED SYMBOLS
        for symbol_data in self.legend_symbols:
            if symbol_data.get('template') is None:
                continue
            
            # Filter to proposed symbols only (architect fix)
            if not symbol_data.get('proposed', False):
                print(f"  Skipping non-proposed symbol: {symbol_data['description']}", file=sys.stderr)
                continue
            
            # Additional filter: only blue symbols (proposed watermain symbols)
            visual = symbol_data.get('visual', {})
            if visual.get('color', '').lower() != 'blue':
                print(f"  Skipping non-blue symbol: {symbol_data['description']}", file=sys.stderr)
                continue
            
            print(f"  Matching PROPOSED symbol: {symbol_data['description']}", file=sys.stderr)
            
            # Rotation-invariant template matching
            detections = self.rotation_invariant_template_match(
                image, symbol_data, improved_mask, threshold=0.65
            )
            
            # Validate each detection with contours
            validated_detections = []
            for det in detections:
                validated_det = self.contour_validation(image, det, improved_mask)
                
                # Only keep validated detections
                if validated_det.get('validated', False):
                    validated_detections.append(validated_det)
            
            all_detections.extend(validated_detections)
            print(f"    Found {len(validated_detections)} validated matches", file=sys.stderr)
        
        # Apply NMS to remove duplicates
        final_detections = self._apply_nms(all_detections)
        
        print(f"✅ Final result: {len(final_detections)} symbols detected", file=sys.stderr)
        return final_detections
    
    def _apply_nms(self, detections: List[Dict], overlap_threshold: float = 0.3) -> List[Dict]:
        """Non-maximum suppression to remove overlapping detections"""
        if not detections:
            return []
        
        # Sort by confidence
        detections.sort(key=lambda x: x.get('confidence', 0) + x.get('validation_score', 0) * 50, reverse=True)
        
        final_detections = []
        
        for detection in detections:
            is_duplicate = False
            
            for existing in final_detections:
                # Calculate distance
                dist = np.sqrt((detection['center'][0] - existing['center'][0])**2 + 
                             (detection['center'][1] - existing['center'][1])**2)
                max_size = max(detection.get('size', 30), existing.get('size', 30))
                overlap_ratio = (max_size - dist) / max_size
                
                if overlap_ratio > overlap_threshold:
                    is_duplicate = True
                    break
            
            if not is_duplicate:
                final_detections.append(detection)
        
        return final_detections
