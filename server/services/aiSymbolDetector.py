#!/usr/bin/env python3
"""
AI-Inspired Symbol Detection System
Based on YOLOv11 research but implemented with OpenCV + advanced computer vision
Mimics deep learning benefits: multi-scale detection, feature learning, confidence scoring
"""

import cv2
import numpy as np
import sys
from typing import List, Dict, Tuple, Optional
# Import clustering with fallback
try:
    from sklearn.cluster import DBSCAN
    SKLEARN_AVAILABLE = True
except ImportError:
    SKLEARN_AVAILABLE = False
    DBSCAN = None
    print("sklearn not available, using simple clustering", file=sys.stderr)

try:
    from scipy.spatial.distance import cdist
    from scipy.ndimage import label, center_of_mass
    SCIPY_AVAILABLE = True
except ImportError:
    SCIPY_AVAILABLE = False
    print("scipy not available, using fallback methods", file=sys.stderr)

class AISymbolDetector:
    """Advanced AI-inspired symbol detection using multi-scale analysis and feature learning"""
    
    def __init__(self):
        self.hydrant_templates = self._create_hydrant_templates()
        self.stop_valve_templates = self._create_stop_valve_templates()
        self.feature_extractors = self._initialize_feature_extractors()
        
    def _create_hydrant_templates(self) -> List[np.ndarray]:
        """Create multiple hydrant circle templates at different scales and styles"""
        templates = []
        
        # Perfect circles at different radii
        for radius in [8, 12, 16, 20, 25, 30]:
            template = np.zeros((radius*3, radius*3), dtype=np.uint8)
            cv2.circle(template, (radius*3//2, radius*3//2), radius, (255,), 2)
            templates.append(template)
            
            # Filled circles
            filled_template = np.zeros((radius*3, radius*3), dtype=np.uint8)
            cv2.circle(filled_template, (radius*3//2, radius*3//2), radius, (255,), -1)
            templates.append(filled_template)
            
            # Double circles (common in technical drawings)
            double_template = np.zeros((radius*3, radius*3), dtype=np.uint8)
            cv2.circle(double_template, (radius*3//2, radius*3//2), radius, (255,), 2)
            cv2.circle(double_template, (radius*3//2, radius*3//2), int(radius*0.7), (255,), 1)
            templates.append(double_template)
        
        print(f"🔧 AI-DETECTOR: Created {len(templates)} hydrant templates", file=sys.stderr)
        return templates
    
    def _create_stop_valve_templates(self) -> List[np.ndarray]:
        """Create multiple X-pattern stop valve templates at different scales and angles"""
        templates = []
        
        for size in [16, 20, 24, 28, 32]:
            for angle_offset in [0, 15, 30, 45]:  # Rotational invariance
                template = np.zeros((size*2, size*2), dtype=np.uint8)
                center = (size, size)
                
                # Draw X pattern with angle offset
                angle1 = 45 + angle_offset
                angle2 = 135 + angle_offset
                
                # Line 1
                x1 = int(center[0] + size * 0.6 * np.cos(np.radians(angle1)))
                y1 = int(center[1] + size * 0.6 * np.sin(np.radians(angle1)))
                x2 = int(center[0] - size * 0.6 * np.cos(np.radians(angle1)))
                y2 = int(center[1] - size * 0.6 * np.sin(np.radians(angle1)))
                cv2.line(template, (x1, y1), (x2, y2), (255,), 2)
                
                # Line 2
                x3 = int(center[0] + size * 0.6 * np.cos(np.radians(angle2)))
                y3 = int(center[1] + size * 0.6 * np.sin(np.radians(angle2)))
                x4 = int(center[0] - size * 0.6 * np.cos(np.radians(angle2)))
                y4 = int(center[1] - size * 0.6 * np.sin(np.radians(angle2)))
                cv2.line(template, (x3, y3), (x4, y4), (255,), 2)
                
                templates.append(template)
                
                # Also create thicker line version
                thick_template = template.copy()
                cv2.line(thick_template, (x1, y1), (x2, y2), (255,), 3)
                cv2.line(thick_template, (x3, y3), (x4, y4), (255,), 3)
                templates.append(thick_template)
        
        print(f"🔧 AI-DETECTOR: Created {len(templates)} stop valve X-templates", file=sys.stderr)
        return templates
        
    def _initialize_feature_extractors(self) -> Dict:
        """Initialize various feature extractors mimicking CNN layers"""
        return {
            'edge_detector': cv2.getGaborKernel((21, 21), 5, 0, 10, 0.5, 0, ktype=cv2.CV_32F),
            'corner_detector': cv2.getGaborKernel((21, 21), 5, np.pi/4, 10, 0.5, 0, ktype=cv2.CV_32F),
            'blob_detector': self._create_blob_detector()
        }
    
    def extract_advanced_features(self, image: np.ndarray, mask: np.ndarray) -> Dict:
        """Extract multi-scale features from image region (mimics CNN feature extraction)"""
        
        # Apply mask to focus on blue thick lines region
        masked_image = cv2.bitwise_and(image, image, mask=mask)
        gray = cv2.cvtColor(masked_image, cv2.COLOR_BGR2GRAY) if len(masked_image.shape) == 3 else masked_image
        
        features = {}
        
        # Edge features (mimics conv layer filters)
        edges = cv2.filter2D(gray, cv2.CV_8UC1, self.feature_extractors['edge_detector'])
        features['edge_density'] = np.sum(edges > 50) / np.sum(mask > 0)
        
        # Corner features
        corners = cv2.filter2D(gray, cv2.CV_8UC1, self.feature_extractors['corner_detector'])
        features['corner_density'] = np.sum(corners > 50) / np.sum(mask > 0)
        
        # Blob features (mimics object detection)
        keypoints = self.feature_extractors['blob_detector'].detect(gray)
        features['blob_count'] = len(keypoints)
        features['blob_sizes'] = [kp.size for kp in keypoints]
        
        # Texture features (mimics deeper conv layers)
        features['texture_variance'] = np.var(gray[mask > 0])
        features['mean_intensity'] = np.mean(gray[mask > 0])
        
        return features
        
    def multi_scale_template_matching(self, image: np.ndarray, templates: List[np.ndarray], 
                                    threshold: float = 0.6, mask: np.ndarray = None) -> List[Dict]:
        """Perform template matching at multiple scales with confidence scoring - ONLY ON THICK LINES"""
        detections = []
        
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if len(image.shape) == 3 else image
        
        # ARCHITECT FIX: Don't mask the image pixels - preserve full contrast for detection
        # We'll filter candidates by center location instead
        search_image = gray  # Keep original image for better signal
        
        for i, template in enumerate(templates):
            # ARCHITECT FIX: Expanded scale range for high-DPI (3.4x scale factor)
            for scale in [0.5, 0.7, 0.85, 1.0, 1.15, 1.3, 1.5, 1.8]:
                scaled_template = cv2.resize(template, None, fx=scale, fy=scale)
                
                if (scaled_template.shape[0] > search_image.shape[0] or 
                    scaled_template.shape[1] > search_image.shape[1]):
                    continue
                
                # ARCHITECT FIX: Try both polarities (dark-on-light and light-on-dark)
                result1 = cv2.matchTemplate(search_image, scaled_template, cv2.TM_CCOEFF_NORMED)
                result2 = cv2.matchTemplate(255 - search_image, scaled_template, cv2.TM_CCOEFF_NORMED)
                result = np.maximum(result1, result2)  # Take best of both polarities
                locations = np.where(result >= threshold)
                
                for pt in zip(*locations[::-1]):
                    confidence = result[pt[1], pt[0]]
                    
                    # Calculate center and size
                    center_x = pt[0] + scaled_template.shape[1] // 2
                    center_y = pt[1] + scaled_template.shape[0] // 2
                    size = max(scaled_template.shape)
                    
                    # ARCHITECT FIX: Filter by center location on thick mask (with dilation)
                    if mask is not None:
                        # Dilate mask slightly to account for symbol edges
                        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
                        dilated_mask = cv2.dilate(mask, kernel, iterations=1)
                        
                        # Check if center is on thick line (dilated)
                        if (center_y >= dilated_mask.shape[0] or center_x >= dilated_mask.shape[1] or
                            center_y < 0 or center_x < 0 or
                            dilated_mask[center_y, center_x] == 0):
                            continue  # Skip if center not on thick line
                    
                    detections.append({
                        'center': (center_x, center_y),
                        'size': size,
                        'confidence': float(confidence),
                        'template_id': i,
                        'scale': scale,
                        'method': 'template_matching'
                    })
        
        return detections
    
    def ensemble_circle_detection(self, image: np.ndarray, thick_mask: np.ndarray) -> List[Dict]:
        """Ensemble circle detection combining multiple methods (mimics multi-head attention)"""
        
        detections = []
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if len(image.shape) == 3 else image
        
        # Method 1: Template matching with hydrant templates - ARCHITECT FIXED
        template_detections = self.multi_scale_template_matching(gray, self.hydrant_templates, threshold=0.6, mask=thick_mask)
        detections.extend(template_detections)
        
        # Method 2: Advanced HoughCircles with multiple parameter sets
        hough_detections = self._advanced_hough_circles(gray, thick_mask)
        detections.extend(hough_detections)
        
        # Method 3: Contour-based with circularity scoring
        contour_detections = self._contour_circle_detection(gray, thick_mask)
        detections.extend(contour_detections)
        
        # Method 4: Blob detection
        blob_detections = self._blob_circle_detection(gray, thick_mask)
        detections.extend(blob_detections)
        
        print(f"🔧 AI-ENSEMBLE: Found {len(detections)} raw circle candidates", file=sys.stderr)
        
        # Apply intelligent NMS and fusion
        fused_detections = self._intelligent_fusion(detections, thick_mask)
        
        return fused_detections
        
    def ensemble_x_detection(self, image: np.ndarray, thick_mask: np.ndarray) -> List[Dict]:
        """Ensemble X-pattern detection combining multiple methods"""
        
        detections = []
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if len(image.shape) == 3 else image
        
        # Method 1: Template matching with X templates - ARCHITECT FIXED  
        template_detections = self.multi_scale_template_matching(gray, self.stop_valve_templates, threshold=0.65, mask=thick_mask)
        detections.extend(template_detections)
        
        # Method 2: Line intersection analysis
        line_detections = self._line_intersection_detection(gray, thick_mask)
        detections.extend(line_detections)
        
        # Method 3: Directional gradient analysis
        gradient_detections = self._gradient_x_detection(gray, thick_mask)
        detections.extend(gradient_detections)
        
        print(f"🔧 AI-ENSEMBLE: Found {len(detections)} raw X-pattern candidates", file=sys.stderr)
        
        # Apply intelligent NMS and fusion  
        fused_detections = self._intelligent_fusion(detections, thick_mask)
        
        return fused_detections
    
    def _advanced_hough_circles(self, gray: np.ndarray, thick_mask: np.ndarray) -> List[Dict]:
        """Advanced HoughCircles with multiple parameter sets"""
        detections = []
        
        # Apply mask
        masked_gray = cv2.bitwise_and(gray, thick_mask)
        
        # ARCHITECT FIX: Adjusted for high-DPI (3.4x scale) - real hydrants are 40-60px
        param_sets = [
            {'dp': 1, 'minDist': 40, 'param1': 50, 'param2': 25, 'minRadius': 15, 'maxRadius': 70},
            {'dp': 1, 'minDist': 35, 'param1': 40, 'param2': 22, 'minRadius': 12, 'maxRadius': 65},
            {'dp': 2, 'minDist': 50, 'param1': 60, 'param2': 30, 'minRadius': 20, 'maxRadius': 80},
        ]
        
        for params in param_sets:
            circles = cv2.HoughCircles(masked_gray, cv2.HOUGH_GRADIENT, 
                                     params['dp'], params['minDist'], 
                                     param1=params['param1'], param2=params['param2'],
                                     minRadius=params['minRadius'], maxRadius=params['maxRadius'])
            
            if circles is not None:
                circles = np.round(circles[0, :]).astype("int")
                for (x, y, r) in circles:
                    # Calculate confidence based on circle quality
                    confidence = self._calculate_circle_confidence(masked_gray, (x, y), r)
                    
                    detections.append({
                        'center': (x, y),
                        'size': r * 2,
                        'confidence': confidence,
                        'radius': r,
                        'method': 'hough_circles'
                    })
        
        return detections
    
    def _contour_circle_detection(self, gray: np.ndarray, thick_mask: np.ndarray) -> List[Dict]:
        """Contour-based circle detection with circularity analysis"""
        detections = []
        
        # Apply mask and find contours
        masked_gray = cv2.bitwise_and(gray, thick_mask)
        contours, _ = cv2.findContours(masked_gray, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        for contour in contours:
            area = cv2.contourArea(contour)
            if area < 30 or area > 3000:
                continue
                
            perimeter = cv2.arcLength(contour, True)
            if perimeter == 0:
                continue
                
            circularity = 4 * np.pi * area / (perimeter * perimeter)
            
            if circularity > 0.3:  # Reasonably circular
                moments = cv2.moments(contour)
                if moments['m00'] > 0:
                    cx = int(moments['m10'] / moments['m00'])
                    cy = int(moments['m01'] / moments['m00'])
                    equiv_radius = int(np.sqrt(area / np.pi))
                    
                    detections.append({
                        'center': (cx, cy),
                        'size': equiv_radius * 2,
                        'confidence': circularity * 80,
                        'circularity': circularity,
                        'method': 'contour_analysis'
                    })
        
        return detections
    
    def _blob_circle_detection(self, gray: np.ndarray, thick_mask: np.ndarray) -> List[Dict]:
        """Blob detection for circular symbols"""
        detections = []
        
        # Check if blob detector is available
        if self.feature_extractors['blob_detector'] is None:
            return detections
        
        # Apply mask
        masked_gray = cv2.bitwise_and(gray, thick_mask)
        
        # Detect blobs
        keypoints = self.feature_extractors['blob_detector'].detect(masked_gray)
        
        for kp in keypoints:
            confidence = kp.response * 60  # Scale response to confidence
            detections.append({
                'center': (int(kp.pt[0]), int(kp.pt[1])),
                'size': kp.size,
                'confidence': confidence,
                'method': 'blob_detection'
            })
        
        return detections
    
    def _line_intersection_detection(self, gray: np.ndarray, thick_mask: np.ndarray) -> List[Dict]:
        """Detect X patterns by finding line intersections"""
        detections = []
        
        # Apply mask and edge detection
        masked_gray = cv2.bitwise_and(gray, thick_mask)
        edges = cv2.Canny(masked_gray, 50, 150)
        
        # Detect lines
        lines = cv2.HoughLinesP(edges, 1, np.pi/180, threshold=20, minLineLength=10, maxLineGap=5)
        
        if lines is not None:
            # Find intersections between lines
            for i, line1 in enumerate(lines):
                for j, line2 in enumerate(lines[i+1:], i+1):
                    intersection = self._find_line_intersection(line1[0], line2[0])
                    if intersection:
                        x, y = intersection
                        
                        # Check if intersection is within bounds and on thick line
                        if (0 <= x < gray.shape[1] and 0 <= y < gray.shape[0] and
                            thick_mask[int(y), int(x)] > 0):
                            
                            # Calculate angle between lines
                            angle_diff = self._calculate_line_angle_diff(line1[0], line2[0])
                            
                            # X patterns should have ~90 degree angle
                            if 70 <= angle_diff <= 110:
                                confidence = 90 - abs(90 - angle_diff)  # Higher confidence for perfect 90°
                                
                                detections.append({
                                    'center': (int(x), int(y)),
                                    'size': 24,  # Estimated X size
                                    'confidence': confidence,
                                    'angle_diff': angle_diff,
                                    'method': 'line_intersection'
                                })
        
        return detections
    
    def _gradient_x_detection(self, gray: np.ndarray, thick_mask: np.ndarray) -> List[Dict]:
        """Detect X patterns using directional gradients"""
        detections = []
        
        # Apply mask
        masked_gray = cv2.bitwise_and(gray, thick_mask)
        
        # Calculate gradients in X directions (45° and 135°)
        kernel_45 = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=np.float32)
        kernel_135 = np.array([[1, 2, 1], [0, 0, 0], [-1, -2, -1]], dtype=np.float32)
        
        grad_45 = cv2.filter2D(masked_gray, cv2.CV_32F, kernel_45)
        grad_135 = cv2.filter2D(masked_gray, cv2.CV_32F, kernel_135)
        
        # Find points with strong gradients in both directions
        combined_grad = np.abs(grad_45) * np.abs(grad_135)
        
        # Find local maxima
        from scipy import ndimage
        local_maxima = ndimage.maximum_filter(combined_grad, size=20) == combined_grad
        threshold = np.percentile(combined_grad[combined_grad > 0], 85)
        
        candidates = np.where((local_maxima) & (combined_grad > threshold))
        
        for y, x in zip(candidates[0], candidates[1]):
            if thick_mask[y, x] > 0:
                confidence = min(90.0, float(combined_grad[y, x]) / threshold * 60)
                detections.append({
                    'center': (x, y),
                    'size': 20,
                    'confidence': confidence,
                    'method': 'gradient_analysis'
                })
        
        return detections
    
    def _intelligent_fusion(self, detections: List[Dict], thick_mask: np.ndarray) -> List[Dict]:
        """Intelligent fusion of multiple detection methods using clustering and voting"""
        
        if not detections:
            return []
        
        # Extract coordinates for clustering
        coords = np.array([(d['center'][0], d['center'][1]) for d in detections])
        
        # Use clustering to group nearby detections
        if SKLEARN_AVAILABLE and DBSCAN is not None:
            clustering = DBSCAN(eps=30, min_samples=1).fit(coords)
            cluster_labels = clustering.labels_
        else:
            cluster_labels = self._simple_clustering(coords)
        
        fused_detections = []
        for cluster_id in set(cluster_labels):
            if cluster_id == -1:  # Noise
                continue
                
            # Get all detections in this cluster
            cluster_indices = np.where(cluster_labels == cluster_id)[0]
            cluster_detections = [detections[i] for i in cluster_indices]
            
            # Weighted averaging based on confidence
            total_weight = sum(d['confidence'] for d in cluster_detections)
            if total_weight == 0:
                continue
                
            # Calculate weighted average position
            avg_x = sum(d['center'][0] * d['confidence'] for d in cluster_detections) / total_weight
            avg_y = sum(d['center'][1] * d['confidence'] for d in cluster_detections) / total_weight
            avg_size = sum(d['size'] * d['confidence'] for d in cluster_detections) / total_weight
            
            # ARCHITECT FIX: Require multiple methods for high confidence
            method_count = len(set(d['method'] for d in cluster_detections))
            
            # Only keep high-confidence single method OR multiple methods agreeing
            single_method_min_conf = 0.8  # Single method must be very confident
            multi_method_min_conf = 0.6   # Multiple methods can be less individually confident
            
            avg_base_confidence = float(total_weight / len(cluster_detections))
            
            # Apply stricter gating
            if method_count == 1 and avg_base_confidence < single_method_min_conf:
                continue  # Skip weak single-method detections
            elif method_count > 1 and avg_base_confidence < multi_method_min_conf:
                continue  # Skip weak multi-method detections
                
            confidence_boost = min(20, method_count * 5)  # Up to 20% boost
            avg_confidence = avg_base_confidence + confidence_boost
            
            # Validate position is on thick line
            if (0 <= int(avg_y) < thick_mask.shape[0] and 
                0 <= int(avg_x) < thick_mask.shape[1] and
                thick_mask[int(avg_y), int(avg_x)] > 0):
                
                fused_detections.append({
                    'center': (int(avg_x), int(avg_y)),
                    'size': int(avg_size),
                    'confidence': min(95.0, avg_confidence),
                    'method_count': method_count,
                    'detection_method': 'ai_ensemble_fusion'
                })
        
        # Sort by confidence and apply final NMS
        fused_detections.sort(key=lambda x: x['confidence'], reverse=True)
        final_detections = self._apply_nms(fused_detections, overlap_threshold=0.3)
        
        return final_detections
    
    def _apply_nms(self, detections: List[Dict], overlap_threshold: float = 0.3) -> List[Dict]:
        """Apply Non-Maximum Suppression to remove overlapping detections"""
        
        if not detections:
            return []
        
        final_detections = []
        
        for detection in detections:
            is_duplicate = False
            
            for existing in final_detections:
                # Calculate overlap
                dist = np.sqrt((detection['center'][0] - existing['center'][0])**2 + 
                             (detection['center'][1] - existing['center'][1])**2)
                max_size = max(detection['size'], existing['size'])
                overlap_ratio = (max_size - dist) / max_size
                
                if overlap_ratio > overlap_threshold:
                    is_duplicate = True
                    break
            
            if not is_duplicate:
                final_detections.append(detection)
        
        return final_detections
    
    def _create_blob_detector(self):
        """Create blob detector with fallback if SimpleBlobDetector not available"""
        try:
            # Try to create SimpleBlobDetector
            if hasattr(cv2, 'SimpleBlobDetector_Params'):
                params = cv2.SimpleBlobDetector_Params()
                params.filterByArea = True
                params.minArea = 30
                params.maxArea = 3000
                params.filterByCircularity = True
                params.minCircularity = 0.3
                return cv2.SimpleBlobDetector_create(params)
            else:
                return None
        except (AttributeError, Exception):
            # Fallback: return None and handle in blob detection
            print("SimpleBlobDetector not available, skipping blob detection", file=sys.stderr)
            return None
    
    def _simple_clustering(self, coords: np.ndarray, eps: float = 30) -> np.ndarray:
        """Simple clustering fallback when sklearn is not available"""
        if len(coords) == 0:
            return np.array([])
        
        labels = np.full(len(coords), -1)  # Initialize as noise
        current_label = 0
        
        for i, point1 in enumerate(coords):
            if labels[i] != -1:  # Already assigned
                continue
                
            # Start new cluster
            labels[i] = current_label
            
            # Find all points within eps distance
            for j, point2 in enumerate(coords[i+1:], i+1):
                if labels[j] == -1:  # Not yet assigned
                    distance = np.sqrt(np.sum((point1 - point2) ** 2))
                    if distance <= eps:
                        labels[j] = current_label
            
            current_label += 1
        
        return labels
    
    def _calculate_circle_confidence(self, gray: np.ndarray, center: Tuple[int, int], radius: int) -> float:
        """Calculate confidence score for a circle detection"""
        
        x, y = center
        
        # Extract circle region
        mask = np.zeros(gray.shape, dtype=np.uint8)
        cv2.circle(mask, center, radius, (255,), -1)
        
        # Check if we have enough pixels
        if np.sum(mask) == 0:
            return 0.0
        
        # Calculate various quality metrics
        circle_pixels = gray[mask > 0]
        if len(circle_pixels) == 0:
            return 0.0
        
        # Edge strength around circle
        edge_mask = np.zeros(gray.shape, dtype=np.uint8)
        cv2.circle(edge_mask, center, radius, (255,), 2)
        edge_pixels = gray[edge_mask > 0]
        edge_strength = np.mean(edge_pixels) if len(edge_pixels) > 0 else 0
        
        # Circularity check using pixel distribution
        center_intensity = gray[y, x] if 0 <= y < gray.shape[0] and 0 <= x < gray.shape[1] else 0
        
        confidence = min(90.0, float(edge_strength) * 0.5 + float(center_intensity) * 0.3 + 20)
        return confidence
    
    def _find_line_intersection(self, line1: Tuple, line2: Tuple) -> Optional[Tuple[float, float]]:
        """Find intersection point between two lines"""
        
        x1, y1, x2, y2 = line1
        x3, y3, x4, y4 = line2
        
        denom = (x1 - x2) * (y3 - y4) - (y1 - y2) * (x3 - x4)
        if abs(denom) < 1e-6:
            return None  # Lines are parallel
        
        t = ((x1 - x3) * (y3 - y4) - (y1 - y3) * (x3 - x4)) / denom
        
        x = x1 + t * (x2 - x1)
        y = y1 + t * (y2 - y1)
        
        return (x, y)
    
    def _calculate_line_angle_diff(self, line1: Tuple, line2: Tuple) -> float:
        """Calculate angle difference between two lines"""
        
        x1, y1, x2, y2 = line1
        x3, y3, x4, y4 = line2
        
        angle1 = np.arctan2(y2 - y1, x2 - x1) * 180 / np.pi
        angle2 = np.arctan2(y4 - y3, x4 - x3) * 180 / np.pi
        
        diff = abs(angle1 - angle2)
        return min(diff, 180 - diff)  # Return smaller angle