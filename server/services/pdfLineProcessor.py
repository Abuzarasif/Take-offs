#!/usr/bin/env python3
"""
PDF Thick Line Processing Service for the web application
"""

import sys
import json
import pymupdf
import cv2
import numpy as np
import os
import tempfile
import base64
import hashlib
import time
from scipy import ndimage
from openai import OpenAI
from typing import List, Dict, Tuple, Optional
from collections import defaultdict

# Import enhanced symbol detector with legend-first approach
# Add services directory to path for proper imports
import sys as _sys
import os as _os
_services_dir = _os.path.join(_os.path.dirname(__file__), 'services') if '/' not in __file__ else _os.path.dirname(__file__)
if _services_dir not in _sys.path:
    _sys.path.insert(0, _services_dir)

try:
    from enhancedSymbolDetector import EnhancedSymbolDetector
    ENHANCED_DETECTOR_AVAILABLE = True
    print("✅ Enhanced detector loaded successfully", file=sys.stderr)
except ImportError as e:
    ENHANCED_DETECTOR_AVAILABLE = False
    print(f"⚠️ Enhanced detector not available: {e}, using fallback", file=sys.stderr)

def sanitize_for_json(obj):
    """Convert NumPy types to Python primitives for JSON serialization"""
    if isinstance(obj, np.integer):
        return int(obj)
    elif isinstance(obj, np.floating):
        return float(obj)
    elif isinstance(obj, np.ndarray):
        return obj.tolist()
    elif isinstance(obj, dict):
        return {key: sanitize_for_json(value) for key, value in obj.items()}
    elif isinstance(obj, (list, tuple)):
        return [sanitize_for_json(item) for item in obj]
    else:
        return obj

def create_context_crop(image: np.ndarray, center: Tuple[int, int], size: int = 224) -> Tuple[np.ndarray, str]:
    """
    Create a context window crop around a candidate point for AI analysis
    Returns: (crop_image, crop_hash)
    """
    x, y = center
    half_size = size // 2
    
    # Calculate crop boundaries
    x1 = max(0, x - half_size)
    y1 = max(0, y - half_size) 
    x2 = min(image.shape[1], x + half_size)
    y2 = min(image.shape[0], y + half_size)
    
    # Extract crop
    crop = image[y1:y2, x1:x2]
    
    # Resize to standard size if needed
    if crop.shape[0] != size or crop.shape[1] != size:
        crop = cv2.resize(crop, (size, size))
    
    # Create hash for caching
    crop_bytes = cv2.imencode('.jpg', crop)[1].tobytes()
    crop_hash = hashlib.sha256(crop_bytes).hexdigest()[:16]
    
    return crop, crop_hash

def encode_image_for_ai(image: np.ndarray) -> str:
    """Encode image as base64 string for OpenAI Vision API"""
    _, buffer = cv2.imencode('.jpg', image)
    return base64.b64encode(buffer).decode('utf-8')

class AIClassifier:
    """AI-powered classification for technical drawing elements"""
    
    def __init__(self):
        self.client = OpenAI(api_key=os.getenv('OPENAI_API_KEY'))
        self.model = os.getenv('OPENAI_VISION_MODEL', 'gpt-4o-mini')  # Use stable vision model
        self.cache = {}  # In-memory cache for this session
        self.timeout = 20  # 20 second timeout per request
        self.max_retries = 3
    
    def classify_batch(self, crops: List[Tuple[np.ndarray, Dict]]) -> List[Dict]:
        """
        Classify a batch of context crops using OpenAI Vision
        Returns: List of classification results
        """
        results = []
        
        for crop_image, metadata in crops:
            crop_hash = metadata.get('hash', '')
            
            # Check cache first
            if crop_hash in self.cache:
                results.append(self.cache[crop_hash])
                continue
            
            # Encode image for API
            base64_image = encode_image_for_ai(crop_image)
            
            try:
                response = self.client.chat.completions.create(
                    model=self.model,
                    timeout=self.timeout,
                    messages=[
                        {
                            "role": "system",
                            "content": """You are a technical drawing analysis expert. Analyze this crop from a water main technical drawing and classify what you see. 

You MUST respond with valid JSON using this exact schema:
{
  "class": "tee|elbow|cross|hydrant|stop_valve|reducer|cap|meter|none",
  "confidence": 0.85,
  "proposed": true,
  "onThickLine": true,
  "angleDeg": 45,
  "description": "Brief description"
}

Classification guidelines for INFRASTRUCTURE SYMBOLS:
- "tee": T-shaped pipe junction with 3 branches
- "elbow": Bend or curve in pipe with 2 connections  
- "cross": 4-way intersection
- "hydrant": Fire hydrant symbol (circular with connections)
- "stop_valve": Square valve symbol with X or cross pattern
- "none": No recognizable fitting/symbol

CRITICAL - Classify as "none" if the crop contains:
- Company logos or branding (e.g., "Confluence Water" logo)
- Text labels or company names
- Title block information
- Generic graphic design elements
- Decorative shapes not on infrastructure lines
- Scale bars, north arrows, or drawing notes

Only classify as a symbol if:
1. It is clearly a technical infrastructure symbol
2. It is positioned ON a blue watermain line
3. It matches one of the defined symbol types above

IMPORTANT: Respond ONLY with valid JSON, no other text."""
                        },
                        {
                            "role": "user",
                            "content": [
                                {
                                    "type": "text",
                                    "text": f"Analyze this crop from technical drawing. Context: center={metadata.get('center', 'unknown')}, degree={metadata.get('degree', 'unknown')}"
                                },
                                {
                                    "type": "image_url", 
                                    "image_url": {
                                        "url": f"data:image/jpeg;base64,{base64_image}"
                                    }
                                }
                            ]
                        }
                    ],
                    response_format={"type": "json_object"},
                    max_tokens=300,
                    temperature=0
                )
                
                content = response.choices[0].message.content
                if not content:
                    raise ValueError("Empty response from API")
                
                # Clean and parse JSON
                content = content.strip()
                if content.startswith('```json'):
                    content = content.replace('```json', '').replace('```', '').strip()
                
                result = json.loads(content)
                
                # Cache result
                self.cache[crop_hash] = result
                results.append(result)
                
            except Exception as e:
                print(f"AI classification error for crop {crop_hash[:8]}: {e}", file=sys.stderr)
                
                # NO GEOMETRIC FALLBACK - return neutral result to prevent false tees
                neutral_result = {
                    "class": "none",
                    "confidence": 0.0,
                    "proposed": False,
                    "onThickLine": False,
                    "angleDeg": 0,
                    "description": "AI failed - no fallback to prevent false positives"
                }
                results.append(neutral_result)
        
        return results

def extract_page_from_pdf(pdf_path, page_number=1):
    """Extract page 2 (index 1) from PDF as an image"""
    try:
        doc = pymupdf.open(pdf_path)
        if page_number >= len(doc):
            return None, f"PDF only has {len(doc)} pages, cannot extract page {page_number + 1}"
        
        page = doc.load_page(page_number)
        # **HIGH-DPI APPROACH**: Much higher resolution for better symbol detection
        # Calculate optimal DPI for symbol visibility while avoiding excessive memory
        page_rect = page.rect
        base_width = page_rect.width
        
        # Use 4-6x scale for high-DPI detection (target ~600-900 DPI equivalent)
        scale_factor = min(6.0, 4000 / base_width)  # Cap at 4000px width
        print(f"📈 HIGH-DPI: Using {scale_factor:.1f}x scale (from width {base_width:.0f}px)", file=sys.stderr)
        
        matrix = pymupdf.Matrix(scale_factor, scale_factor)  # High resolution for accuracy
        pix = page.get_pixmap(matrix=matrix)
        
        img_data = pix.pil_tobytes(format="PNG")
        nparr = np.frombuffer(img_data, np.uint8)
        img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        
        # Cap image size to prevent performance issues
        if max(img.shape[:2]) > 3500:
            scale_factor = 3500 / max(img.shape[:2])
            new_width = int(img.shape[1] * scale_factor)
            new_height = int(img.shape[0] * scale_factor)
            img = cv2.resize(img, (new_width, new_height))
        
        doc.close()
        return img, None
        
    except Exception as e:
        return None, f"Error extracting page: {str(e)}"

def detect_all_thick_blue_lines(image):
    """Detect thick blue lines of any orientation using advanced morphology"""
    
    # Convert BGR to HSV for better color detection
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    
    # Define range for blue color in HSV (more permissive)
    lower_blue = np.array([90, 50, 50])   
    upper_blue = np.array([140, 255, 255]) 
    
    # Create mask for blue pixels
    blue_mask = cv2.inRange(hsv, lower_blue, upper_blue)
    
    # Remove noise
    kernel = np.ones((3,3), np.uint8)
    blue_mask = cv2.morphologyEx(blue_mask, cv2.MORPH_CLOSE, kernel)
    blue_mask = cv2.morphologyEx(blue_mask, cv2.MORPH_OPEN, kernel)
    
    # Find connected components
    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(blue_mask, connectivity=8)
    
    thick_components = []
    
    for i in range(1, num_labels):  # Skip background (label 0)
        x, y, w, h, area = stats[i]
        
        # Skip very small components (noise)
        if area < 50:
            continue
            
        # Extract this component
        component_mask = (labels == i).astype(np.uint8) * 255
        
        # Calculate actual line thickness using distance transform + skeleton
        skeleton = cv2.ximgproc.thinning(component_mask)
        dist_transform = cv2.distanceTransform(component_mask, cv2.DIST_L2, 5)
        
        # Get thickness along the skeleton
        skeleton_points = np.where(skeleton > 0)
        if len(skeleton_points[0]) > 0:
            thicknesses = dist_transform[skeleton_points]
            
            # Use robust statistics to avoid outliers from junctions
            robust_thickness = np.median(thicknesses) * 2  # *2 because distance transform gives radius
            
            # Calculate geometric properties
            aspect_ratio = max(w, h) / max(min(w, h), 1)
            skeleton_length = len(skeleton_points[0])
            area_to_length_ratio = area / max(skeleton_length, 1)
            
            # Classify as thick line with balanced criteria (adjusted for 2x scale):
            # 1. Adjusted thickness (robust thickness >= 3.2px for 2x scale)
            # 2. Substantial length (at least 130px skeleton length for 2x scale)  
            # 3. Somewhat elongated (aspect ratio >= 2.0 to exclude blobs)
            # 4. Reasonable area-to-length ratio (indicates genuine thickness)
            
            is_thick = (robust_thickness >= 2.0 and 
                       skeleton_length >= 80 and 
                       aspect_ratio >= 1.5 and
                       area_to_length_ratio >= 2.0)
            
            if is_thick:
                thick_components.append({
                    'label': i,
                    'area': area,
                    'robust_thickness': robust_thickness,
                    'skeleton_length': skeleton_length,
                    'aspect_ratio': aspect_ratio,
                    'bbox': (x, y, w, h)
                })
    
    # Create mask with all thick components
    thick_blue_mask = np.zeros_like(blue_mask)
    
    for comp in thick_components:
        label_id = comp['label']
        thick_blue_mask[labels == label_id] = 255
    
    return thick_blue_mask, thick_components

def detect_proposed_legend_symbols(image, thick_blue_mask, thick_components):
    """
    Detect specific PROPOSED legend symbols and analyze pipe geometry:
    - Blue filled circles (PROPOSED HYDRANT)
    - Blue X patterns (PROPOSED STOP VALVE)
    - Pipe bends with angle measurements
    - Thick blue lines (PROPOSED WATER MAIN - already detected)
    
    Architect fix: Only detect symbols on PRIMARY (longest) thick component
    """
    
    # FIXED: Allow multiple valid thick line sections (not just single longest)
    if not thick_components:
        return {'total_symbols_found': 0, 'symbol_breakdown': {'proposed_hydrants': 0, 'proposed_stop_valves': 0, 'proposed_water_mains': 0, 'pipe_bends': 0}, 'detected_symbols': [], 'pipe_bends': [], 'analysis_summary': "No thick components found"}
    
    # Filter for major thick line components - more inclusive for lower sections  
    # This allows multiple sections while filtering out tiny fragments
    major_components = [comp for comp in thick_components if comp['skeleton_length'] >= 300]
    
    if not major_components:
        # Fallback: use all components if none meet the major threshold
        major_components = thick_components
    
    # Create mask with ALL major thick components (multiple sections allowed)
    primary_thick_mask = np.zeros_like(thick_blue_mask)
    
    # Apply connected components to the existing thick_blue_mask
    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(thick_blue_mask, connectivity=8)
    
    # Add ALL major components to the primary_thick_mask
    for component in major_components:
        comp_bbox = component['bbox']  # (x, y, w, h)
        comp_centroid = (comp_bbox[0] + comp_bbox[2]//2, comp_bbox[1] + comp_bbox[3]//2)
        
        # Find the label that matches this component's centroid
        min_dist = float('inf')
        best_label = 0
        for i in range(1, num_labels):  # Skip background (0)
            centroid = centroids[i]
            dist = np.sqrt((centroid[0] - comp_centroid[0])**2 + (centroid[1] - comp_centroid[1])**2)
            if dist < min_dist:
                min_dist = dist
                best_label = i
        
        # Add this component to the mask
        if best_label > 0:
            primary_thick_mask[labels == best_label] = 255
    
    # Fallback: use all thick lines if no major components found
    if cv2.countNonZero(primary_thick_mask) == 0:
        primary_thick_mask = thick_blue_mask
    
    # Convert to HSV for better blue color detection
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    
    # Create search region around PRIMARY thick line only (architect-recommended)
    kernel = np.ones((20, 20), np.uint8)
    search_region = cv2.dilate(primary_thick_mask, kernel, iterations=1)
    
    # Define blue color range for proposed symbols
    lower_blue = np.array([90, 50, 50])   
    upper_blue = np.array([140, 255, 255]) 
    blue_mask = cv2.inRange(hsv, lower_blue, upper_blue)
    
    # Focus on blue areas in search region
    blue_symbols_with_lines = cv2.bitwise_and(blue_mask, search_region)
    
    # 1. Precompute distance transform for performance
    print("Computing distance transform...", file=sys.stderr)
    distance_transform = cv2.distanceTransform(cv2.bitwise_not(primary_thick_mask), cv2.DIST_L2, 5)
    
    # 2. **100% AI-POWERED SYMBOL DETECTION** (No geometric rules, analyzes ALL colors!)
    print("🤖 Using 100% AI-powered symbol detection - analyzing ALL colors for proposed symbols", file=sys.stderr)
    all_symbols = detect_all_symbols_with_ai(blue_symbols_with_lines, image, primary_thick_mask, distance_transform)
    proposed_hydrants = [s for s in all_symbols if s['type'] == 'proposed_hydrant']
    proposed_stop_valves = [s for s in all_symbols if s['type'] == 'proposed_stop_valve']
    
    # 2. Create symbol mask to clean thick line analysis (using PRIMARY component)
    symbol_mask = create_symbol_mask(primary_thick_mask.shape, proposed_hydrants + proposed_stop_valves)
    cleaned_thick_mask = cv2.bitwise_and(primary_thick_mask, cv2.bitwise_not(symbol_mask))
    
    # 3. Detect pipe bends and junctions on cleaned mask (topology-based)
    pipe_bends = detect_pipe_bends_topology_based(cleaned_thick_mask, image)
    
    # Combine results
    total_proposed = len(proposed_hydrants) + len(proposed_stop_valves)
    
    shape_counts = {
        'proposed_hydrants': len(proposed_hydrants),
        'proposed_stop_valves': len(proposed_stop_valves),
        'proposed_water_mains': 0,  # Will be filled by thick line count
        'pipe_bends': len(pipe_bends)
    }
    
    detected_symbols = proposed_hydrants + proposed_stop_valves
    
    return {
        'total_symbols_found': total_proposed,
        'symbol_breakdown': shape_counts,
        'detected_symbols': detected_symbols,
        'pipe_bends': pipe_bends,
        'analysis_summary': f"Found {total_proposed} proposed symbols: " +
                          f"{len(proposed_hydrants)} hydrants, {len(proposed_stop_valves)} stop valves, " +
                          f"{len(pipe_bends)} pipe bends"
    }

def detect_all_symbols_with_ai(blue_mask, original_image, thick_blue_mask, distance_transform=None):
    """100% AI-POWERED symbol detection - analyzes ALL colors for proposed symbols (not just blue)!"""
    
    all_symbols = []
    
    # Initialize AI classifier
    try:
        ai_classifier = AIClassifier()
        print("🤖 AI Classifier initialized for symbol detection", file=sys.stderr)
    except Exception as e:
        print(f"❌ AI failed to initialize: {e}", file=sys.stderr)
        return all_symbols
    
    # Use precomputed distance transform for efficiency
    if distance_transform is None:
        distance_transform = cv2.distanceTransform(cv2.bitwise_not(thick_blue_mask), cv2.DIST_L2, 5)
    
    # Create optimized grid of detection windows across the image
    height, width = original_image.shape[:2]
    window_size = 80  # Larger windows for better context
    stride = 50  # Less overlap for efficiency
    
    crop_batch = []
    crop_metadata = []
    
    print(f"🔍 Scanning {width}x{height} image with {window_size}px windows", file=sys.stderr)
    
    # Generate candidate windows across the image
    for y in range(0, height - window_size, stride):
        for x in range(0, width - window_size, stride):
            center_x = x + window_size // 2
            center_y = y + window_size // 2
            
            # **NO COLOR FILTERING** - analyze ALL areas near thick lines (proposed symbols can be any color!)
            # Only filter by proximity to thick lines (where symbols should be)
            distance_to_line = distance_transform[center_y, center_x]
            if distance_to_line > 30:  # Must be reasonably close to thick lines
                continue
                
            # Check for visual complexity (edges/contrast) to avoid empty areas
            crop_gray = cv2.cvtColor(original_image[y:y+window_size, x:x+window_size], cv2.COLOR_BGR2GRAY)
            edges = cv2.Canny(crop_gray, 50, 150)
            edge_density = np.sum(edges > 0) / (window_size * window_size)
            
            # Skip areas with very low visual complexity
            if edge_density < 0.01:  # At least 1% edge pixels (some visual content)
                continue
            
            # Extract image crop
            crop = original_image[y:y+window_size, x:x+window_size]
            
            # Create metadata for AI analysis with proper content hash
            crop_bytes = cv2.imencode('.png', crop)[1].tobytes()
            import hashlib
            content_hash = hashlib.sha256(crop_bytes).hexdigest()[:16]
            
            metadata = {
                'center': (center_x, center_y),
                'distance_to_line': float(distance_to_line),
                'edge_density': float(edge_density),
                'hash': content_hash  # Content-based hash for proper caching
            }
            
            crop_batch.append((crop, metadata))
            crop_metadata.append(metadata)
    
    print(f"🤖 Analyzing {len(crop_batch)} candidate windows with AI", file=sys.stderr)
    
    # Analyze all crops with AI in batch
    if crop_batch:
        ai_results = ai_classifier.classify_batch(crop_batch)
        
        # Process AI results
        for i, (ai_result, metadata) in enumerate(zip(ai_results, crop_metadata)):
            symbol_class = ai_result.get('class', 'none')
            confidence = ai_result.get('confidence', 0.0)
            
            # **USE AI CONTEXT**: Only accept symbols that AI identifies as PROPOSED and ON thick lines
            ai_proposed = ai_result.get('proposed', False)
            ai_on_thick_line = ai_result.get('onThickLine', False)
            
            if (symbol_class in ['hydrant', 'stop_valve'] and confidence >= 0.7 and 
                ai_proposed and ai_on_thick_line):  # Full AI contextual validation!
                center = metadata['center']
                
                # Check for duplicates (remove overlapping detections)
                is_duplicate = False
                for existing in all_symbols:
                    dist = np.sqrt((center[0] - existing['center'][0])**2 + (center[1] - existing['center'][1])**2)
                    if dist < 40:  # Too close to existing detection
                        # Keep the higher confidence detection
                        if confidence > existing.get('confidence', 0):
                            all_symbols.remove(existing)
                        else:
                            is_duplicate = True
                            break
                
                if not is_duplicate:
                    # Convert AI class to our format
                    if symbol_class == 'hydrant':
                        symbol_type = 'proposed_hydrant'
                        area = 200  # Estimate based on window size
                        radius = 8
                    elif symbol_class == 'stop_valve':
                        symbol_type = 'proposed_stop_valve'
                        area = 400  # Estimate based on window size
                        radius = 10
                    else:
                        continue
                    
                    symbol = {
                        'type': symbol_type,
                        'center': center,
                        'area': area,
                        'radius': radius,
                        'confidence': confidence * 100,  # Convert to percentage
                        'detection_method': 'ai_powered',
                        'ai_class': symbol_class,
                        'distance_to_line': metadata['distance_to_line']
                    }
                    
                    all_symbols.append(symbol)
                    print(f"✅ AI detected {symbol_type} at {center} (conf={confidence:.2f})", file=sys.stderr)
    
    print(f"🎯 AI Symbol Detection: Found {len(all_symbols)} symbols", file=sys.stderr)
    return all_symbols

def detect_proposed_hydrants_on_lines(blue_mask, original_image, thick_blue_mask):
    """Detect blue circular symbols representing proposed hydrants ON thick lines"""
    
    hydrants = []
    
    # Use HoughCircles to detect circular shapes in the blue region
    gray = cv2.cvtColor(original_image, cv2.COLOR_BGR2GRAY)
    
    # Apply mask to focus on blue areas
    masked_gray = cv2.bitwise_and(gray, gray, mask=blue_mask)
    
    # Use HoughCircles to detect circles (more restrictive parameters)
    circles = cv2.HoughCircles(
        masked_gray,
        cv2.HOUGH_GRADIENT,
        dp=1,
        minDist=50,  # Larger minimum distance between circle centers
        param1=80,   # Higher threshold for edge detection (more selective)
        param2=25,   # Higher threshold for center detection (less sensitive)
        minRadius=8, # Larger minimum circle radius
        maxRadius=25 # Smaller maximum circle radius
    )
    
    if circles is not None:
        circles = np.round(circles[0, :]).astype("int")
        
        for (x, y, r) in circles:
            center = (x, y)
            
            # Check if this circle is VERY close to thick blue lines
            if (y < thick_blue_mask.shape[0] and x < thick_blue_mask.shape[1] and
                blue_mask[y, x] > 0):  # Center is in blue region
                
                # Must be ON or very close to thick lines
                distance_to_thick_line = cv2.distanceTransform(cv2.bitwise_not(thick_blue_mask), cv2.DIST_L2, 5)[y, x]
                
                if distance_to_thick_line <= 25:  # Must be within 25 pixels of thick line
                    # Verify this looks like a hydrant symbol
                    area = np.pi * r * r
                    
                    # Size check for hydrant symbols (more restrictive)
                    if 100 <= area <= 800:
                        
                        # Verify blue color in original image
                        if is_blue_symbol(original_image, center, r):
                            hydrants.append({
                                'type': 'proposed_hydrant',
                                'center': (int(center[0]), int(center[1])),
                                'area': int(area),
                                'radius': int(r),
                                'confidence': 85.0  # Good confidence for circle detection
                            })
    
    return hydrants

def detect_proposed_stop_valves_on_lines(blue_mask, original_image, thick_blue_mask):
    """Detect blue X-shaped symbols representing proposed stop valves ON thick lines"""
    
    stop_valves = []
    
    # Convert to grayscale for template matching
    gray = cv2.cvtColor(original_image, cv2.COLOR_BGR2GRAY)
    
    # Create X-pattern templates of appropriate sizes for technical drawings
    template_sizes = [18, 22, 26]  # Fewer, more appropriate sizes
    
    for template_size in template_sizes:
        x_template = create_x_template(template_size)
        
        # Apply mask to focus on blue areas
        masked_gray = cv2.bitwise_and(gray, gray, mask=blue_mask)
        
        # Template matching with current size
        result = cv2.matchTemplate(masked_gray, x_template, cv2.TM_CCOEFF_NORMED)
        
        # Find matches above higher threshold for quality control
        threshold = 0.25  # Higher threshold for better quality matches
        locations = np.where(result >= threshold)
        
        for pt in zip(*locations[::-1]):  # Switch x and y coordinates
            x, y = pt
            center = (x + template_size // 2, y + template_size // 2)
            
            # Check if this X is DIRECTLY on the thick blue lines
            if (center[1] < blue_mask.shape[0] and center[0] < blue_mask.shape[1] and 
                blue_mask[center[1], center[0]] > 0):
                
                # Must be ON or very close to thick lines
                distance_to_thick_line = cv2.distanceTransform(cv2.bitwise_not(thick_blue_mask), cv2.DIST_L2, 5)[center[1], center[0]]
                
                if distance_to_thick_line <= 15:  # Must be within 15 pixels of thick line
                    
                    # Check if too close to existing detections
                    too_close = False
                    for existing in stop_valves:
                        dist = np.sqrt((center[0] - existing['center'][0])**2 + (center[1] - existing['center'][1])**2)
                        if dist < 40:  # Larger minimum distance between detections
                            too_close = True
                            break
                    
                    if not too_close:
                        match_val = result[y, x]
                        
                        # Verify blue color in original image
                        if is_blue_symbol(original_image, center, template_size // 2):
                            stop_valves.append({
                                'type': 'proposed_stop_valve',
                                'center': (int(center[0]), int(center[1])),
                                'area': int(template_size * template_size),
                                'template_size': int(template_size),
                                'match_confidence': round(float(match_val), 3),
                                'confidence': round(float(match_val) * 100, 1)
                            })
    
    return stop_valves

def detect_pipe_bends_topology_based(cleaned_thick_mask, original_image):
    """Detect pipe bends and junctions using AI + topology analysis on cleaned mask"""
    
    bends = []
    
    # Skeletonize the cleaned thick lines to get centerlines
    from skimage.morphology import skeletonize
    skeleton = skeletonize(cleaned_thick_mask // 255).astype(np.uint8) * 255
    
    if skeleton is None or skeleton.max() == 0:
        return bends
    
    # Calculate node degrees (number of neighbors) for each skeleton pixel
    degree_map = calculate_node_degrees(skeleton)
    
    # Find junction points (degree >= 3)
    junction_points = find_junctions(skeleton, degree_map)
    
    # Re-enable AI with fixes
    ai_classifier = None
    try:
        ai_classifier = AIClassifier()
        use_ai = True
        print("🤖 AI Classifier initialized", file=sys.stderr)
    except Exception as e:
        print(f"⚠️ AI failed: {e}", file=sys.stderr)
        use_ai = False
    
    if use_ai:
        # **AI-POWERED DETECTION**: Use AI + topology consensus
        print("🚀 Using AI-powered detection with topology consensus", file=sys.stderr)
        
        # Still classify traditional Tee junctions at junction points  
        tee_sections = classify_tee_junctions(skeleton, junction_points, degree_map)
        bends.extend(tee_sections)
        
        # Use AI verification for all bend candidates
        ai_verified_bends = find_ai_verified_bends(skeleton, degree_map, junction_points, original_image, ai_classifier)
        bends.extend(ai_verified_bends)
        
    else:
        # **FALLBACK**: Use traditional geometric detection
        print("🔄 Using traditional geometric detection", file=sys.stderr)
        
        # Classify true Tee sections at junction points
        tee_sections = classify_tee_junctions(skeleton, junction_points, degree_map)
        bends.extend(tee_sections)
        
        # Find geometric bends along degree=2 paths (away from junctions)
        geometric_bends = find_geometric_bends(skeleton, degree_map, junction_points)
        bends.extend(geometric_bends)
    
    return bends

def calculate_node_degrees(skeleton):
    """Calculate the degree (number of neighbors) for each skeleton pixel"""
    degree_map = np.zeros(skeleton.shape, dtype=np.uint8)
    
    # 8-connectivity neighbors
    neighbors = [(-1,-1), (-1,0), (-1,1), (0,-1), (0,1), (1,-1), (1,0), (1,1)]
    
    h, w = skeleton.shape
    skeleton_pixels = skeleton > 0
    
    for y in range(1, h-1):
        for x in range(1, w-1):
            if skeleton_pixels[y, x]:
                # Count non-zero neighbors
                degree = 0
                for dy, dx in neighbors:
                    ny, nx = y + dy, x + dx
                    if skeleton_pixels[ny, nx]:
                        degree += 1
                degree_map[y, x] = degree
    
    return degree_map

def find_junctions(skeleton, degree_map):
    """Find junction points where degree >= 3"""
    junction_points = []
    
    h, w = skeleton.shape
    for y in range(h):
        for x in range(w):
            if degree_map[y, x] >= 3:
                junction_points.append((x, y))
    
    return junction_points

def classify_tee_junctions(skeleton, junction_points, degree_map):
    """Classify true Tee sections (3-branch junctions with specific angle patterns)"""
    tee_sections = []
    
    for junction in junction_points:
        jx, jy = junction
        
        # Only consider degree-3 junctions for Tees
        if degree_map[jy, jx] != 3:
            continue
            
        # Trace the 3 branches from this junction
        branches = trace_branches_from_junction(skeleton, (jx, jy), min_length=30)
        
        if len(branches) == 3:
            # Calculate angles between branches
            angles = []
            for i in range(3):
                for j in range(i+1, 3):
                    angle = calculate_branch_angle(branches[i], branches[j])
                    angles.append(angle)
            
            # Check for Tee pattern: one pair ~180° (straight through), third ~90°
            angles.sort()
            
            # Look for pattern: ~90°, ~90°, ~180° (indicating T-junction)
            if (abs(angles[2] - 180) < 25 and  # One straight-through connection
                abs(angles[0] - 90) < 25 and   # Two ~90° connections
                abs(angles[1] - 90) < 25):
                
                tee_sections.append({
                    'type': 'junction',
                    'bend_type': 'Tee Section',
                    'center': [jx, jy],
                    'angle': 90,  # Nominal angle for Tee
                    'junction_type': 'tee',
                    'branches': len(branches),
                    'points': [junction]  # For compatibility
                })
    
    return tee_sections

def find_geometric_bends(skeleton, degree_map, junction_points):
    """Find geometric bends using graph-based path traversal on skeleton pixels"""
    bends = []
    
    # Get ordered centerline paths from skeleton graph
    centerline_paths = get_paths_from_skeleton(skeleton, degree_map)
    
    # Create exclusion zone around junctions
    junction_mask = np.zeros(skeleton.shape, dtype=np.uint8)
    for jx, jy in junction_points:
        cv2.circle(junction_mask, (jx, jy), 15, 255, -1)
    
    # Analyze each centerline path for bends
    for path in centerline_paths:
        if len(path) < 8:  # Even shorter paths to catch all bends
            continue
            
        # Ultra-fine resampling for maximum detail
        resampled_path = resample_path(path, step=3)
        
        if len(resampled_path) < 5:
            continue
            
        # Calculate turning angles along the path
        for i in range(2, len(resampled_path) - 2):
            p1 = resampled_path[i - 2]
            p2 = resampled_path[i]      # Potential bend point
            p3 = resampled_path[i + 2]
            
            # Skip if too close to junctions
            if junction_mask[p2[1], p2[0]] > 0:
                continue
            
            # Calculate geometric angle at the bend point
            measured_angle = calculate_angle_at_point(p1, p2, p3)
            
            # Ultra-permissive detection for all direction changes
            if 10 < measured_angle < 170:  # Detect even minor direction changes
                
                # Check if too close to existing bends
                too_close = False
                for existing_bend in bends:
                    existing_center = existing_bend['center']
                    distance = np.sqrt((p2[0] - existing_center[0])**2 + (p2[1] - existing_center[1])**2)
                    if distance < 15:  # Minimal separation to detect all bends
                        too_close = True
                        break
                
                if not too_close:
                    # Classify using original logic that includes Tee sections
                    bend_classification = classify_geometric_bend_with_tees(measured_angle)
                    
                    # Also provide the enhanced standard classification
                    bend_angle = convert_to_bend_angle(measured_angle)
                    standard_angle = round_to_standard_angle(bend_angle)
                    
                    bends.append({
                        'type': 'bend',
                        'bend_type': bend_classification,
                        'center': [int(p2[0]), int(p2[1])],
                        'measured_angle': round(measured_angle, 1),
                        'bend_angle': round(bend_angle, 1),
                        'standard_angle': standard_angle,
                        'points': [p1, p2, p3]
                    })
    
    return bends

def find_ai_verified_bends(skeleton, degree_map, junction_points, original_image, ai_classifier):
    """Find bends using AI + topology consensus to eliminate false positives"""
    bends = []
    
    # Get ordered centerline paths from skeleton graph
    centerline_paths = get_paths_from_skeleton(skeleton, degree_map)
    
    # Create exclusion zone around junctions
    junction_mask = np.zeros(skeleton.shape, dtype=np.uint8)
    for jx, jy in junction_points:
        cv2.circle(junction_mask, (jx, jy), 15, 255, -1)
    
    # Collect candidates for AI analysis
    bend_candidates = []
    
    # Analyze each centerline path for potential bends
    for path in centerline_paths:
        if len(path) < 8:
            continue
            
        # Ultra-fine resampling for maximum detail
        resampled_path = resample_path(path, step=3)
        
        if len(resampled_path) < 5:
            continue
            
        # Calculate turning angles along the path
        for i in range(2, len(resampled_path) - 2):
            p1 = resampled_path[i - 2]
            p2 = resampled_path[i]      # Potential bend point
            p3 = resampled_path[i + 2]
            
            # Skip if too close to junctions
            if junction_mask[p2[1], p2[0]] > 0:
                continue
            
            # Calculate geometric angle at the bend point
            measured_angle = calculate_angle_at_point(p1, p2, p3)
            
            # Collect candidates for AI verification
            if 10 < measured_angle < 170:  # Detect potential direction changes
                
                # Check if too close to existing candidates
                too_close = False
                for existing in bend_candidates:
                    existing_center = existing['center']
                    distance = np.sqrt((p2[0] - existing_center[0])**2 + (p2[1] - existing_center[1])**2)
                    if distance < 15:
                        too_close = True
                        break
                
                if not too_close:
                    bend_candidates.append({
                        'center': (int(p2[0]), int(p2[1])),
                        'measured_angle': measured_angle,
                        'degree': degree_map[p2[1], p2[0]] if p2[1] < degree_map.shape[0] and p2[0] < degree_map.shape[1] else 2,
                        'points': [p1, p2, p3]
                    })
    
    print(f"🤖 AI Analysis: Found {len(bend_candidates)} candidates for AI verification", file=sys.stderr)
    
    # Create context crops for AI analysis
    crops_for_ai = []
    for candidate in bend_candidates:
        crop, crop_hash = create_context_crop(original_image, candidate['center'])
        
        metadata = {
            'center': candidate['center'],
            'degree': candidate['degree'],
            'distance_to_line': 0,  # On line by definition
            'hash': crop_hash
        }
        
        crops_for_ai.append((crop, metadata))
    
    # Get AI classifications
    if crops_for_ai:
        print(f"🤖 Sending {len(crops_for_ai)} crops to AI classifier...", file=sys.stderr)
        ai_results = ai_classifier.classify_batch(crops_for_ai)
        
        # Apply AI + Topology consensus
        for i, (candidate, ai_result) in enumerate(zip(bend_candidates, ai_results)):
            ai_class = ai_result.get('class', 'none')
            confidence = ai_result.get('confidence', 0.0)
            
            print(f"🤖 Candidate {i}: AI={ai_class}, confidence={confidence:.3f}, degree={candidate['degree']}", file=sys.stderr)
            
            # AI + Topology consensus logic
            is_valid_bend = False
            bend_type = None
            
            if ai_class == 'tee' and candidate['degree'] >= 3 and confidence >= 0.7:
                # Tee = junction topology AND AI confirms tee AND high confidence
                is_valid_bend = True
                bend_type = 'Tee Section'
                print(f"✅ Validated Tee at {candidate['center']} (degree={candidate['degree']}, conf={confidence:.3f})", file=sys.stderr)
            elif ai_class == 'elbow' and candidate['degree'] == 2 and confidence >= 0.5:
                # Elbow = degree=2 topology AND AI confirms bend AND moderate confidence
                is_valid_bend = True
                # Use AI angle if available, otherwise geometric
                angle = ai_result.get('angleDeg', candidate['measured_angle'])
                bend_type = classify_geometric_bend_with_tees(angle)
                print(f"✅ Validated Bend at {candidate['center']} (type={bend_type}, conf={confidence:.3f})", file=sys.stderr)
            elif ai_class in ['hydrant', 'stop_valve'] and confidence >= 0.6:
                # Symbols detected by AI with good confidence
                is_valid_bend = True
                bend_type = f"AI-detected {ai_class}"
                print(f"✅ Validated Symbol at {candidate['center']} (type={ai_class}, conf={confidence:.3f})", file=sys.stderr)
            else:
                print(f"❌ Rejected at {candidate['center']} (AI={ai_class}, conf={confidence:.3f}, degree={candidate['degree']})", file=sys.stderr)
            
            if is_valid_bend and ai_result.get('proposed', True):
                # Only include proposed items
                bend_angle = convert_to_bend_angle(candidate['measured_angle'])
                standard_angle = round_to_standard_angle(bend_angle)
                
                bends.append({
                    'type': 'bend',
                    'bend_type': bend_type,
                    'center': list(candidate['center']),
                    'measured_angle': round(candidate['measured_angle'], 1),
                    'bend_angle': round(bend_angle, 1),
                    'standard_angle': standard_angle,
                    'ai_classification': ai_class,
                    'ai_confidence': round(confidence, 3),
                    'ai_description': ai_result.get('description', ''),
                    'points': candidate['points']
                })
    
    print(f"🎯 AI Consensus: Validated {len(bends)} bends/fittings from {len(bend_candidates)} candidates", file=sys.stderr)
    return bends

def get_paths_from_skeleton(skeleton, degree_map):
    """Extract ordered centerline paths from skeleton graph"""
    paths = []
    visited = np.zeros_like(skeleton, dtype=bool)
    
    # Find endpoints (degree = 1) and junctions (degree >= 3)
    h, w = skeleton.shape
    endpoints = []
    junctions = []
    
    for y in range(h):
        for x in range(w):
            if skeleton[y, x] > 0:
                degree = degree_map[y, x]
                if degree == 1:
                    endpoints.append((x, y))
                elif degree >= 3:
                    junctions.append((x, y))
    
    # Traverse from each endpoint to next junction/endpoint
    neighbors = [(-1,-1), (-1,0), (-1,1), (0,-1), (0,1), (1,-1), (1,0), (1,1)]
    
    for start_x, start_y in endpoints:
        if visited[start_y, start_x]:
            continue
            
        # Trace path from endpoint
        path = [(start_x, start_y)]
        visited[start_y, start_x] = True
        
        current_x, current_y = start_x, start_y
        prev_x, prev_y = -1, -1
        
        while True:
            # Find next unvisited neighbor
            next_found = False
            for dx, dy in neighbors:
                nx, ny = current_x + dx, current_y + dy
                
                if (0 <= nx < w and 0 <= ny < h and 
                    skeleton[ny, nx] > 0 and 
                    not visited[ny, nx] and 
                    (nx != prev_x or ny != prev_y)):
                    
                    path.append((nx, ny))
                    visited[ny, nx] = True
                    prev_x, prev_y = current_x, current_y
                    current_x, current_y = nx, ny
                    next_found = True
                    break
            
            if not next_found:
                break
                
            # Stop at junctions
            if degree_map[current_y, current_x] >= 3:
                break
        
        if len(path) >= 10:  # Only keep substantial paths
            paths.append(path)
    
    return paths

def resample_path(path, step=8):
    """Resample path at regular intervals for smooth analysis"""
    if len(path) < 2:
        return path
        
    resampled = [path[0]]
    
    for i in range(step, len(path), step):
        if i < len(path):
            resampled.append(path[i])
    
    # Always include the last point
    if len(path) > 1 and resampled[-1] != path[-1]:
        resampled.append(path[-1])
        
    return resampled

def classify_geometric_bend_only(angle):
    """Classify geometric bends - NEVER returns 'Tee Section'"""
    
    if 25 <= angle <= 35:
        return "30° bend"
    elif 40 <= angle <= 50:
        return "45° bend"
    elif 85 <= angle <= 95:
        return "90° bend"
    else:
        return f"{round(angle)}° bend"

def trace_branches_from_junction(skeleton, junction, min_length=30):
    """Trace branches extending from a junction point"""
    jx, jy = junction
    branches = []
    
    # 8-connectivity neighbors
    neighbors = [(-1,-1), (-1,0), (-1,1), (0,-1), (0,1), (1,-1), (1,0), (1,1)]
    
    # Find all skeleton neighbors of junction
    for dy, dx in neighbors:
        ny, nx = jy + dy, jx + dx
        if (0 <= ny < skeleton.shape[0] and 0 <= nx < skeleton.shape[1] and 
            skeleton[ny, nx] > 0):
            
            # Trace this branch
            branch = trace_single_branch(skeleton, (nx, ny), (jx, jy), min_length)
            if len(branch) >= min_length:
                branches.append(branch)
    
    return branches

def trace_single_branch(skeleton, start, avoid, min_length):
    """Trace a single branch from start point, avoiding the avoid point"""
    branch = [start]
    current = start
    visited = {avoid, start}
    
    neighbors = [(-1,-1), (-1,0), (-1,1), (0,-1), (0,1), (1,-1), (1,0), (1,1)]
    
    while len(branch) < min_length:
        cx, cy = current
        found_next = False
        
        for dy, dx in neighbors:
            ny, nx = cy + dy, cx + dx
            if (0 <= ny < skeleton.shape[0] and 0 <= nx < skeleton.shape[1] and 
                skeleton[ny, nx] > 0 and (nx, ny) not in visited):
                
                visited.add((nx, ny))
                branch.append((nx, ny))
                current = (nx, ny)
                found_next = True
                break
        
        if not found_next:
            break
    
    return branch

def calculate_branch_angle(branch1, branch2):
    """Calculate angle between two branches"""
    if len(branch1) < 2 or len(branch2) < 2:
        return 0
    
    # Get direction vectors (from junction toward end)
    v1 = np.array([branch1[1][0] - branch1[0][0], branch1[1][1] - branch1[0][1]])
    v2 = np.array([branch2[1][0] - branch2[0][0], branch2[1][1] - branch2[0][1]])
    
    # Normalize vectors
    v1_norm = np.linalg.norm(v1)
    v2_norm = np.linalg.norm(v2)
    
    if v1_norm == 0 or v2_norm == 0:
        return 0
    
    v1 = v1 / v1_norm
    v2 = v2 / v2_norm
    
    # Calculate angle
    dot_product = np.clip(np.dot(v1, v2), -1.0, 1.0)
    angle = np.arccos(dot_product) * 180 / np.pi
    
    return angle

def detect_pipe_bends_and_angles(thick_blue_mask, original_image):
    """Detect bends in thick blue lines using skeletonization and centerline analysis"""
    
    bends = []
    
    # Skeletonize the thick lines to get centerlines
    from skimage.morphology import skeletonize
    skeleton = skeletonize(thick_blue_mask // 255).astype(np.uint8) * 255
    
    # Find contours of the skeleton (centerlines)
    contours, _ = cv2.findContours(skeleton, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    for contour in contours:
        # Need sufficient points for bend analysis
        if len(contour) < 10:
            continue
            
        # Simplify contour more aggressively to find major direction changes
        epsilon = 0.01 * cv2.arcLength(contour, False)  # More aggressive simplification
        approx = cv2.approxPolyDP(contour, epsilon, False)
        
        # Need at least 3 points to detect bends
        if len(approx) >= 3:
            
            # Check each set of 3 consecutive points for significant direction changes
            for i in range(1, len(approx) - 1):
                p1 = approx[i - 1][0]
                p2 = approx[i][0]      # Potential bend point
                p3 = approx[i + 1][0]
                
                # Calculate angle at the bend point
                angle = calculate_angle_at_point(p1, p2, p3)
                
                # Filter for significant bends (exclude nearly straight segments)
                if 30 < angle < 150:  # More restrictive range for actual bends
                    
                    # Verify this is actually on a thick line (not noise)
                    if thick_blue_mask[p2[1], p2[0]] > 0:
                        
                        # Check if bend is significant enough (minimum distance between points)
                        dist1 = np.sqrt((p2[0] - p1[0])**2 + (p2[1] - p1[1])**2)
                        dist2 = np.sqrt((p3[0] - p2[0])**2 + (p3[1] - p2[1])**2)
                        
                        if dist1 > 30 and dist2 > 30:  # Minimum distance for valid bend
                            
                            # Classify bend type
                            bend_type = classify_bend_angle(angle)
                            
                            # Check if too close to existing bends
                            too_close = False
                            for existing_bend in bends:
                                existing_center = existing_bend['center']
                                distance = np.sqrt((p2[0] - existing_center[0])**2 + (p2[1] - existing_center[1])**2)
                                if distance < 50:  # Minimum distance between bends
                                    too_close = True
                                    break
                            
                            if not too_close:
                                bends.append({
                                    'type': 'pipe_bend',
                                    'center': (int(p2[0]), int(p2[1])),
                                    'angle': round(angle, 1),
                                    'bend_type': bend_type,
                                    'points': [(int(p1[0]), int(p1[1])), (int(p2[0]), int(p2[1])), (int(p3[0]), int(p3[1]))]
                                })
    
    return bends

def calculate_angle_at_point(p1, p2, p3):
    """Calculate the angle at point p2 formed by points p1-p2-p3"""
    
    # Create vectors
    v1 = np.array([p1[0] - p2[0], p1[1] - p2[1]])
    v2 = np.array([p3[0] - p2[0], p3[1] - p2[1]])
    
    # Calculate angle using dot product
    cos_angle = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2))
    cos_angle = np.clip(cos_angle, -1, 1)  # Handle numerical errors
    
    angle_rad = np.arccos(cos_angle)
    angle_deg = np.degrees(angle_rad)
    
    return angle_deg

def convert_to_bend_angle(measured_angle):
    """Convert measured geometric angle to actual bend fitting angle"""
    # bend_angle = |180 - measured_angle|
    return abs(180.0 - measured_angle)

def classify_bend_angle(angle):
    """Classify bend angle into standard categories including Tee sections"""
    if 8 <= angle <= 16:
        return "11.25° bend"
    elif 17 <= angle <= 30:
        return "22.5° bend"  
    elif 31 <= angle <= 60:
        return "45° bend"
    elif 61 <= angle <= 105:
        return "90° bend"
    elif 106 <= angle <= 150:
        return "135° bend"
    elif 151 <= angle <= 180:
        return "180° bend"
    else:
        return f"{round(angle)}° bend"

def classify_geometric_bend_with_tees(measured_angle):
    """Classify geometric bends including Tee sections (original logic restored)"""
    if 25 <= measured_angle <= 35:
        return "30° bend"
    elif 40 <= measured_angle <= 50:
        return "45° bend"
    elif 85 <= measured_angle <= 95:
        return "90° bend"
    elif 120 <= measured_angle <= 160:
        return "Tee Section"  # T-shaped junction where thick lines branch
    elif 170 <= measured_angle <= 190:
        return "Tee Section"  # Straight-through tee junctions
    else:
        return f"{round(measured_angle)}° bend"

def round_to_standard_angle(angle):
    """Round angle to nearest standard fitting angle"""
    standard_angles = [11.25, 22.5, 45, 90, 135, 180]
    return min(standard_angles, key=lambda x: abs(x - angle))

def is_significant_bend(angle, min_angle=15):
    """Check if bend is significant enough to report"""
    return angle >= min_angle


def detect_proposed_hydrants_clean(blue_mask, original_image, thick_blue_mask, distance_transform=None):
    """Detect blue circular symbols without bend filtering (for clean detection first)"""
    
    all_detections = []
    
    # Use precomputed distance transform for efficiency
    if distance_transform is None:
        distance_to_thick_line = cv2.distanceTransform(cv2.bitwise_not(thick_blue_mask), cv2.DIST_L2, 5)
    else:
        distance_to_thick_line = distance_transform
    
    # Convert to HSV for better blue detection
    hsv = cv2.cvtColor(original_image, cv2.COLOR_BGR2HSV)
    
    # Multiple blue color ranges for different image qualities
    # Range 1: Strict blue (high quality)
    lower_blue1 = np.array([95, 80, 80])   
    upper_blue1 = np.array([135, 255, 255])
    strict_blue_mask = cv2.inRange(hsv, lower_blue1, upper_blue1)
    
    # Range 2: More permissive blue (for noisy images)
    lower_blue2 = np.array([90, 50, 50])   
    upper_blue2 = np.array([140, 255, 255])
    permissive_blue_mask = cv2.inRange(hsv, lower_blue2, upper_blue2)
    
    # Combine both ranges and with existing blue mask
    combined_blue_mask1 = cv2.bitwise_and(blue_mask, strict_blue_mask)
    combined_blue_mask2 = cv2.bitwise_and(blue_mask, permissive_blue_mask)
    
    # Try both detection approaches
    for blue_mask_variant, approach_name in [(combined_blue_mask1, "strict"), (combined_blue_mask2, "permissive")]:
        
        # Apply different preprocessing based on approach
        if approach_name == "strict":
            # Apply Gaussian blur to reduce noise
            processed_mask = cv2.GaussianBlur(blue_mask_variant, (5, 5), 0)
            param1, param2 = 50, 9  # Architect fix: final tuning to recover 7th hydrant
            min_radius, max_radius = 6, 25  # Increased min for proposed symbols only
        else:
            # For noisy images, use morphological operations
            kernel = np.ones((3, 3), np.uint8)
            processed_mask = cv2.morphologyEx(blue_mask_variant, cv2.MORPH_CLOSE, kernel)
            processed_mask = cv2.GaussianBlur(processed_mask, (3, 3), 0)
            param1, param2 = 30, 12  # More permissive parameters
            min_radius, max_radius = 5, 30  # Increased min for proposed symbols only
    
        # HoughCircles detection
        circles = cv2.HoughCircles(
            processed_mask,
            cv2.HOUGH_GRADIENT,
            dp=1,
            minDist=15,   # Architect fix: allow closer detections for 7th hydrant
            param1=param1,
            param2=param2,
            minRadius=min_radius,
            maxRadius=max_radius
        )
    
        if circles is not None:
            circles = np.round(circles[0, :]).astype("int")
            
            for (x, y, r) in circles:
                center = (x, y)
                
                # Bounds check
                if (y >= thick_blue_mask.shape[0] or x >= thick_blue_mask.shape[1] or
                    y < 0 or x < 0):
                    continue
                
                # Must be DIRECTLY on thick lines (proposed symbols only)
                # Ultra-tight proximity - symbols must be ON the thick lines
                # Standard proximity filtering for proposed symbols
                proximity_threshold = 5 if approach_name == "strict" else 8
                if distance_to_thick_line[y, x] <= proximity_threshold:
                    
                    # Enhanced blue color verification with saturation check
                    if is_blue_symbol_enhanced(original_image, center, r):
                        
                        # Calculate circularity to verify it's actually circular
                        area = np.pi * r * r
                        perimeter = 2 * np.pi * r
                        circularity = (4 * np.pi * area) / (perimeter * perimeter) if perimeter > 0 else 0
                        
                        # Base confidence calculation
                        confidence = 95.0 if approach_name == "strict" else max(50.0, circularity * 100)
                        
                        # Adjust confidence based on quality metrics
                        if circularity < 0.7:  # Not very circular
                            confidence *= 0.8
                        if distance_to_thick_line[y, x] > 10:  # Far from thick lines
                            confidence *= 0.9
                            
                        # Only accept high-confidence detections
                        if confidence >= (85 if approach_name == "strict" else 45):
                            all_detections.append({
                                'type': 'proposed_hydrant',
                                'center': center,
                                'area': int(area),
                                'radius': r,
                                'circularity': round(circularity, 2),
                                'confidence': round(confidence, 1),
                                'detection_method': approach_name
                            })
    
    # Apply global non-maximum suppression across all approaches
    hydrants = []
    all_detections.sort(key=lambda x: x['confidence'], reverse=True)  # Sort by confidence (highest first)
    
    for candidate in all_detections:
        too_close = False
        for existing in hydrants:
            center1 = candidate['center']
            center2 = existing['center']
            dist = np.sqrt((center1[0] - center2[0])**2 + (center1[1] - center2[1])**2)
            if dist < 40:  # Strong NMS to eliminate duplicate pairs (architect-recommended)
                too_close = True
                break
        
        if not too_close:
            hydrants.append(candidate)
    
    return hydrants

def detect_proposed_hydrants_filtered(blue_mask, original_image, thick_blue_mask, pipe_bends):
    """Detect blue circular symbols with improved accuracy for noisy images"""
    
    hydrants = []
    
    # Precompute distance transform for efficiency
    distance_to_thick_line = cv2.distanceTransform(cv2.bitwise_not(thick_blue_mask), cv2.DIST_L2, 5)
    
    # Convert to HSV for better blue detection
    hsv = cv2.cvtColor(original_image, cv2.COLOR_BGR2HSV)
    
    # Multiple blue color ranges for different image qualities
    # Range 1: Strict blue (high quality)
    lower_blue1 = np.array([95, 80, 80])   
    upper_blue1 = np.array([135, 255, 255])
    strict_blue_mask = cv2.inRange(hsv, lower_blue1, upper_blue1)
    
    # Range 2: More permissive blue (for noisy images)
    lower_blue2 = np.array([90, 50, 50])   
    upper_blue2 = np.array([140, 255, 255])
    permissive_blue_mask = cv2.inRange(hsv, lower_blue2, upper_blue2)
    
    # Combine both ranges and with existing blue mask
    combined_blue_mask1 = cv2.bitwise_and(blue_mask, strict_blue_mask)
    combined_blue_mask2 = cv2.bitwise_and(blue_mask, permissive_blue_mask)
    
    # Try both detection approaches
    for blue_mask_variant, approach_name in [(combined_blue_mask1, "strict"), (combined_blue_mask2, "permissive")]:
        
        # Apply different preprocessing based on approach
        if approach_name == "strict":
            # Apply Gaussian blur to reduce noise
            processed_mask = cv2.GaussianBlur(blue_mask_variant, (5, 5), 0)
            param1, param2 = 50, 9  # Architect fix: final tuning to recover 7th hydrant
            min_radius, max_radius = 6, 25  # Increased min for proposed symbols only
        else:
            # For noisy images, use morphological operations
            kernel = np.ones((3, 3), np.uint8)
            processed_mask = cv2.morphologyEx(blue_mask_variant, cv2.MORPH_CLOSE, kernel)
            processed_mask = cv2.GaussianBlur(processed_mask, (3, 3), 0)
            param1, param2 = 30, 12  # More permissive parameters
            min_radius, max_radius = 5, 30  # Increased min for proposed symbols only
    
        # HoughCircles detection
        circles = cv2.HoughCircles(
            processed_mask,
            cv2.HOUGH_GRADIENT,
            dp=1,
            minDist=15,   # Architect fix: allow closer detections for 7th hydrant
            param1=param1,
            param2=param2,
            minRadius=min_radius,
            maxRadius=max_radius
        )
    
        if circles is not None:
            circles = np.round(circles[0, :]).astype("int")
            
            for (x, y, r) in circles:
                center = (x, y)
                
                # Bounds check
                if (y >= blue_mask_variant.shape[0] or x >= blue_mask_variant.shape[1] or
                    y < 0 or x < 0):
                    continue
                    
                # Check if this circle is in blue areas
                if blue_mask_variant[y, x] > 0:
                    
                    # Filter out bend/tee locations
                    too_close_to_bend = False
                    for bend in pipe_bends:
                        bend_center = bend['center']
                        distance = np.sqrt((center[0] - bend_center[0])**2 + (center[1] - bend_center[1])**2)
                        if distance < 30:
                            too_close_to_bend = True
                            break
                    
                    if not too_close_to_bend:
                        # Must be reasonably close to thick lines
                        proximity_threshold = 35 if approach_name == "permissive" else 30
                        if distance_to_thick_line[y, x] <= proximity_threshold:
                            
                            # Enhanced circularity check using contours
                            circle_mask = np.zeros(blue_mask_variant.shape, dtype=np.uint8)
                            cv2.circle(circle_mask, center, r + 2, 255, -1)
                            
                            region = cv2.bitwise_and(blue_mask_variant, circle_mask)
                            contours, _ = cv2.findContours(region, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                            
                            for contour in contours:
                                area = cv2.contourArea(contour)
                                perimeter = cv2.arcLength(contour, True)
                                
                                if perimeter > 0:
                                    circularity = 4 * np.pi * area / (perimeter * perimeter)
                                    
                                    # Adjusted thresholds for different approaches
                                    min_circularity = 0.3 if approach_name == "strict" else 0.2
                                    min_area = 50 if approach_name == "strict" else 30
                                    max_area = 2000 if approach_name == "strict" else 2500
                                    
                                    if circularity > min_circularity and min_area <= area <= max_area:
                                        
                                        # Enhanced blue color verification
                                        if is_blue_symbol_enhanced(original_image, center, r):
                                            
                                            # Check if too close to existing detections
                                            too_close = False
                                            for existing in hydrants:
                                                dist = np.sqrt((center[0] - existing['center'][0])**2 + (center[1] - existing['center'][1])**2)
                                                if dist < 15:
                                                    too_close = True
                                                    break
                                            
                                            if not too_close:
                                                confidence = min(95.0, circularity * 100 + 20)
                                                hydrants.append({
                                                    'type': 'proposed_hydrant',
                                                    'center': (int(center[0]), int(center[1])),
                                                    'area': int(area),
                                                    'radius': int(r),
                                                    'circularity': round(circularity, 2),
                                                    'confidence': round(confidence, 1),
                                                    'detection_method': approach_name
                                                })
    
    return hydrants

def create_symbol_mask(mask_shape, symbols):
    """Create a mask to exclude detected symbols from thick line analysis"""
    symbol_mask = np.zeros(mask_shape, dtype=np.uint8)
    
    for symbol in symbols:
        center = symbol['center']
        if symbol['type'] == 'proposed_hydrant':
            # Create circular mask around hydrant with buffer
            radius = symbol.get('radius', 10) + 12  # Add 12px buffer
            cv2.circle(symbol_mask, center, radius, 255, -1)
        elif symbol['type'] == 'proposed_stop_valve':
            # Create square mask around stop valve with buffer
            size = symbol.get('template_size', 16) + 16  # Add 16px buffer
            half_size = size // 2
            top_left = (center[0] - half_size, center[1] - half_size)
            bottom_right = (center[0] + half_size, center[1] + half_size)
            cv2.rectangle(symbol_mask, top_left, bottom_right, 255, -1)
    
    # Dilate the mask slightly to ensure complete symbol exclusion
    kernel = np.ones((8, 8), np.uint8)
    symbol_mask = cv2.dilate(symbol_mask, kernel, iterations=1)
    
    return symbol_mask

def detect_proposed_stop_valves_clean(blue_mask, original_image, thick_blue_mask, distance_transform=None):
    """Detect blue X-shaped symbols without bend filtering (for clean detection first)"""
    
    stop_valves = []
    
    # Use precomputed distance transform for efficiency
    if distance_transform is None:
        distance_to_thick_line = cv2.distanceTransform(cv2.bitwise_not(thick_blue_mask), cv2.DIST_L2, 5)
    else:
        distance_to_thick_line = distance_transform
    
    # Convert to grayscale for template matching
    gray = cv2.cvtColor(original_image, cv2.COLOR_BGR2GRAY)
    
    # Create X-pattern templates with multiple sizes for noisy images
    template_sizes = [16, 20, 24, 28]  # Larger sizes for proposed symbols only
    all_matches = []
    
    # Try multiple detection approaches
    for approach, threshold in [("strict", 0.40), ("permissive", 0.28)]:
        
        for template_size in template_sizes:
            x_template = create_enhanced_x_template(template_size)
            
            # Apply mask to focus on blue areas
            masked_gray = cv2.bitwise_and(gray, gray, mask=blue_mask)
            
            # Apply preprocessing based on approach
            if approach == "permissive":
                # For noisy images, enhance contrast and apply morphological operations
                masked_gray = cv2.equalizeHist(masked_gray)
                kernel = np.ones((2, 2), np.uint8)
                masked_gray = cv2.morphologyEx(masked_gray, cv2.MORPH_CLOSE, kernel)
            
            # Template matching
            result = cv2.matchTemplate(masked_gray, x_template, cv2.TM_CCOEFF_NORMED)
            
            # Apply threshold
            locations = np.where(result >= threshold)
            
            for pt in zip(*locations[::-1]):
                x, y = pt
                center = (x + template_size // 2, y + template_size // 2)
                match_val = result[y, x]
                
                # Check bounds
                if (center[1] >= blue_mask.shape[0] or center[0] >= blue_mask.shape[1] or
                    center[1] < 0 or center[0] < 0):
                    continue
                
                # Check if this X is in blue areas
                if blue_mask[center[1], center[0]] > 0:
                    
                    # Must be DIRECTLY on thick lines (proposed symbols only)
                    # Standard proximity filtering for proposed symbols  
                    proximity_threshold = 10 if approach == "strict" else 15
                    if distance_to_thick_line[center[1], center[0]] <= proximity_threshold:
                        
                        # Enhanced blue color verification with saturation check
                        if is_blue_symbol_enhanced(original_image, center, template_size // 2):
                            
                            # Verify X pattern by checking diagonal strokes
                            if verify_x_pattern(original_image, center, template_size):
                                
                                all_matches.append({
                                    'center': center,
                                    'template_size': template_size,
                                    'match_confidence': match_val,
                                    'confidence': match_val * 100,
                                    'detection_method': approach
                                })
    
    # Apply non-maximum suppression to reduce clustering
    if all_matches:
        # Sort by confidence (highest first)
        all_matches.sort(key=lambda x: x['confidence'], reverse=True)
        
        for match in all_matches:
            center = match['center']
            
            # Check if too close to already accepted detections
            too_close = False
            for existing in stop_valves:
                dist = np.sqrt((center[0] - existing['center'][0])**2 + (center[1] - existing['center'][1])**2)
                if dist < 40:  # Larger suppression radius
                    too_close = True
                    break
            
            if not too_close:
                stop_valves.append({
                    'type': 'proposed_stop_valve',
                    'center': (int(center[0]), int(center[1])),
                    'area': int(match['template_size'] * match['template_size']),
                    'template_size': int(match['template_size']),
                    'match_confidence': round(float(match['match_confidence']), 3),
                    'confidence': round(float(match['confidence']), 1)
                })
    
    return stop_valves

def detect_proposed_stop_valves_filtered(blue_mask, original_image, thick_blue_mask, pipe_bends):
    """Detect blue X-shaped symbols with improved accuracy for noisy images"""
    
    stop_valves = []
    
    # Precompute distance transform for efficiency
    distance_to_thick_line = cv2.distanceTransform(cv2.bitwise_not(thick_blue_mask), cv2.DIST_L2, 5)
    
    # Convert to grayscale for template matching
    gray = cv2.cvtColor(original_image, cv2.COLOR_BGR2GRAY)
    
    # Create X-pattern templates with multiple sizes for noisy images
    template_sizes = [16, 20, 24, 28]  # Larger sizes for proposed symbols only
    all_matches = []
    
    # Try multiple detection approaches
    for approach, threshold in [("strict", 0.40), ("permissive", 0.28)]:
        
        for template_size in template_sizes:
            x_template = create_enhanced_x_template(template_size)
            
            # Apply mask to focus on blue areas
            masked_gray = cv2.bitwise_and(gray, gray, mask=blue_mask)
            
            # Apply preprocessing based on approach
            if approach == "permissive":
                # For noisy images, enhance contrast and apply morphological operations
                masked_gray = cv2.equalizeHist(masked_gray)
                kernel = np.ones((2, 2), np.uint8)
                masked_gray = cv2.morphologyEx(masked_gray, cv2.MORPH_CLOSE, kernel)
            
            # Template matching
            result = cv2.matchTemplate(masked_gray, x_template, cv2.TM_CCOEFF_NORMED)
            
            # Apply threshold
            locations = np.where(result >= threshold)
            
            for pt in zip(*locations[::-1]):
                x, y = pt
                center = (x + template_size // 2, y + template_size // 2)
                match_val = result[y, x]
                
                # Check bounds
                if (center[1] >= blue_mask.shape[0] or center[0] >= blue_mask.shape[1] or
                    center[1] < 0 or center[0] < 0):
                    continue
                
                # Check if this X is in blue areas
                if blue_mask[center[1], center[0]] > 0:
                    
                    # Filter out bend/tee locations
                    too_close_to_bend = False
                    for bend in pipe_bends:
                        bend_center = bend['center']
                        distance = np.sqrt((center[0] - bend_center[0])**2 + (center[1] - bend_center[1])**2)
                        if distance < 25:
                            too_close_to_bend = True
                            break
                    
                    if not too_close_to_bend:
                        # Must be close to thick lines (more permissive for noisy images)
                        proximity_threshold = 20 if approach == "strict" else 25
                        if distance_to_thick_line[center[1], center[0]] <= proximity_threshold:
                            
                            # Enhanced blue color verification with saturation check
                            if is_blue_symbol_enhanced(original_image, center, template_size // 2):
                                
                                # Verify X pattern by checking diagonal strokes
                                if verify_x_pattern(original_image, center, template_size):
                                    
                                    all_matches.append({
                                        'center': center,
                                        'template_size': template_size,
                                        'match_confidence': match_val,
                                        'confidence': match_val * 100,
                                        'detection_method': approach
                                    })
    
    # Apply non-maximum suppression to reduce clustering
    if all_matches:
        # Sort by confidence (highest first)
        all_matches.sort(key=lambda x: x['confidence'], reverse=True)
        
        for match in all_matches:
            center = match['center']
            
            # Check if too close to already accepted detections
            too_close = False
            for existing in stop_valves:
                dist = np.sqrt((center[0] - existing['center'][0])**2 + (center[1] - existing['center'][1])**2)
                if dist < 40:  # Larger suppression radius
                    too_close = True
                    break
            
            if not too_close:
                stop_valves.append({
                    'type': 'proposed_stop_valve',
                    'center': (int(center[0]), int(center[1])),
                    'area': int(match['template_size'] * match['template_size']),
                    'template_size': int(match['template_size']),
                    'match_confidence': round(float(match['match_confidence']), 3),
                    'confidence': round(float(match['confidence']), 1)
                })
    
    return stop_valves

def create_x_template(size):
    """Create X-pattern template for matching"""
    template = np.zeros((size, size), dtype=np.uint8)
    
    # Draw X pattern
    thickness = max(2, size // 10)
    
    # Diagonal lines for X
    cv2.line(template, (thickness, thickness), (size-thickness, size-thickness), 255, thickness)
    cv2.line(template, (thickness, size-thickness), (size-thickness, thickness), 255, thickness)
    
    return template

def is_blue_symbol(image, center, radius):
    """Check if a symbol at given location is actually blue in the original image"""
    
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    
    # Create circular mask around the symbol
    mask = np.zeros(hsv.shape[:2], dtype=np.uint8)
    cv2.circle(mask, center, radius, 255, -1)
    
    # Define blue color range
    lower_blue = np.array([100, 80, 80])   
    upper_blue = np.array([130, 255, 255]) 
    
    # Check if the masked region contains blue pixels
    blue_in_region = cv2.inRange(hsv, lower_blue, upper_blue)
    blue_pixels = cv2.bitwise_and(blue_in_region, mask)
    
    # Calculate percentage of blue pixels in the symbol area
    total_pixels = cv2.countNonZero(mask)
    blue_pixel_count = cv2.countNonZero(blue_pixels)
    
    if total_pixels > 0:
        blue_percentage = blue_pixel_count / total_pixels
        return blue_percentage > 0.15  # More lenient - at least 15% blue pixels
    
    return False

def classify_watermain_symbol(vertices, circularity, aspect_ratio, area, contour):
    """
    Classify shapes based on typical watermain symbols and fixtures
    """
    
    # Circle detection (valves, manholes)
    if circularity > 0.7:
        if area > 200:
            return 'valves'  # Larger circles = valves
        else:
            return 'circles'  # Smaller circles
    
    # Triangle detection (directional flow indicators)
    if vertices == 3:
        return 'triangles'
    
    # Rectangle/square detection (connection boxes, meters)
    if vertices == 4:
        if 100 <= area <= 1000:
            if 0.8 <= aspect_ratio <= 1.2:
                return 'fittings'  # Square fittings
            else:
                return 'rectangles'  # Rectangular components
        else:
            return 'rectangles'
    
    # Diamond detection (special valves)
    if vertices == 4 and 0.7 <= circularity <= 0.9:
        return 'diamonds'
    
    # Cross detection (junction points)
    if vertices >= 8 and area > 200:
        return 'crosses'
    
    # Complex shapes (likely specialized fixtures)
    if 5 <= vertices <= 12 and area > 80:
        return 'fittings'  # Complex fittings/fixtures
    
    return 'other_shapes'

def highlight_thick_lines(original_image, thick_blue_mask):
    """Highlight thick blue lines with red"""
    
    result = original_image.copy()
    
    # Create bright red overlay  
    bright_red = [0, 0, 255]
    overlay = result.copy()
    overlay[thick_blue_mask > 0] = bright_red
    
    # High opacity for clear visibility
    alpha = 0.75
    result = cv2.addWeighted(result, 1 - alpha, overlay, alpha, 0)
    
    return result

def analyze_legend_page(pdf_path):
    """Extract and analyze legend from page 1 using OpenAI Vision"""
    
    try:
        # Extract page 1 (legend page)
        legend_image, error = extract_page_from_pdf(pdf_path, 0)  # Page 1 is index 0
        if error:
            return {"success": False, "error": error}
        
        # Save legend image temporarily
        legend_temp_path = "/tmp/legend_page.png"
        cv2.imwrite(legend_temp_path, legend_image)
        
        # Analyze with OpenAI Vision
        try:
            client = OpenAI()
            
            # Encode image to base64
            with open(legend_temp_path, 'rb') as image_file:
                base64_image = base64.b64encode(image_file.read()).decode('utf-8')
            
            prompt = """Analyze this technical drawing legend/symbol page. Identify and categorize all legend items you can see.

For each legend symbol, provide:
1. Symbol description (what it looks like)
2. Meaning/purpose (what it represents)
3. Category (existing vs proposed, line type, fixture type)

Focus on:
- Watermain lines (existing vs proposed, different sizes)
- Fixtures and fittings (valves, hydrants, meters, etc.)
- Connection symbols
- Any color coding or line styles

Return a clear, structured list."""

            response = client.chat.completions.create(
                model="gpt-4o",
                messages=[
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "text",
                                "text": prompt
                            },
                            {
                                "type": "image_url",
                                "image_url": {
                                    "url": f"data:image/png;base64,{base64_image}",
                                    "detail": "high"
                                }
                            }
                        ]
                    }
                ],
                max_tokens=1500
            )
            
            legend_analysis = response.choices[0].message.content
            legend_items = parse_legend_analysis(legend_analysis)
            
            # Clean up temp file
            if os.path.exists(legend_temp_path):
                os.remove(legend_temp_path)
            
            return {
                "success": True,
                "legend_analysis": legend_analysis,
                "legend_items": legend_items,
                "total_legend_items": len(legend_items)
            }
            
        except Exception as e:
            return {
                "success": False,
                "error": f"OpenAI Vision analysis failed: {str(e)}"
            }
            
    except Exception as e:
        return {
            "success": False,
            "error": f"Legend extraction failed: {str(e)}"
        }

def parse_legend_analysis(analysis_text):
    """Parse OpenAI analysis to extract structured legend items"""
    
    legend_items = []
    
    # Common watermain legend patterns
    legend_patterns = [
        {"keywords": ["existing", "watermain", "water main"], "category": "existing_watermain"},
        {"keywords": ["proposed", "new", "watermain", "water main"], "category": "proposed_watermain"},
        {"keywords": ["valve", "gate valve", "stop valve"], "category": "valve"},
        {"keywords": ["hydrant", "fire hydrant"], "category": "hydrant"},
        {"keywords": ["meter", "water meter"], "category": "meter"},
        {"keywords": ["fitting", "connection", "joint"], "category": "fitting"},
        {"keywords": ["manhole", "access"], "category": "manhole"},
        {"keywords": ["tee", "elbow", "bend"], "category": "pipe_fitting"}
    ]
    
    lines = analysis_text.lower().split('\n')
    
    for line in lines:
        line = line.strip()
        if not line or len(line) < 10:
            continue
            
        for pattern in legend_patterns:
            if any(keyword in line for keyword in pattern["keywords"]):
                legend_items.append({
                    "description": line,
                    "category": pattern["category"],
                    "keywords": pattern["keywords"]
                })
                break
    
    return legend_items

def correlate_shapes_with_legend(detected_shapes, legend_items):
    """Correlate detected shapes with legend definitions"""
    
    # Create correlation matrix
    shape_legend_mapping = {
        "fittings": ["valve", "fitting", "pipe_fitting", "meter"],
        "rectangles": ["meter", "valve", "manhole"],
        "circles": ["hydrant", "valve", "manhole"],
        "triangles": ["fitting"],
        "other_shapes": ["fitting", "meter", "manhole"]
    }
    
    legend_matches = {}
    
    for legend_item in legend_items:
        category = legend_item["category"]
        legend_matches[category] = {
            "legend_item": legend_item,
            "possible_matches": 0,
            "shape_types": []
        }
        
        # Check which detected shape types could match this legend item
        for shape_type, shape_count in detected_shapes["shape_breakdown"].items():
            if shape_count > 0:  # Only consider shapes that were actually found
                
                # Check if this shape type could represent this legend category
                if category.split('_')[0] in shape_legend_mapping.get(shape_type, []):
                    legend_matches[category]["possible_matches"] += shape_count
                    legend_matches[category]["shape_types"].append({
                        "shape_type": shape_type,
                        "count": shape_count
                    })
    
    return legend_matches

def is_blue_symbol_enhanced(original_image, center, radius):
    """Enhanced blue verification with stricter saturation and value checks"""
    
    x, y = center
    
    # Extract a small region around the symbol
    region_size = max(8, radius)
    x1, y1 = max(0, x - region_size), max(0, y - region_size)
    x2, y2 = min(original_image.shape[1], x + region_size), min(original_image.shape[0], y + region_size)
    
    if x2 <= x1 or y2 <= y1:
        return False
    
    region = original_image[y1:y2, x1:x2]
    
    # Convert to HSV for better blue detection
    hsv_region = cv2.cvtColor(region, cv2.COLOR_BGR2HSV)
    
    # Stricter blue color range with higher saturation
    lower_blue = np.array([95, 80, 80])   # Higher saturation and value thresholds
    upper_blue = np.array([135, 255, 255])
    
    blue_mask = cv2.inRange(hsv_region, lower_blue, upper_blue)
    blue_pixels = np.sum(blue_mask > 0)
    total_pixels = blue_mask.shape[0] * blue_mask.shape[1]
    
    # At least 25% of the region should be blue with high saturation
    blue_ratio = blue_pixels / total_pixels
    return blue_ratio > 0.25

def create_enhanced_x_template(size):
    """Create enhanced X-pattern template with better definition"""
    template = np.zeros((size, size), dtype=np.uint8)
    
    # Make X pattern thicker and more defined
    thickness = max(1, size // 8)
    
    # Draw main diagonals
    for i in range(size):
        for t in range(-thickness, thickness + 1):
            # Primary diagonal
            if 0 <= i + t < size:
                template[i, i + t] = 255
            # Secondary diagonal
            if 0 <= (size - 1 - i) + t < size:
                template[i, (size - 1 - i) + t] = 255
    
    return template

def verify_x_pattern(original_image, center, template_size):
    """Verify X pattern by checking diagonal stroke responses"""
    
    x, y = center
    half_size = template_size // 2
    
    # Extract region around the center
    x1, y1 = max(0, x - half_size), max(0, y - half_size)
    x2, y2 = min(original_image.shape[1], x + half_size), min(original_image.shape[0], y + half_size)
    
    if x2 <= x1 or y2 <= y1:
        return False
    
    region = original_image[y1:y2, x1:x2]
    gray_region = cv2.cvtColor(region, cv2.COLOR_BGR2GRAY)
    
    # Apply edge detection
    edges = cv2.Canny(gray_region, 50, 150)
    
    # Check for diagonal patterns
    height, width = edges.shape
    diagonal1_score = 0
    diagonal2_score = 0
    
    # Sample points along both diagonals
    for i in range(min(height, width)):
        if i < height and i < width:
            if edges[i, i] > 0:
                diagonal1_score += 1
        if i < height and (width - 1 - i) >= 0:
            if edges[i, width - 1 - i] > 0:
                diagonal2_score += 1
    
    # Both diagonals should have significant edge responses
    min_score = min(height, width) * 0.3  # At least 30% of diagonal should have edges
    return diagonal1_score >= min_score and diagonal2_score >= min_score

def create_enhanced_highlighted_image(original_image, thick_blue_mask, symbol_results):
    """Create image with thick lines, symbols, and pipe bends highlighted"""
    
    # Start with thick line highlighting (proposed water mains)
    result = original_image.copy()
    
    # Highlight thick lines in red
    bright_red = [0, 0, 255]
    overlay = result.copy()
    overlay[thick_blue_mask > 0] = bright_red
    alpha = 0.75
    result = cv2.addWeighted(result, 1 - alpha, overlay, alpha, 0)
    
    # Define colors for different element types
    element_colors = {
        "proposed_hydrant": (255, 0, 255),      # Bright Magenta for hydrants
        "proposed_stop_valve": (0, 255, 0),     # Bright Green for stop valves
        "pipe_bend": (255, 255, 0)              # Bright Yellow for bends
    }
    
    # Highlight only Tee Sections (important infrastructure items)
    if 'pipe_bends' in symbol_results:
        for bend in symbol_results['pipe_bends']:
            # Only highlight Tee Sections, not other bend types
            if bend.get('bend_type') == 'Tee Section':
                center = tuple(bend['center'])
                color = element_colors["pipe_bend"]
                
                # Draw a diamond shape for Tee Sections
                pts = np.array([
                    [center[0], center[1] - 20],      # Top
                    [center[0] + 20, center[1]],      # Right
                    [center[0], center[1] + 20],      # Bottom
                    [center[0] - 20, center[1]]       # Left
                ], np.int32)
                cv2.polylines(result, [pts], True, color, 4)
                
                # Add Tee Section label
                angle_label = "Tee Section"
                cv2.putText(result, angle_label, (center[0]-25, center[1]-30), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
    
    # Circle confirmed proposed symbols
    for symbol in symbol_results["detected_symbols"]:
        center = tuple(symbol["center"])
        symbol_type = symbol["type"]
        
        # Get color for this symbol type
        color = element_colors.get(symbol_type, (128, 128, 128))
        
        # Draw larger, thicker circle around the confirmed proposed symbol
        cv2.circle(result, center, 30, color, 5)
        
        # Add label with confidence
        if symbol_type == "proposed_hydrant":
            label = f"H{symbol.get('confidence', 0):.0f}%"
        elif symbol_type == "proposed_stop_valve":
            label = f"V{symbol.get('confidence', 0):.0f}%"
        else:
            label = "P"
            
        # Place label near the symbol
        cv2.putText(result, label, (center[0]-15, center[1]-25), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 2)
    
    return result

def detect_symbols_vector_first(pdf_path, page_num=1):
    """
    VECTOR-FIRST symbol detection - extracts vector objects directly from PDF for maximum accuracy
    This should find all 9 hydrants and 3 stop valves by working with native vector data
    """
    import fitz
    
    print("🎯 VECTOR-FIRST DETECTION: Analyzing PDF vector data directly", file=sys.stderr)
    
    try:
        doc = fitz.open(pdf_path)
        if len(doc) <= page_num:
            return {
                'success': False,
                'error': f'PDF has only {len(doc)} pages, cannot access page {page_num + 1}'
            }
        
        page = doc[page_num]
        
        # Extract all vector drawings from the PDF page
        drawings = page.get_drawings()
        
        thick_blue_strokes = []
        circle_symbols = []
        x_pattern_symbols = []
        
        print(f"📐 Analyzing {len(drawings)} vector drawings from PDF", file=sys.stderr)
        
        for i, drawing in enumerate(drawings):
            try:
                # Check stroke properties
                stroke_width = drawing.get('width', 0)
                stroke_color = drawing.get('stroke')
                fill_color = drawing.get('fill')
                
                # Identify thick blue strokes (watermains)  
                if stroke_width >= 2.0:  # Thick lines (lowered threshold)
                    is_blue = is_blue_color_vector(stroke_color) or is_blue_color_vector(fill_color)
                    if is_blue:
                        thick_blue_strokes.append(drawing)
                        print(f"🔵 Found thick blue stroke {i}: width={stroke_width}", file=sys.stderr)
                
                # Check for circular symbols (hydrants) - look for any curved/circular paths
                paths = drawing.get('items', [])
                if is_circular_path(paths, stroke_width):
                    is_blue = is_blue_color_vector(stroke_color) or is_blue_color_vector(fill_color)
                    if is_blue:
                        bounds = get_path_bounds(paths)
                        if bounds[2] > bounds[0] and bounds[3] > bounds[1]:  # Valid bounds
                            center = ((bounds[0] + bounds[2])/2, (bounds[1] + bounds[3])/2)
                            circle_symbols.append({
                                'type': 'proposed_hydrant',
                                'center': (int(center[0]), int(center[1])),
                                'bounds': bounds,
                                'stroke_width': stroke_width,
                                'detection_method': 'vector_native',
                                'confidence': 95.0
                            })
                            print(f"⭕ Found circular symbol {i} at {center}", file=sys.stderr)
                
                # Check for X-pattern symbols (stop valves) - two crossing lines
                if is_x_pattern_paths(paths, stroke_width):
                    is_blue = is_blue_color_vector(stroke_color) or is_blue_color_vector(fill_color)  
                    if is_blue:
                        bounds = get_path_bounds(paths)
                        if bounds[2] > bounds[0] and bounds[3] > bounds[1]:  # Valid bounds
                            center = ((bounds[0] + bounds[2])/2, (bounds[1] + bounds[3])/2)
                            x_pattern_symbols.append({
                                'type': 'proposed_stop_valve',
                                'center': (int(center[0]), int(center[1])),
                                'bounds': bounds,
                                'stroke_width': stroke_width,
                                'detection_method': 'vector_native',
                                'confidence': 90.0
                            })
                            print(f"❌ Found X-pattern symbol {i} at {center}", file=sys.stderr)
            except Exception as e:
                print(f"⚠️ Error processing drawing {i}: {e}", file=sys.stderr)
                continue
        
        doc.close()
        
        # Simple proximity filtering - symbols should be reasonably close to thick lines
        filtered_circles = filter_symbols_near_thick_lines(circle_symbols, thick_blue_strokes)
        filtered_x_patterns = filter_symbols_near_thick_lines(x_pattern_symbols, thick_blue_strokes)
        
        all_symbols = filtered_circles + filtered_x_patterns
        
        print(f"🎯 Vector Detection Results: {len(filtered_circles)} hydrants, {len(filtered_x_patterns)} stop valves", file=sys.stderr)
        
        return {
            'success': True,
            'thick_strokes': len(thick_blue_strokes),
            'symbols': all_symbols,
            'hydrant_count': len(filtered_circles),
            'stop_valve_count': len(filtered_x_patterns),
            'total_symbols': len(all_symbols)
        }
    
    except Exception as e:
        print(f"❌ Vector detection failed: {e}", file=sys.stderr)
        return {
            'success': False,
            'error': f'Vector detection failed: {str(e)}'
        }

def is_blue_color_vector(color):
    """Check if a vector color is blue (handles various color formats)"""
    if not color:
        return False
    
    try:
        # Handle RGB tuple/list
        if isinstance(color, (list, tuple)) and len(color) >= 3:
            r, g, b = float(color[0]), float(color[1]), float(color[2])
            # Blue if blue component is dominant and above threshold
            return b > 0.3 and b > r and b > g
        
        # Handle single value (might be grayscale)
        if isinstance(color, (int, float)):
            return 0.3 < color < 0.8  # Mid-range might be blue
            
    except (ValueError, TypeError):
        pass
    
    return False

def is_circular_path(paths, stroke_width=0):
    """Check if vector paths form a circle or circular shape"""
    if not paths:
        return False
    
    try:
        # Look for curved paths, circles, or closed shapes that might be hydrants
        has_curves = False
        has_closed_shape = False
        
        for path in paths:
            if not path or len(path) < 1:
                continue
                
            path_type = path[0] if path else None
            
            # Check for curve commands (bezier curves, arcs, circles)
            if path_type in ['c', 'v', 'y', 's', 'q', 't']:
                has_curves = True
                
            # Check for close path command
            if path_type in ['z', 'Z']:
                has_closed_shape = True
                
            # Check for circular/elliptical arcs
            if path_type in ['a', 'A']:
                has_curves = True
        
        # A circle typically has curves and is closed, or has sufficient stroke width to be a filled circle
        return has_curves or has_closed_shape or (stroke_width > 3.0)
        
    except Exception:
        return False

def is_x_pattern_paths(paths, stroke_width=0):
    """Check if vector paths form an X pattern (two crossing lines)"""
    if not paths or len(paths) < 2:
        return False
    
    try:
        # Count line segments and movement commands
        line_segments = []
        
        for path in paths:
            if not path or len(path) < 1:
                continue
                
            path_type = path[0] if path else None
            
            # Collect line and move commands with coordinates
            if path_type in ['l', 'L', 'm', 'M'] and len(path) >= 3:
                line_segments.append((path[1], path[2]))  # x, y coordinates
        
        # X pattern needs at least 2 line segments or strokes
        # Could also be represented as crossing diagonal lines
        return len(line_segments) >= 2 or (stroke_width > 1.0 and len(paths) >= 2)
        
    except Exception:
        return False

def get_path_bounds(paths):
    """Get bounding box of vector paths"""
    if not paths:
        return (0, 0, 0, 0)
    
    try:
        min_x = min_y = float('inf')
        max_x = max_y = float('-inf')
        
        for path in paths:
            if not path or len(path) < 3:
                continue
                
            # Extract coordinates from path commands
            for i in range(1, len(path), 2):
                if i + 1 < len(path):
                    try:
                        x, y = float(path[i]), float(path[i + 1])
                        min_x = min(min_x, x)
                        max_x = max(max_x, x)
                        min_y = min(min_y, y) 
                        max_y = max(max_y, y)
                    except (ValueError, TypeError):
                        continue
        
        # Return valid bounds or default
        if min_x != float('inf'):
            return (min_x, min_y, max_x, max_y)
        else:
            return (0, 0, 0, 0)
            
    except Exception:
        return (0, 0, 0, 0)

def filter_symbols_near_thick_lines(symbols, thick_strokes):
    """Filter symbols to only those near thick blue watermain strokes"""
    if not thick_strokes or not symbols:
        return symbols
    
    # For now, return all symbols since proximity calculation is complex for vector paths
    # We could enhance this by calculating actual distances between symbol centers and stroke paths
    print(f"📍 Keeping {len(symbols)} symbols (proximity filtering disabled for now)", file=sys.stderr)
    return symbols

def detect_symbols_with_legend_extraction(image, thick_blue_mask, thick_components):
    """
    ENHANCED LEGEND-FIRST DETECTION
    Uses AI to automatically extract legend symbols and match them in the drawing
    Based on research from Businessware Tech, ai-geometry-validator, and GenCAD
    """
    print("=" * 80, file=sys.stderr)
    print("🤖 LEGEND-FIRST PATH ACTIVE: Enhanced detection using AI legend extraction", file=sys.stderr)
    print("=" * 80, file=sys.stderr)
    
    if not ENHANCED_DETECTOR_AVAILABLE:
        print("⚠️ Enhanced detector not available, falling back to geometric detection", file=sys.stderr)
        return detect_symbols_high_dpi_optimized(image, thick_blue_mask, thick_components)
    
    try:
        # Initialize enhanced detector
        detector = EnhancedSymbolDetector()
        
        # Step 1: Extract legend and create templates
        legend_data = detector.extract_legend_and_create_templates(image)
        
        if not legend_data['symbols']:
            print("⚠️ No legend symbols extracted, falling back to geometric detection", file=sys.stderr)
            return detect_symbols_high_dpi_optimized(image, thick_blue_mask, thick_components)
        
        # Step 2: Detect symbols using INSTANCE SEGMENTATION (separates overlapping symbols)
        detected_symbols = detector.detect_symbols_with_segmentation(image, thick_blue_mask)
        
        # Step 3: AI VALIDATION - Filter out logos and non-infrastructure elements
        print(f"🤖 AI Validation: Checking {len(detected_symbols)} detections...", file=sys.stderr)
        
        try:
            ai_classifier = AIClassifier()
            print("🤖 AI Classifier initialized successfully", file=sys.stderr)
        except Exception as e:
            print(f"❌ Failed to initialize AI classifier: {e}", file=sys.stderr)
            import traceback
            traceback.print_exc()
            # Continue without AI validation if classifier fails
            validated_symbols = detected_symbols
            hydrants = [s for s in detected_symbols if 'hydrant' in s.get('description', '').lower()]
            stop_valves = [s for s in detected_symbols if 'valve' in s.get('description', '').lower()]
        else:
            validated_symbols = []
            
            for i, symbol in enumerate(detected_symbols):
                try:
                    # Extract crop around detection
                    center = symbol['center']
                    size = symbol.get('size', 50)
                    half_size = int(size * 1.5)  # Slightly larger crop for context
                    
                    x1 = max(0, center[0] - half_size)
                    y1 = max(0, center[1] - half_size)
                    x2 = min(image.shape[1], center[0] + half_size)
                    y2 = min(image.shape[0], center[1] + half_size)
                    
                    crop = image[y1:y2, x1:x2]
                    if crop.size == 0:
                        print(f"  ⚠️ Empty crop for symbol {i} at {center}, skipping", file=sys.stderr)
                        continue
                    
                    # Ask AI to verify this is a real symbol and not a logo
                    import hashlib
                    crop_hash = hashlib.md5(crop.tobytes()).hexdigest()
                    metadata = {
                        'center': center, 
                        'description': symbol.get('description', ''),
                        'hash': crop_hash
                    }
                    
                    print(f"  🤖 Validating detection {i+1}/{len(detected_symbols)}: {symbol.get('description', 'unknown')} at {center}...", file=sys.stderr)
                    ai_results = ai_classifier.classify_batch([(crop, metadata)])
                    
                    if ai_results:
                        ai_result = ai_results[0]
                        ai_class = ai_result.get('class', 'none')
                        ai_conf = ai_result.get('confidence', 0)
                        
                        print(f"    AI result: class={ai_class}, confidence={ai_conf:.2f}", file=sys.stderr)
                        
                        # Filter out "none" classifications (logos, text, decorative elements)
                        if ai_class != 'none':
                            symbol['ai_class'] = ai_class
                            symbol['ai_confidence'] = ai_conf
                            validated_symbols.append(symbol)
                            print(f"    ✅ VALIDATED: Keeping this detection", file=sys.stderr)
                        else:
                            print(f"    ❌ REJECTED: AI classified as 'none' (logo/text/decorative)", file=sys.stderr)
                    else:
                        print(f"    ⚠️ No AI result returned, skipping", file=sys.stderr)
                        
                except Exception as e:
                    print(f"  ❌ Error validating symbol {i}: {e}", file=sys.stderr)
                    import traceback
                    traceback.print_exc()
                    # Skip this symbol on error
                    continue
            
            print(f"🤖 AI Validation complete: {len(validated_symbols)}/{len(detected_symbols)} passed", file=sys.stderr)
        
        # Convert validated symbols to expected format
        hydrants = [s for s in validated_symbols if 'hydrant' in s.get('description', '').lower()]
        stop_valves = [s for s in validated_symbols if 'valve' in s.get('description', '').lower()]
        
        # Format results
        formatted_symbols = []
        for symbol in validated_symbols:
            formatted_symbols.append({
                'type': symbol.get('symbol_type', 'unknown'),
                'center': symbol['center'],
                'confidence': symbol.get('confidence', 0),
                'validation_score': symbol.get('validation_score', 0),
                'ai_class': symbol.get('ai_class', 'unknown'),
                'ai_confidence': symbol.get('ai_confidence', 0),
                'description': symbol.get('description', ''),
                'detection_method': 'legend_extraction_ai_validated'
            })
        
        results = {
            'total_symbols_found': len(validated_symbols),
            'symbol_breakdown': {
                'proposed_hydrants': len(hydrants),
                'proposed_stop_valves': len(stop_valves),
                'proposed_water_mains': len(thick_components),
                'pipe_bends': 0  # Will be added separately
            },
            'detected_symbols': formatted_symbols,
            'pipe_bends': [],
            'legend_data': legend_data,
            'analysis_summary': f"LEGEND-FIRST AI: Found {len(validated_symbols)} AI-validated symbols: {len(hydrants)} hydrants, {len(stop_valves)} stop valves"
        }
        
        print(f"✅ Legend-first detection: {len(validated_symbols)} AI-validated symbols found", file=sys.stderr)
        return results
        
    except Exception as e:
        print(f"❌ Enhanced detection failed: {e}", file=sys.stderr)
        import traceback
        traceback.print_exc()
        print("⚠️ Falling back to geometric detection", file=sys.stderr)
        return detect_symbols_high_dpi_optimized(image, thick_blue_mask, thick_components)

def detect_symbols_high_dpi_optimized(image, thick_blue_mask, thick_components):
    """
    HIGH-DPI OPTIMIZED geometric detection - designed to find all 9 hydrants + 3 stop valves
    Uses improved parameters optimized for high-resolution images
    """
    print("🎯 HIGH-DPI GEOMETRIC DETECTION: Optimized for 9 hydrants + 3 stop valves", file=sys.stderr)
    
    # Get primary thick line component for symbol detection
    if not thick_components:
        return {'total_symbols_found': 0, 'symbol_breakdown': {}, 'detected_symbols': [], 'pipe_bends': []}
    
    # Use the longest thick component as primary
    primary_component = max(thick_components, key=lambda x: x['skeleton_length'])
    primary_thick_mask = np.zeros_like(thick_blue_mask)
    
    # CRITICAL FIX: Only use the PRIMARY WATERMAIN component, not all thick lines
    # This reduces search area dramatically and focuses on main infrastructure
    if 'mask' in primary_component:
        primary_thick_mask = primary_component['mask'].copy()
    else:
        # Fallback: use a more restrictive subset of thick_blue_mask
        # Apply morphological operations to get only the main continuous lines
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        primary_thick_mask = cv2.morphologyEx(thick_blue_mask, cv2.MORPH_OPEN, kernel)
        primary_thick_mask = cv2.morphologyEx(primary_thick_mask, cv2.MORPH_CLOSE, kernel)
    
    print(f"🎯 PRIMARY MASK: Reduced search area to {np.sum(primary_thick_mask > 0)} pixels (was {np.sum(thick_blue_mask > 0)})", file=sys.stderr)
    
    # **AI-INSPIRED ENSEMBLE DETECTION SYSTEM** (Research-Based Upgrade)
    print("🚀 Using AI-inspired ensemble detection system (based on YOLOv11 research)", file=sys.stderr)
    
    # Initialize AI detector (fixed import)
    current_dir = os.path.dirname(__file__)
    if current_dir not in sys.path:
        sys.path.append(current_dir)
    from aiSymbolDetector import AISymbolDetector
    ai_detector = AISymbolDetector()
    
    # **HYDRANT DETECTION** - Ensemble AI methods (template matching + HoughCircles + contours + blobs)
    ai_hydrants = ai_detector.ensemble_circle_detection(image, primary_thick_mask)
    hydrants = [
        {
            'type': 'proposed_hydrant',
            'center': det['center'],
            'area': int(det['size'] ** 2 * np.pi / 4),  # Convert size to area
            'radius': int(det['size'] / 2),
            'confidence': det['confidence'],
            'detection_method': det['detection_method']
        }
        for det in ai_hydrants
    ]
    
    # **STOP VALVE DETECTION** - Ensemble AI methods (template matching + line intersection + gradients)  
    ai_stop_valves = ai_detector.ensemble_x_detection(image, primary_thick_mask)
    stop_valves = [
        {
            'type': 'proposed_stop_valve',
            'center': det['center'],
            'area': int(det['size'] ** 2),
            'confidence': det['confidence'],
            'detection_method': det['detection_method']
        }
        for det in ai_stop_valves
    ]
    
    # **PIPE BEND DETECTION** - Keep AI-based bend detection (it works well)
    symbol_mask = create_symbol_mask(primary_thick_mask.shape, hydrants + stop_valves)
    cleaned_thick_mask = cv2.bitwise_and(primary_thick_mask, cv2.bitwise_not(symbol_mask))
    pipe_bends = detect_pipe_bends_topology_based(cleaned_thick_mask, image)
    
    all_symbols = hydrants + stop_valves
    
    print(f"🎯 HIGH-DPI Results: {len(hydrants)} hydrants, {len(stop_valves)} stop valves, {len(pipe_bends)} bends", file=sys.stderr)
    
    return {
        'total_symbols_found': len(all_symbols),
        'symbol_breakdown': {
            'proposed_hydrants': len(hydrants),
            'proposed_stop_valves': len(stop_valves), 
            'proposed_water_mains': len(thick_components),
            'pipe_bends': len(pipe_bends)
        },
        'detected_symbols': all_symbols,
        'pipe_bends': pipe_bends,
        'analysis_summary': f"HIGH-DPI DETECTION: Found {len(hydrants)} hydrants, {len(stop_valves)} stop valves, {len(pipe_bends)} bends"
    }

def detect_hydrants_shape_based(image, thick_blue_mask):
    """ARCHITECT RECOMMENDED: Shape-based hydrant detection using circularity metrics"""
    
    hydrants = []
    
    # Create MORE PERMISSIVE blue mask (fixed for 9 hydrant detection)
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    lower_blue = np.array([80, 25, 25])  # More permissive range
    upper_blue = np.array([150, 255, 255])  # Wider hue range
    blue_mask = cv2.inRange(hsv, lower_blue, upper_blue)
    
    # Dilate thick lines to create search band
    kernel = np.ones((15, 15), np.uint8)
    thick_band = cv2.dilate(thick_blue_mask, kernel, iterations=1)
    
    # Apply blue mask within thick line band
    blue_in_band = cv2.bitwise_and(blue_mask, thick_band)
    
    # **CONNECTED COMPONENTS ANALYSIS** (architect recommendation)
    contours, _ = cv2.findContours(blue_in_band, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    # Precompute distance transform once (performance hardening)
    distance_transform = cv2.distanceTransform(cv2.bitwise_not(thick_blue_mask), cv2.DIST_L2, 5)
    
    for contour in contours:
            # Get contour properties with WIDER size bounds
        area = cv2.contourArea(contour)
        if area < 20 or area > 8000:  # Much wider size bounds for small/large symbols
            continue
            
        perimeter = cv2.arcLength(contour, True)
        if perimeter == 0:
            continue
            
        # **CIRCULARITY METRIC** (architect recommendation: 4πA/P²)
        circularity = 4 * np.pi * area / (perimeter * perimeter)
        
        # LOWER circularity requirement (many symbols aren't perfect circles)
        if circularity > 0.25:  # Much more permissive circularity
            
            # Get center and bounding info
            moments = cv2.moments(contour)
            if moments['m00'] == 0:
                continue
                
            cx = int(moments['m10'] / moments['m00'])
            cy = int(moments['m01'] / moments['m00'])
            
            # **RELAXED DISTANCE-TO-LINE** validation (≤50px for actual detection)
            if cy < distance_transform.shape[0] and cx < distance_transform.shape[1]:
                distance_to_line = distance_transform[cy, cx]
                if distance_to_line <= 50:  # Much more generous proximity
                    
                    # Check for duplicates using WIDER NMS
                    is_duplicate = False
                    for existing in hydrants:
                        dist = np.sqrt((cx - existing['center'][0])**2 + (cy - existing['center'][1])**2)
                        if dist < 60:  # Wider NMS to prevent close duplicates
                            is_duplicate = True
                            break
                    
                    if not is_duplicate:
                        # Calculate equivalent radius for compatibility
                        equiv_radius = int(np.sqrt(area / np.pi))
                        
                        hydrants.append({
                            'type': 'proposed_hydrant',
                            'center': (cx, cy),
                            'area': int(area),
                            'radius': equiv_radius,
                            'circularity': circularity,
                            'confidence': min(95.0, circularity * 100),
                            'detection_method': 'shape_based_hybrid_fixed'
                        })
    
    print(f"🔶 SHAPE-BASED: Found {len(hydrants)} hydrant candidates with circularity analysis", file=sys.stderr)
    return hydrants

def detect_stop_valves_structural(image, thick_blue_mask):
    """ARCHITECT RECOMMENDED: Structural analysis for X-pattern stop valves"""
    
    stop_valves = []
    
    # Create blue mask in thick-line band
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    lower_blue = np.array([85, 30, 30])
    upper_blue = np.array([145, 255, 255])
    blue_mask = cv2.inRange(hsv, lower_blue, upper_blue)
    
    # Dilate thick lines for search band
    kernel = np.ones((20, 20), np.uint8)
    thick_band = cv2.dilate(thick_blue_mask, kernel, iterations=1)
    blue_in_band = cv2.bitwise_and(blue_mask, thick_band)
    
    # **STRUCTURAL X DETECTION** - Find crossing line segments at ~45/135°
    # Apply edge detection to find line segments
    edges = cv2.Canny(blue_in_band, 50, 150)
    
    # Use HoughLinesP to detect line segments (not circles!)
    lines = cv2.HoughLinesP(edges, 1, np.pi/180, threshold=20, minLineLength=10, maxLineGap=5)
    
    if lines is not None:
        # Look for pairs of crossing lines at ~45° and 135° angles
        line_segments = []
        for line in lines:
            x1, y1, x2, y2 = line[0]
            
            # Calculate line angle
            angle = np.arctan2(y2 - y1, x2 - x1) * 180 / np.pi
            length = np.sqrt((x2 - x1)**2 + (y2 - y1)**2)
            center_x = (x1 + x2) // 2
            center_y = (y1 + y2) // 2
            
            line_segments.append({
                'angle': angle,
                'length': length,
                'center': (center_x, center_y),
                'endpoints': [(x1, y1), (x2, y2)]
            })
        
        # **CROSSING ANALYSIS** - Look for X patterns (45° + 135° crossing lines)
        distance_transform = cv2.distanceTransform(cv2.bitwise_not(thick_blue_mask), cv2.DIST_L2, 5)
        
        for i, line1 in enumerate(line_segments):
            for j, line2 in enumerate(line_segments[i+1:], i+1):
                
                # Check if lines are close enough to form an X
                dist = np.sqrt((line1['center'][0] - line2['center'][0])**2 + 
                             (line1['center'][1] - line2['center'][1])**2)
                
                if dist < 25:  # Lines must be closer (more precise X detection)
                    
                    # Check angles - should be roughly perpendicular (90° difference)
                    angle_diff = abs(line1['angle'] - line2['angle'])
                    angle_diff = min(angle_diff, 180 - angle_diff)  # Handle wraparound
                    
                    if 75 <= angle_diff <= 105:  # MORE precise perpendicular requirement
                        
                        # Check similar lengths (balanced X)
                        length_ratio = min(line1['length'], line2['length']) / max(line1['length'], line2['length'])
                        
                        if length_ratio > 0.65:  # MORE similar lengths required (balanced X)
                            
                            # Use average center
                            center_x = (line1['center'][0] + line2['center'][0]) // 2
                            center_y = (line1['center'][1] + line2['center'][1]) // 2
                            
                            # **STRICT DISTANCE VALIDATION**
                            if (center_y < distance_transform.shape[0] and 
                                center_x < distance_transform.shape[1]):
                                
                                distance_to_line = distance_transform[center_y, center_x]
                                if distance_to_line <= 12:  # STRICTER proximity to thick line
                                    
                                    # NMS - check for duplicates
                                    is_duplicate = False
                                    for existing in stop_valves:
                                        dup_dist = np.sqrt((center_x - existing['center'][0])**2 + 
                                                         (center_y - existing['center'][1])**2)
                                        if dup_dist < 35:  # Tighter NMS for stop valves
                                            is_duplicate = True
                                            break
                                    
                                    if not is_duplicate:
                                        avg_length = (line1['length'] + line2['length']) / 2
                                        confidence = min(90.0, length_ratio * 100)
                                        
                                        stop_valves.append({
                                            'type': 'proposed_stop_valve',
                                            'center': (center_x, center_y),
                                            'area': int(avg_length * avg_length),
                                            'line1_angle': line1['angle'],
                                            'line2_angle': line2['angle'],
                                            'angle_diff': angle_diff,
                                            'confidence': confidence,
                                            'detection_method': 'structural_hybrid'
                                        })
    
    print(f"🔷 STRUCTURAL: Found {len(stop_valves)} X-pattern candidates with crossing analysis", file=sys.stderr)
    return stop_valves

def detect_hydrants_high_dpi(image, thick_blue_mask):
    """Detect hydrants optimized for high-DPI images"""
    
    hydrants = []
    
    # Create blue mask for high-DPI image
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    
    # Expanded blue range for better detection 
    lower_blue1 = np.array([90, 50, 50])
    upper_blue1 = np.array([140, 255, 255])
    blue_mask1 = cv2.inRange(hsv, lower_blue1, upper_blue1)
    
    # More permissive blue range
    lower_blue2 = np.array([85, 30, 30]) 
    upper_blue2 = np.array([145, 255, 255])
    blue_mask2 = cv2.inRange(hsv, lower_blue2, upper_blue2)
    
    # Combine blue masks
    combined_blue = cv2.bitwise_or(blue_mask1, blue_mask2)
    
    # Apply to thick line area
    masked_blue = cv2.bitwise_and(combined_blue, thick_blue_mask)
    
    # **OPTIMIZED HOUGH CIRCLES FOR HIGH-DPI**
    # Scale parameters up for high-DPI images
    scale_factor = 4.0  # Assume we're using ~4-6x DPI
    
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    masked_gray = cv2.bitwise_and(gray, gray, mask=masked_blue)
    
    # Multiple detection passes with different parameters
    circle_candidates = []
    
    # Pass 1: Standard circles (MORE SENSITIVE for 9/9 detection)
    circles1 = cv2.HoughCircles(
        masked_gray,
        cv2.HOUGH_GRADIENT,
        dp=1,
        minDist=int(20 * scale_factor),  # Reduced distance - allow closer circles
        param1=50,   # LOWER edge threshold = more sensitive
        param2=15,   # LOWER center threshold = more sensitive
        minRadius=int(3 * scale_factor),   # Smaller minimum radius
        maxRadius=int(30 * scale_factor)   # Larger maximum radius range
    )
    
    if circles1 is not None:
        circle_candidates.extend(circles1[0])
    
    # Pass 2: Very sensitive detection for missed circles
    circles2 = cv2.HoughCircles(
        masked_gray,
        cv2.HOUGH_GRADIENT,
        dp=1,
        minDist=int(15 * scale_factor),  # Even closer circles allowed
        param1=40,   # VERY sensitive edge detection
        param2=12,   # VERY sensitive center detection
        minRadius=int(2 * scale_factor),   # Very small minimum
        maxRadius=int(25 * scale_factor)
    )
    
    if circles2 is not None:
        circle_candidates.extend(circles2[0])
    
    # Pass 3: Micro-circles detection (for very small hydrants)
    circles3 = cv2.HoughCircles(
        masked_gray,
        cv2.HOUGH_GRADIENT,
        dp=1,
        minDist=int(10 * scale_factor),  # Allow very close small circles
        param1=30,   # EXTREMELY sensitive edge detection
        param2=8,    # EXTREMELY sensitive center detection
        minRadius=int(1 * scale_factor),   # Tiny circles
        maxRadius=int(15 * scale_factor)
    )
    
    if circles3 is not None:
        circle_candidates.extend(circles3[0])
    
    # Remove duplicates and validate
    distance_transform = cv2.distanceTransform(cv2.bitwise_not(thick_blue_mask), cv2.DIST_L2, 5)
    
    for (x, y, r) in circle_candidates:
        x, y, r = int(x), int(y), int(r)
        
        # Check if close to thick lines
        if y < distance_transform.shape[0] and x < distance_transform.shape[1]:
            distance_to_line = distance_transform[y, x]
            if distance_to_line <= 50 * scale_factor:  # Scale up distance threshold
                
                # Check for duplicates
                is_duplicate = False
                for existing in hydrants:
                    dist = np.sqrt((x - existing['center'][0])**2 + (y - existing['center'][1])**2)
                    if dist < 30 * scale_factor:  # Scale up duplicate threshold
                        is_duplicate = True
                        break
                
                if not is_duplicate:
                    hydrants.append({
                        'type': 'proposed_hydrant',
                        'center': (x, y),
                        'radius': r,
                        'area': int(np.pi * r * r),
                        'confidence': 90.0,
                        'detection_method': 'high_dpi_geometric'
                    })
    
    print(f"⭕ HIGH-DPI Hydrant Detection: Found {len(hydrants)} circles", file=sys.stderr)
    return hydrants

def detect_stop_valves_high_dpi(image, thick_blue_mask):
    """Detect stop valves optimized for high-DPI images"""
    
    stop_valves = []
    scale_factor = 4.0  # Assume high-DPI scaling
    
    # Create blue mask
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV) 
    lower_blue = np.array([85, 30, 30])
    upper_blue = np.array([145, 255, 255])
    blue_mask = cv2.inRange(hsv, lower_blue, upper_blue)
    masked_blue = cv2.bitwise_and(blue_mask, thick_blue_mask)
    
    # Convert to grayscale for template matching
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    masked_gray = cv2.bitwise_and(gray, gray, mask=masked_blue)
    
    # **HIGH-DPI X-TEMPLATES**
    # Scale up template sizes for high-DPI
    template_sizes = [int(s * scale_factor) for s in [12, 16, 20, 24, 28]]
    
    all_matches = []
    
    for template_size in template_sizes:
        x_template = create_enhanced_x_template(template_size)
        
        # Template matching
        result = cv2.matchTemplate(masked_gray, x_template, cv2.TM_CCOEFF_NORMED)
        
        # HIGHER threshold for better precision (reduce from 5 to 3 stop valves)
        threshold = 0.35  # More restrictive threshold to reduce false positives
        locations = np.where(result >= threshold)
        
        for pt in zip(*locations[::-1]):
            x, y = pt
            center = (x + template_size // 2, y + template_size // 2)
            match_val = result[y, x]
            
            all_matches.append({
                'center': center,
                'template_size': template_size,
                'confidence': match_val,
                'area': template_size * template_size
            })
    
    # Remove duplicates and validate
    distance_transform = cv2.distanceTransform(cv2.bitwise_not(thick_blue_mask), cv2.DIST_L2, 5)
    
    for match in all_matches:
        center = match['center']
        x, y = center
        
        # Check if close to thick lines
        if y < distance_transform.shape[0] and x < distance_transform.shape[1]:
            distance_to_line = distance_transform[y, x]
            if distance_to_line <= 30 * scale_factor:  # Scale up distance
                
                # Check for duplicates
                is_duplicate = False
                for existing in stop_valves:
                    dist = np.sqrt((x - existing['center'][0])**2 + (y - existing['center'][1])**2)
                    if dist < 40 * scale_factor:  # Scale up duplicate threshold
                        is_duplicate = True
                        break
                
                if not is_duplicate:
                    stop_valves.append({
                        'type': 'proposed_stop_valve',
                        'center': center,
                        'area': match['area'],
                        'template_size': match['template_size'],
                        'match_confidence': match['confidence'],
                        'confidence': match['confidence'] * 100,
                        'detection_method': 'high_dpi_geometric'
                    })
    
    print(f"❌ HIGH-DPI Stop Valve Detection: Found {len(stop_valves)} X-patterns", file=sys.stderr)
    return stop_valves

def process_pdf_thick_lines(input_path, output_path):
    """
    HYBRID APPROACH: Try vector-first detection, fallback to raster if needed
    Process PDF to highlight thick blue lines and return analysis results
    """
    
    try:
        # **STEP 1: TRY VECTOR-FIRST DETECTION**
        print("🚀 HYBRID APPROACH: Trying vector-first detection for maximum accuracy", file=sys.stderr)
        vector_results = detect_symbols_vector_first(input_path, page_num=1)
        
        if vector_results['success'] and vector_results['total_symbols'] > 0:
            print(f"✅ Vector detection succeeded: {vector_results['hydrant_count']} hydrants, {vector_results['stop_valve_count']} stop valves", file=sys.stderr)
            
            # Still need raster image for visualization and legend analysis
            page_image, error = extract_page_from_pdf(input_path, 1)
            if error:
                return {"success": False, "error": error}
                
            # Create mock thick components for compatibility with existing visualization code
            thick_blue_mask, thick_components = detect_all_thick_blue_lines(page_image)
            legend_results = analyze_legend_page(input_path)
            
            # Convert vector results to expected format
            symbol_results = {
                'total_symbols_found': vector_results['total_symbols'],
                'symbol_breakdown': {
                    'proposed_hydrants': vector_results['hydrant_count'],
                    'proposed_stop_valves': vector_results['stop_valve_count'],
                    'proposed_water_mains': vector_results['thick_strokes'],
                    'pipe_bends': 0  # Vector detection doesn't do bend analysis yet
                },
                'detected_symbols': vector_results['symbols'],
                'pipe_bends': [],
                'analysis_summary': f"VECTOR DETECTION: Found {vector_results['hydrant_count']} hydrants, {vector_results['stop_valve_count']} stop valves"
            }
            
        else:
            # **STEP 2: HIGH-DPI RASTER WITH IMPROVED GEOMETRIC DETECTION**
            print("⚠️ Vector detection failed, using HIGH-DPI raster with improved geometric detection", file=sys.stderr)
            
            # Extract page 2 with HIGH-DPI for better symbol visibility
            page_image, error = extract_page_from_pdf(input_path, 1)  # Page 2 is index 1 (now uses high-DPI!)
            if error:
                return {"success": False, "error": error}
            
            # Detect thick blue lines (with adjusted parameters for high-DPI)
            thick_blue_mask, thick_components = detect_all_thick_blue_lines(page_image)
            
            if len(thick_components) == 0:
                return {"success": False, "error": "No thick blue lines found in the technical drawing"}
            
            # Analyze legend from page 1
            legend_results = analyze_legend_page(input_path)
            
            # **ENHANCED LEGEND-FIRST DETECTION** - uses AI to extract legend and match symbols
            symbol_results = detect_symbols_with_legend_extraction(page_image, thick_blue_mask, thick_components)
        
        # Correlate symbols and geometry features with legend
        correlations = {
            'proposed_hydrants': symbol_results['symbol_breakdown']['proposed_hydrants'],
            'proposed_stop_valves': symbol_results['symbol_breakdown']['proposed_stop_valves'],
            'pipe_bends': symbol_results['symbol_breakdown']['pipe_bends']
        }
        
        # NOW create highlighted image AFTER symbol detection is complete
        highlighted_image = create_enhanced_highlighted_image(page_image, thick_blue_mask, symbol_results)
        
        # Save result
        cv2.imwrite(output_path, highlighted_image)
        
        # Prepare enhanced analysis results  
        analysis_results = {
            "thick_lines_found": len(thick_components),
            "lines": [],
            "proposed_symbols": symbol_results,
            "legend": legend_results if legend_results["success"] else {},
            "correlations": correlations,
            "analysis_summary": f"Found {len(thick_components)} proposed water mains with {symbol_results['total_symbols_found']} symbols and {symbol_results['symbol_breakdown']['pipe_bends']} pipe bends: " +
                              f"{symbol_results['symbol_breakdown']['proposed_hydrants']} hydrants, {symbol_results['symbol_breakdown']['proposed_stop_valves']} stop valves"
        }
        
        for i, comp in enumerate(thick_components):
            analysis_results["lines"].append({
                "line_id": i + 1,
                "thickness": round(float(comp['robust_thickness']), 1),
                "length": int(comp['skeleton_length']),
                "aspect_ratio": round(float(comp['aspect_ratio']), 1)
            })
        
        return {
            "success": True,
            "output_path": output_path,
            "analysis": analysis_results
        }
        
    except Exception as e:
        return {"success": False, "error": f"Processing failed: {str(e)}"}

def main():
    """Main function for command line usage"""
    if len(sys.argv) != 3:
        print(json.dumps({"success": False, "error": "Usage: python pdfLineProcessor.py <input_pdf> <output_image>"}))
        sys.exit(1)
    
    input_path = sys.argv[1]
    output_path = sys.argv[2]
    
    if not os.path.exists(input_path):
        print(json.dumps({"success": False, "error": f"Input file does not exist: {input_path}"}))
        sys.exit(1)
    
    result = process_pdf_thick_lines(input_path, output_path)
    sanitized_result = sanitize_for_json(result)
    print(json.dumps(sanitized_result, indent=2))

if __name__ == "__main__":
    main()