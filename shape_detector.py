#!/usr/bin/env python3
"""
Shape detection along thick watermain lines
Detects and counts various symbols/fixtures connected to thick lines
"""

import cv2
import numpy as np
from scipy import ndimage
import json

def detect_shapes_on_thick_lines(image, thick_blue_mask):
    """
    Detect and count shapes/symbols connected to thick lines
    Returns dictionary with shape counts and details
    """
    
    # Convert to grayscale for shape detection
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    
    # Create region of interest around thick lines
    # Dilate thick line mask to capture nearby shapes
    kernel = np.ones((20, 20), np.uint8)  # Expand search area around thick lines
    search_region = cv2.dilate(thick_blue_mask, kernel, iterations=1)
    
    # Apply region mask to focus only on areas near thick lines
    masked_gray = cv2.bitwise_and(gray, gray, mask=search_region)
    
    # Edge detection for shape boundaries
    edges = cv2.Canny(masked_gray, 50, 150, apertureSize=3)
    
    # Remove the thick lines themselves from edge detection
    edges = cv2.bitwise_and(edges, cv2.bitwise_not(thick_blue_mask))
    
    # Find contours for shape detection
    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    shape_counts = {
        'circles': 0,
        'rectangles': 0, 
        'triangles': 0,
        'diamonds': 0,
        'crosses': 0,
        'other_shapes': 0
    }
    
    detected_shapes = []
    
    for contour in contours:
        area = cv2.contourArea(contour)
        
        # Filter out very small or very large shapes
        if area < 50 or area > 5000:
            continue
            
        # Get bounding box and basic properties
        x, y, w, h = cv2.boundingRect(contour)
        aspect_ratio = w / h if h > 0 else 0
        
        # Approximate contour to polygon
        epsilon = 0.02 * cv2.arcLength(contour, True)
        approx = cv2.approxPolyDP(contour, epsilon, True)
        vertices = len(approx)
        
        # Calculate circularity
        perimeter = cv2.arcLength(contour, True)
        circularity = 4 * np.pi * area / (perimeter * perimeter) if perimeter > 0 else 0
        
        # Classify shapes based on properties
        shape_type = classify_shape(vertices, circularity, aspect_ratio, area, contour)
        
        if shape_type in shape_counts:
            shape_counts[shape_type] += 1
        else:
            shape_counts['other_shapes'] += 1
            
        detected_shapes.append({
            'type': shape_type,
            'center': (int(x + w/2), int(y + h/2)),
            'area': int(area),
            'vertices': vertices,
            'circularity': round(circularity, 3),
            'aspect_ratio': round(aspect_ratio, 2)
        })
    
    return shape_counts, detected_shapes

def classify_shape(vertices, circularity, aspect_ratio, area, contour):
    """
    Classify shape based on geometric properties
    """
    
    # Circle detection (high circularity)
    if circularity > 0.7:
        return 'circles'
    
    # Triangle detection
    if vertices == 3:
        return 'triangles'
    
    # Rectangle/square detection
    if vertices == 4:
        if 0.8 <= aspect_ratio <= 1.2:
            return 'rectangles'  # Square
        elif aspect_ratio > 1.2 or aspect_ratio < 0.8:
            return 'rectangles'  # Rectangle
    
    # Diamond detection (rotated square with 4 vertices but different aspect ratio)
    if vertices == 4 and 0.7 <= circularity <= 0.9:
        return 'diamonds'
    
    # Cross detection (complex shape, multiple vertices, specific pattern)
    if vertices >= 8 and area > 200:
        # Check for cross-like pattern using moments or template matching
        if is_cross_shape(contour):
            return 'crosses'
    
    # Pentagon/hexagon and other polygons
    if 5 <= vertices <= 8:
        return 'other_shapes'
    
    return 'other_shapes'

def is_cross_shape(contour):
    """
    Detect cross/plus shapes using template matching or geometric analysis
    """
    # Create a simple cross template
    template_size = 40
    cross_template = np.zeros((template_size, template_size), dtype=np.uint8)
    
    # Draw cross pattern
    center = template_size // 2
    thickness = 8
    # Horizontal bar
    cv2.rectangle(cross_template, (5, center-thickness//2), (template_size-5, center+thickness//2), 255, -1)
    # Vertical bar  
    cv2.rectangle(cross_template, (center-thickness//2, 5), (center+thickness//2, template_size-5), 255, -1)
    
    # Get bounding box of contour
    x, y, w, h = cv2.boundingRect(contour)
    
    # Check if size is reasonable for a cross
    if w < 20 or h < 20 or w > 100 or h > 100:
        return False
    
    # Create mask from contour
    mask = np.zeros((h, w), dtype=np.uint8)
    contour_shifted = contour - [x, y]  # Shift to local coordinates
    cv2.fillPoly(mask, [contour_shifted], 255)
    
    # Resize template to match contour size
    resized_template = cv2.resize(cross_template, (w, h))
    
    # Template matching
    result = cv2.matchTemplate(mask, resized_template, cv2.TM_CCOEFF_NORMED)
    _, max_val, _, _ = cv2.minMaxLoc(result)
    
    # If similarity is high, it's likely a cross
    return max_val > 0.3

def draw_detected_shapes(image, detected_shapes):
    """
    Draw boxes and labels around detected shapes for visualization
    """
    result = image.copy()
    
    # Color scheme for different shapes
    shape_colors = {
        'circles': (255, 0, 255),      # Magenta
        'rectangles': (0, 255, 255),   # Cyan
        'triangles': (255, 255, 0),    # Yellow
        'diamonds': (128, 0, 128),     # Purple  
        'crosses': (255, 165, 0),      # Orange
        'other_shapes': (128, 128, 128) # Gray
    }
    
    for shape in detected_shapes:
        center = shape['center']
        color = shape_colors.get(shape['type'], (128, 128, 128))
        
        # Draw circle around detected shape
        cv2.circle(result, center, 15, color, 2)
        
        # Draw label
        label = f"{shape['type'][:4]}"
        cv2.putText(result, label, (center[0]-10, center[1]-20), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1)
    
    return result

def process_shapes_on_thick_lines(input_image, thick_blue_mask):
    """
    Main function to process and return shape analysis results
    """
    
    # Detect shapes
    shape_counts, detected_shapes = detect_shapes_on_thick_lines(input_image, thick_blue_mask)
    
    # Create visualization
    annotated_image = draw_detected_shapes(input_image, detected_shapes)
    
    # Prepare results
    total_shapes = sum(shape_counts.values())
    
    results = {
        'total_shapes_found': total_shapes,
        'shape_breakdown': shape_counts,
        'detailed_shapes': detected_shapes,
        'analysis_summary': f"Found {total_shapes} shapes along thick watermain lines: " +
                          ", ".join([f"{count} {shape_type}" for shape_type, count in shape_counts.items() if count > 0])
    }
    
    return results, annotated_image

if __name__ == "__main__":
    # Test with the thick line image
    import sys
    if len(sys.argv) != 4:
        print("Usage: python shape_detector.py <input_image> <thick_mask> <output_image>")
        sys.exit(1)
    
    input_path = sys.argv[1]
    mask_path = sys.argv[2] 
    output_path = sys.argv[3]
    
    # Load images
    input_image = cv2.imread(input_path)
    thick_mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
    
    if input_image is None or thick_mask is None:
        print("Error: Could not load input images")
        sys.exit(1)
    
    # Process shapes
    results, annotated_image = process_shapes_on_thick_lines(input_image, thick_mask)
    
    # Save annotated image
    cv2.imwrite(output_path, annotated_image)
    
    # Print results
    print(json.dumps(results, indent=2))