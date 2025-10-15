#!/usr/bin/env python3
"""
Horizontal-only watermain line detection - Only select main horizontal spans
"""

import pymupdf
import cv2
import numpy as np
import os
from scipy import ndimage

def extract_page_from_pdf(pdf_path, page_number):
    """Extract a specific page from PDF as an image"""
    try:
        doc = pymupdf.open(pdf_path)
        if page_number >= len(doc):
            print(f"PDF only has {len(doc)} pages, cannot extract page {page_number + 1}")
            return None
        
        page = doc.load_page(page_number)
        matrix = pymupdf.Matrix(3.0, 3.0)  # High resolution
        pix = page.get_pixmap(matrix=matrix)
        
        img_data = pix.pil_tobytes(format="PNG")
        nparr = np.frombuffer(img_data, np.uint8)
        img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        
        doc.close()
        return img
        
    except Exception as e:
        print(f"Error extracting page: {e}")
        return None

def detect_horizontal_blue_lines_only(image):
    """Detect only horizontal blue watermain lines - exclude verticals and fittings"""
    
    print("Detecting only horizontal blue watermain lines...")
    
    # Convert BGR to HSV for better color detection
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    
    # Define range for blue color in HSV
    lower_blue = np.array([100, 80, 80])   
    upper_blue = np.array([130, 255, 255]) 
    
    # Create mask for blue pixels
    blue_mask = cv2.inRange(hsv, lower_blue, upper_blue)
    
    # Remove noise
    kernel = np.ones((2,2), np.uint8)
    blue_mask = cv2.morphologyEx(blue_mask, cv2.MORPH_CLOSE, kernel)
    blue_mask = cv2.morphologyEx(blue_mask, cv2.MORPH_OPEN, kernel)
    
    # Use Hough Line Transform to detect actual line segments
    lines = cv2.HoughLinesP(blue_mask, 1, np.pi/180, threshold=100, minLineLength=200, maxLineGap=30)
    
    if lines is None:
        print("No lines detected with Hough transform")
        return np.zeros_like(blue_mask), []
    
    horizontal_lines = []
    
    for line in lines:
        x1, y1, x2, y2 = line[0]
        
        # Calculate line properties
        length = np.sqrt((x2-x1)**2 + (y2-y1)**2)
        
        # Calculate angle (0° = horizontal, 90° = vertical)
        angle = np.abs(np.arctan2(y2-y1, x2-x1) * 180 / np.pi)
        
        # Only keep nearly horizontal lines (within 15 degrees of horizontal)
        if angle <= 15 or angle >= 165:  # Account for both directions
            # Check if line is thick enough by examining pixels around it
            thick_enough = check_line_thickness(blue_mask, x1, y1, x2, y2)
            
            if thick_enough and length >= 500:  # Must be substantial length
                horizontal_lines.append({
                    'points': (x1, y1, x2, y2),
                    'length': length,
                    'angle': angle
                })
                print(f"✅ HORIZONTAL WATERMAIN: length={length:.0f}px, angle={angle:.1f}°")
            else:
                print(f"❌ THIN/SHORT LINE: length={length:.0f}px, angle={angle:.1f}°")
        else:
            print(f"❌ NON-HORIZONTAL: length={length:.0f}px, angle={angle:.1f}°")
    
    # Merge nearby horizontal lines into single main watermain
    merged_lines = merge_horizontal_lines(horizontal_lines)
    
    # Create mask with merged horizontal watermain line
    horizontal_mask = np.zeros_like(blue_mask)
    
    for hline in merged_lines:
        x1, y1, x2, y2 = hline['points']
        # Draw single line representing the main watermain
        cv2.line(horizontal_mask, (x1, y1), (x2, y2), 255, thickness=6)
    
    return horizontal_mask, merged_lines

def merge_horizontal_lines(horizontal_lines, y_tolerance=20):
    """Merge nearby horizontal lines into single main watermain lines"""
    
    if not horizontal_lines:
        return []
    
    # Group lines by Y coordinate (within tolerance)
    groups = []
    
    for line in horizontal_lines:
        x1, y1, x2, y2 = line['points']
        avg_y = (y1 + y2) / 2
        
        # Find existing group or create new one
        added_to_group = False
        for group in groups:
            if abs(group['avg_y'] - avg_y) <= y_tolerance:
                group['lines'].append(line)
                added_to_group = True
                break
        
        if not added_to_group:
            groups.append({
                'avg_y': avg_y,
                'lines': [line]
            })
    
    # Merge each group into a single line
    merged = []
    
    for group in groups:
        if len(group['lines']) == 1:
            merged.append(group['lines'][0])
        else:
            # Merge multiple lines in this group
            all_x_coords = []
            all_y_coords = []
            
            for line in group['lines']:
                x1, y1, x2, y2 = line['points']
                all_x_coords.extend([x1, x2])
                all_y_coords.extend([y1, y2])
            
            # Create single line spanning the full width
            min_x = min(all_x_coords)
            max_x = max(all_x_coords)
            avg_y = int(np.mean(all_y_coords))
            
            total_length = sum(line['length'] for line in group['lines'])
            
            merged.append({
                'points': (min_x, avg_y, max_x, avg_y),
                'length': total_length,
                'angle': 0.0
            })
            
            print(f"✅ MERGED {len(group['lines'])} segments into single watermain: length={max_x-min_x:.0f}px")
    
    return merged

def check_line_thickness(mask, x1, y1, x2, y2, sample_points=10):
    """Check if a line has sufficient thickness by sampling perpendicular cross-sections"""
    
    if x1 == x2 and y1 == y2:
        return False
    
    # Sample points along the line
    thicknesses = []
    
    for i in range(sample_points):
        t = i / (sample_points - 1)
        px = int(x1 + t * (x2 - x1))
        py = int(y1 + t * (y2 - y1))
        
        # Get perpendicular direction
        dx = x2 - x1
        dy = y2 - y1
        length = np.sqrt(dx*dx + dy*dy)
        if length == 0:
            continue
            
        # Unit perpendicular vector
        perp_x = -dy / length
        perp_y = dx / length
        
        # Sample thickness along perpendicular
        thickness = 0
        for dist in range(1, 20):  # Check up to 20 pixels perpendicular
            # Check both sides
            for sign in [-1, 1]:
                check_x = int(px + sign * dist * perp_x)
                check_y = int(py + sign * dist * perp_y)
                
                if (0 <= check_x < mask.shape[1] and 0 <= check_y < mask.shape[0] and 
                    mask[check_y, check_x] > 0):
                    thickness = max(thickness, dist)
        
        if thickness > 0:
            thicknesses.append(thickness * 2)  # Full width
    
    if not thicknesses:
        return False
    
    avg_thickness = np.mean(thicknesses)
    return avg_thickness >= 3.0  # Must be at least 3 pixels thick

def highlight_horizontal_only(original_image, horizontal_mask):
    """Highlight only horizontal watermain lines with red"""
    
    result = original_image.copy()
    
    # Create bright red overlay  
    bright_red = [0, 0, 255]
    overlay = result.copy()
    overlay[horizontal_mask > 0] = bright_red
    
    # High opacity for clear visibility
    alpha = 0.7
    result = cv2.addWeighted(result, 1 - alpha, overlay, alpha, 0)
    
    return result

def process_pdf_horizontal_only(pdf_path, output_path="horizontal_watermain_only.png"):
    """Process PDF to highlight only horizontal watermain lines"""
    
    print(f"Processing PDF for horizontal watermain lines only: {pdf_path}")
    
    # Extract page 2
    page_image = extract_page_from_pdf(pdf_path, 1)
    
    if page_image is None:
        print("Failed to extract page 2 from PDF")
        return False
    
    print(f"Successfully extracted page 2, image size: {page_image.shape}")
    
    # Save original for comparison
    cv2.imwrite("original_page2_horizontal.png", page_image)
    print("Saved original page as 'original_page2_horizontal.png'")
    
    # Detect only horizontal blue watermain lines
    horizontal_mask, horizontal_lines = detect_horizontal_blue_lines_only(page_image)
    
    if len(horizontal_lines) == 0:
        print("⚠️  No horizontal watermain lines found")
        return False
    
    # Keep only the longest main watermain line
    if len(horizontal_lines) > 1:
        # Select the longest line as the main watermain
        longest_line = max(horizontal_lines, key=lambda x: x['length'])
        main_lines = [longest_line]
        
        # Recreate mask with only the main line
        horizontal_mask = np.zeros_like(horizontal_mask)
        x1, y1, x2, y2 = longest_line['points']
        cv2.line(horizontal_mask, (x1, y1), (x2, y2), 255, thickness=6)
        
        print(f"🎯 SELECTED MAIN WATERMAIN: length={longest_line['length']:.0f}px (longest of {len(horizontal_lines)} lines)")
    else:
        main_lines = horizontal_lines
        print(f"🎯 SINGLE WATERMAIN FOUND: length={horizontal_lines[0]['length']:.0f}px")

    print(f"\n🎯 FINAL RESULT: 1 main horizontal watermain line selected")
    
    # Highlight only the main horizontal watermain line
    highlighted_image = highlight_horizontal_only(page_image, horizontal_mask)
    
    # Save results
    cv2.imwrite(output_path, highlighted_image)
    cv2.imwrite("horizontal_mask_debug.png", horizontal_mask)
    
    print(f"✅ Horizontal watermain detection complete!")
    print(f"- Result: '{output_path}'")
    print(f"- Original: 'original_page2_horizontal.png'")
    print(f"- Debug mask: 'horizontal_mask_debug.png'")
    
    return True

if __name__ == "__main__":
    # Find PDF file
    pdf_file = None
    if os.path.exists("attached_assets"):
        for file in os.listdir("attached_assets"):
            if file.endswith(".pdf"):
                pdf_file = os.path.join("attached_assets", file)
                break
    
    if pdf_file:
        success = process_pdf_horizontal_only(pdf_file)
        if success:
            print("\n🎯 SUCCESS! Horizontal-only watermain detection complete.")
        else:
            print("❌ Processing failed")
    else:
        print("❌ No PDF file found")