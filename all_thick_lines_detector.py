#!/usr/bin/env python3
"""
All Thick Blue Lines Detector - Find thick lines of any orientation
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

def detect_all_thick_blue_lines(image):
    """Detect thick blue lines of any orientation using advanced morphology"""
    
    print("Detecting all thick blue lines (any orientation)...")
    
    # Convert BGR to HSV for better color detection
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    
    # Define range for blue color in HSV
    lower_blue = np.array([100, 80, 80])   
    upper_blue = np.array([130, 255, 255]) 
    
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
        if area < 100:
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
            max_thickness = np.percentile(thicknesses, 95) * 2  # 95th percentile to avoid extreme outliers
            
            # Calculate geometric properties
            aspect_ratio = max(w, h) / max(min(w, h), 1)
            skeleton_length = len(skeleton_points[0])
            
            # Calculate area-to-length ratio for better thick line detection
            area_to_length_ratio = area / max(skeleton_length, 1)
            
            # Classify as thick line with balanced criteria:
            # 1. Stricter thickness (robust thickness >= 4.8px)
            # 2. Substantial length (at least 200px skeleton length)  
            # 3. Somewhat elongated (aspect ratio >= 2.0 to exclude blobs)
            # 4. Reasonable area-to-length ratio (indicates genuine thickness)
            
            is_thick = (robust_thickness >= 4.8 and 
                       skeleton_length >= 200 and 
                       aspect_ratio >= 2.0 and
                       area_to_length_ratio >= 4.5)
            
            if is_thick:
                thick_components.append({
                    'label': i,
                    'area': area,
                    'robust_thickness': robust_thickness,
                    'max_thickness': max_thickness,
                    'skeleton_length': skeleton_length,
                    'aspect_ratio': aspect_ratio,
                    'bbox': (x, y, w, h)
                })
                print(f"✅ THICK BLUE LINE: thickness={robust_thickness:.1f}px, length={skeleton_length}px, aspect={aspect_ratio:.1f}, area/length={area_to_length_ratio:.1f}")
            else:
                print(f"❌ THIN/SMALL: thickness={robust_thickness:.1f}px, length={skeleton_length}px, aspect={aspect_ratio:.1f}, area/length={area_to_length_ratio:.1f}")
    
    # Create mask with all thick components
    thick_blue_mask = np.zeros_like(blue_mask)
    
    for comp in thick_components:
        label_id = comp['label']
        thick_blue_mask[labels == label_id] = 255
    
    print(f"\n🎯 FOUND {len(thick_components)} thick blue line components")
    
    return thick_blue_mask, thick_components

def highlight_all_thick_lines(original_image, thick_blue_mask):
    """Highlight all thick blue lines with red"""
    
    result = original_image.copy()
    
    # Create bright red overlay  
    bright_red = [0, 0, 255]
    overlay = result.copy()
    overlay[thick_blue_mask > 0] = bright_red
    
    # High opacity for clear visibility
    alpha = 0.75
    result = cv2.addWeighted(result, 1 - alpha, overlay, alpha, 0)
    
    return result

def process_pdf_all_thick_lines(pdf_path, output_path="all_thick_lines_highlighted.png"):
    """Process PDF to highlight all thick blue lines"""
    
    print(f"Processing PDF for all thick blue lines: {pdf_path}")
    
    # Extract page 2
    page_image = extract_page_from_pdf(pdf_path, 1)
    
    if page_image is None:
        print("Failed to extract page 2 from PDF")
        return False
    
    print(f"Successfully extracted page 2, image size: {page_image.shape}")
    
    # Save original for comparison
    cv2.imwrite("original_page2_all_thick.png", page_image)
    print("Saved original page as 'original_page2_all_thick.png'")
    
    # Detect all thick blue lines (any orientation)
    thick_blue_mask, thick_components = detect_all_thick_blue_lines(page_image)
    
    if len(thick_components) == 0:
        print("⚠️  No thick blue lines found")
        return False
    
    print(f"\n🎯 FINAL RESULT: {len(thick_components)} thick blue lines of all orientations selected")
    
    # Show summary of what was found
    for i, comp in enumerate(thick_components, 1):
        print(f"  {i}. thickness={comp['robust_thickness']:.1f}px, length={comp['skeleton_length']}px")
    
    # Highlight all thick lines
    highlighted_image = highlight_all_thick_lines(page_image, thick_blue_mask)
    
    # Save results
    cv2.imwrite(output_path, highlighted_image)
    cv2.imwrite("all_thick_mask_debug.png", thick_blue_mask)
    
    print(f"✅ All thick blue lines detection complete!")
    print(f"- Result: '{output_path}'")
    print(f"- Original: 'original_page2_all_thick.png'")
    print(f"- Debug mask: 'all_thick_mask_debug.png'")
    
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
        success = process_pdf_all_thick_lines(pdf_file)
        if success:
            print("\n🎯 SUCCESS! All thick blue lines detection complete.")
        else:
            print("❌ Processing failed")
    else:
        print("❌ No PDF file found")