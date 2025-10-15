#!/usr/bin/env python3
"""
Ultra-selective line detection - Only the thickest 5-10% of blue lines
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

def detect_blue_lines_ultra_selective(image):
    """Ultra-selective detection of only the thickest blue lines"""
    
    print("Starting ultra-selective blue line detection...")
    
    # Convert BGR to HSV for better color detection
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    
    # Define range for blue color in HSV - tight range
    lower_blue = np.array([100, 80, 80])   
    upper_blue = np.array([130, 255, 255]) 
    
    # Create mask for blue pixels
    blue_mask = cv2.inRange(hsv, lower_blue, upper_blue)
    
    # Remove noise with morphological operations
    kernel = np.ones((2,2), np.uint8)
    blue_mask = cv2.morphologyEx(blue_mask, cv2.MORPH_CLOSE, kernel)
    blue_mask = cv2.morphologyEx(blue_mask, cv2.MORPH_OPEN, kernel)
    
    # Find connected components
    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(blue_mask, connectivity=8)
    
    components = []
    
    for i in range(1, num_labels):  # Skip background (label 0)
        x, y, w, h, area = stats[i]
        
        # Skip very small components (likely noise)
        if area < 50:
            continue
            
        # Calculate actual thickness using distance transform
        component_mask = (labels == i).astype(np.uint8) * 255
        
        # Skeletonize to find centerline
        skeleton = cv2.ximgproc.thinning(component_mask)
        
        # Calculate distance transform
        dist_transform = cv2.distanceTransform(component_mask, cv2.DIST_L2, 5)
        
        # Get thickness along the skeleton
        skeleton_points = np.where(skeleton > 0)
        if len(skeleton_points[0]) > 0:
            thicknesses = dist_transform[skeleton_points]
            
            # Use robust thickness (median) instead of mean to resist fittings/nodes
            robust_thickness = np.median(thicknesses) * 2  # *2 because distance transform gives radius
            max_thickness = np.max(thicknesses) * 2
            
            # Calculate geometric properties
            aspect_ratio = max(w, h) / max(min(w, h), 1)
            bbox_length = max(w, h)
            skeleton_length = len(skeleton_points[0])  # More accurate line length
            
            # Pre-filter: Must be substantial line (not tiny symbol)
            min_length = max(500, 0.15 * max(image.shape))  # At least 500px or 15% of image  
            min_aspect_ratio = 3.0  # Must be somewhat elongated (not circular)
            min_thickness = 2.5  # Must be reasonably thick
            
            if (skeleton_length >= min_length and 
                aspect_ratio >= min_aspect_ratio and 
                robust_thickness >= min_thickness):
                
                components.append({
                    'label': i,
                    'area': area,
                    'bbox': (x, y, w, h),
                    'robust_thickness': robust_thickness,
                    'max_thickness': max_thickness,
                    'aspect_ratio': aspect_ratio,
                    'bbox_length': bbox_length,
                    'skeleton_length': skeleton_length
                })
                print(f"✅ WATERMAIN CANDIDATE: thickness={robust_thickness:.1f}px, length={skeleton_length}px, aspect={aspect_ratio:.1f}")
            else:
                print(f"❌ FILTERED OUT: thickness={robust_thickness:.1f}px, length={skeleton_length}px, aspect={aspect_ratio:.1f} (too short/thick/round)")
    
    print(f"Found {len(components)} blue line components")
    
    if not components:
        return np.zeros_like(blue_mask), []
    
    if not components:
        print("No components passed pre-filtering (all too short/round/thin)")
        return np.zeros_like(blue_mask), []
    
    # Calculate length-weighted composite score (prioritize long watermain lines)
    thicknesses = [c['robust_thickness'] for c in components]
    lengths = [c['skeleton_length'] for c in components]
    
    print(f"Watermain candidates: {len(components)}")
    for c in components:
        print(f"  - thickness={c['robust_thickness']:.1f}px, length={c['skeleton_length']}px")
    
    # Normalize scores
    p90_thickness = np.percentile(thicknesses, 90) if len(thicknesses) > 1 else max(thicknesses)
    p90_length = np.percentile(lengths, 90) if len(lengths) > 1 else max(lengths)
    
    # Compute composite score (length matters more than thickness for watermains)
    for comp in components:
        thickness_score = comp['robust_thickness'] / max(p90_thickness, 1.0)
        length_score = np.log1p(comp['skeleton_length']) / max(np.log1p(p90_length), 1.0)
        
        # Weight: length is more important (1.4) than thickness (0.6)
        comp['composite_score'] = (thickness_score ** 0.6) * (length_score ** 1.4)
        print(f"  Score: {comp['composite_score']:.2f} (T:{thickness_score:.2f} × L:{length_score:.2f})")
    
    # Sort by composite score (length-weighted)
    components.sort(key=lambda x: x['composite_score'], reverse=True)
    
    # Keep top 2-3 watermain lines
    keep_count = min(3, max(1, len(components)))
    print(f"Selecting top {keep_count} watermain lines by composite score")
    
    # Create mask with selected watermain lines
    thick_blue_mask = np.zeros_like(blue_mask)
    selected_components = components[:keep_count]
    
    for comp in selected_components:
        label_id = comp['label']
        thick_blue_mask[labels == label_id] = 255
        print(f"✅ SELECTED WATERMAIN LINE: thickness={comp['robust_thickness']:.1f}px, length={comp['skeleton_length']}px, score={comp['composite_score']:.2f}")
    
    # Show what we rejected
    for comp in components[keep_count:keep_count+3]:  # Show first 3 rejected
        print(f"❌ REJECTED: thickness={comp['robust_thickness']:.1f}px, length={comp['skeleton_length']}px, score={comp['composite_score']:.2f}")
    
    return thick_blue_mask, selected_components

def highlight_ultra_selective(original_image, thick_blue_mask):
    """Highlight with very visible red overlay"""
    
    result = original_image.copy()
    
    # Create bright red overlay
    bright_red = [0, 0, 255]  # Bright red in BGR
    overlay = result.copy()
    overlay[thick_blue_mask > 0] = bright_red
    
    # High opacity for clear visibility
    alpha = 0.8
    result = cv2.addWeighted(result, 1 - alpha, overlay, alpha, 0)
    
    return result

def process_pdf_ultra_selective(pdf_path, output_path="ultra_selective_thick_lines.png"):
    """Process PDF with ultra-selective thick line detection"""
    
    print(f"Processing PDF with ultra-selective detection: {pdf_path}")
    
    # Extract page 2
    page_image = extract_page_from_pdf(pdf_path, 1)
    
    if page_image is None:
        print("Failed to extract page 2 from PDF")
        return False
    
    print(f"Successfully extracted page 2, image size: {page_image.shape}")
    
    # Save original for comparison
    cv2.imwrite("original_page2_reference.png", page_image)
    print("Saved original page as 'original_page2_reference.png'")
    
    # Ultra-selective detection
    thick_blue_mask, selected_components = detect_blue_lines_ultra_selective(page_image)
    
    if len(selected_components) == 0:
        print("⚠️  No thick blue lines selected with ultra-selective criteria")
        return False
    
    print(f"\n🎯 ULTRA-SELECTIVE RESULT: {len(selected_components)} thick blue lines selected")
    
    # Highlight only the selected thick lines
    highlighted_image = highlight_ultra_selective(page_image, thick_blue_mask)
    
    # Save results
    cv2.imwrite(output_path, highlighted_image)
    cv2.imwrite("ultra_selective_mask.png", thick_blue_mask)
    
    print(f"✅ Ultra-selective highlighting complete!")
    print(f"- Result: '{output_path}'")
    print(f"- Original: 'original_page2_reference.png'")
    print(f"- Debug mask: 'ultra_selective_mask.png'")
    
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
        success = process_pdf_ultra_selective(pdf_file)
        if success:
            print("\n🎯 SUCCESS! Ultra-selective thick blue line detection complete.")
        else:
            print("❌ Processing failed")
    else:
        print("❌ No PDF file found")