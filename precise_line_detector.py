#!/usr/bin/env python3
"""
Precise Line Detection - Only detect truly thick blue lines
"""

import pymupdf
import cv2
import numpy as np
import os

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

def detect_only_thick_blue_lines(image):
    """Much more selective detection - only truly thick blue lines"""
    
    # Convert BGR to HSV for better color detection
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    
    # Define range for blue color in HSV - more precise
    lower_blue = np.array([105, 80, 80])   # Stricter blue detection
    upper_blue = np.array([125, 255, 255]) 
    
    # Create mask for blue pixels
    blue_mask = cv2.inRange(hsv, lower_blue, upper_blue)
    
    # Find contours of blue regions
    contours, _ = cv2.findContours(blue_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    # Create mask for only the thickest blue lines
    thick_blue_mask = np.zeros_like(blue_mask)
    
    # Much higher threshold - only the thickest lines
    thickness_threshold = 20  # Raised from 8 to 20 pixels
    
    thick_contours = []
    all_thicknesses = []
    
    # First pass - collect all thicknesses to understand distribution
    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour)
        thickness = min(w, h)
        all_thicknesses.append(thickness)
    
    if all_thicknesses:
        all_thicknesses.sort(reverse=True)
        print(f"All line thicknesses found: {all_thicknesses[:10]}...")  # Show top 10
        
        # Take only the top 10% thickest lines, or at minimum 20 pixels
        percentile_90 = np.percentile(all_thicknesses, 90) if len(all_thicknesses) > 5 else max(all_thicknesses)
        final_threshold = max(thickness_threshold, percentile_90)
        print(f"Using thickness threshold: {final_threshold} pixels")
    else:
        final_threshold = thickness_threshold
    
    # Second pass - only keep the thickest lines
    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour)
        thickness = min(w, h)
        
        # Only keep lines thicker than our strict threshold
        if thickness >= final_threshold:
            thick_contours.append(contour)
            cv2.drawContours(thick_blue_mask, [contour], -1, 255, -1)
            print(f"✅ THICK LINE: {thickness} pixels")
        else:
            print(f"❌ Skipping thin line: {thickness} pixels")
    
    return thick_blue_mask, thick_contours

def highlight_only_thick_lines(original_image, thick_blue_mask):
    """Highlight only the thickest blue lines with bright red"""
    
    result = original_image.copy()
    bright_red = [0, 0, 255]  # Bright red in BGR
    
    overlay = result.copy()
    overlay[thick_blue_mask > 0] = bright_red
    
    # More visible highlighting - 70% opacity
    alpha = 0.7
    result = cv2.addWeighted(result, 1 - alpha, overlay, alpha, 0)
    
    return result

def process_pdf_selective(pdf_path, output_path="only_thick_lines.png"):
    """Process PDF with much more selective line detection"""
    
    print(f"Processing PDF with selective thick line detection: {pdf_path}")
    
    # Extract page 2
    page_image = extract_page_from_pdf(pdf_path, 1)
    
    if page_image is None:
        print("Failed to extract page 2 from PDF")
        return False
    
    print(f"Successfully extracted page 2, image size: {page_image.shape}")
    
    # Save original for comparison
    cv2.imwrite("original_for_comparison.png", page_image)
    print("Saved original page as 'original_for_comparison.png'")
    
    # Detect only the thickest blue lines
    thick_blue_mask, thick_contours = detect_only_thick_blue_lines(page_image)
    
    if len(thick_contours) == 0:
        print("⚠️  No truly thick blue lines found")
        return False
    
    print(f"\n🎯 Found {len(thick_contours)} TRULY THICK blue line regions")
    
    # Highlight only the thickest lines
    highlighted_image = highlight_only_thick_lines(page_image, thick_blue_mask)
    
    # Save results
    cv2.imwrite(output_path, highlighted_image)
    cv2.imwrite("only_thick_mask.png", thick_blue_mask)
    
    print(f"✅ Selective highlighting complete!")
    print(f"- Result: '{output_path}'")
    print(f"- Original: 'original_for_comparison.png'")
    print(f"- Debug mask: 'only_thick_mask.png'")
    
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
        success = process_pdf_selective(pdf_file)
        if success:
            print("\n🎯 SUCCESS! Only the thickest blue lines are now highlighted.")
        else:
            print("❌ Processing failed")
    else:
        print("❌ No PDF file found")