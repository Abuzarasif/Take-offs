#!/usr/bin/env python3
"""
PDF Line Highlighting Script
Extracts page 2 from PDF and highlights thick blue lines with light yellow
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
        
        # Load the specified page (0-indexed)
        page = doc.load_page(page_number)
        
        # Convert to high-resolution image
        matrix = pymupdf.Matrix(3.0, 3.0)  # 3x scale for high quality
        pix = page.get_pixmap(matrix=matrix)
        
        # Convert to numpy array for OpenCV
        img_data = pix.pil_tobytes(format="PNG")
        nparr = np.frombuffer(img_data, np.uint8)
        img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        
        doc.close()
        return img
        
    except Exception as e:
        print(f"Error extracting page: {e}")
        return None

def detect_thick_blue_lines(image):
    """Detect thick blue lines for highlighting"""
    
    # Convert BGR to HSV for better color detection
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    
    # Define range for blue color in HSV
    lower_blue = np.array([100, 50, 50])   # Lower bound of blue
    upper_blue = np.array([130, 255, 255]) # Upper bound of blue
    
    # Create mask for blue pixels
    blue_mask = cv2.inRange(hsv, lower_blue, upper_blue)
    
    # Find contours of blue regions
    contours, _ = cv2.findContours(blue_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    # Create mask for thick blue lines only
    thick_blue_mask = np.zeros_like(blue_mask)
    
    thickness_threshold = 8  # Pixels - lines thicker than this will be highlighted
    
    thick_contours = []
    for contour in contours:
        # Get bounding rectangle
        x, y, w, h = cv2.boundingRect(contour)
        
        # Calculate approximate thickness (minimum of width and height)
        thickness = min(w, h)
        
        # If thickness is above threshold, it's a thick line
        if thickness >= thickness_threshold:
            thick_contours.append(contour)
            cv2.drawContours(thick_blue_mask, [contour], -1, 255, -1)
            print(f"Found thick blue line to highlight: thickness = {thickness} pixels")
        else:
            print(f"Skipping thin blue line: thickness = {thickness} pixels")
    
    return thick_blue_mask, thick_contours

def highlight_thick_lines(original_image, thick_blue_mask):
    """Highlight thick blue lines with light yellow"""
    
    # Create a copy of the original image
    result = original_image.copy()
    
    # Define bright red color in BGR format
    bright_red = [0, 0, 255]  # Bright red in BGR (B, G, R)
    
    # Create a colored overlay for highlighting
    overlay = result.copy()
    
    # Apply bright red to thick blue line areas
    overlay[thick_blue_mask > 0] = bright_red
    
    # Blend the overlay with the original image (50% transparency)
    alpha = 0.5  # Transparency level
    result = cv2.addWeighted(result, 1 - alpha, overlay, alpha, 0)
    
    return result

def process_pdf_with_highlighting(pdf_path, output_path="highlighted_page2.png"):
    """Main function to process the PDF and highlight thick blue lines"""
    
    print(f"Processing PDF: {pdf_path}")
    
    # Extract page 2 (index 1, since 0-indexed)
    page_image = extract_page_from_pdf(pdf_path, 1)
    
    if page_image is None:
        print("Failed to extract page 2 from PDF")
        return False
    
    print(f"Successfully extracted page 2, image size: {page_image.shape}")
    
    # Save the original extracted page for reference
    cv2.imwrite("original_page2_ref.png", page_image)
    print("Saved original page 2 as 'original_page2_ref.png'")
    
    # Detect thick blue lines
    thick_blue_mask, thick_contours = detect_thick_blue_lines(page_image)
    
    if len(thick_contours) == 0:
        print("⚠️  No thick blue lines found to highlight")
        return False
    
    print(f"Found {len(thick_contours)} thick blue line regions to highlight")
    
    # Highlight thick blue lines with light yellow
    highlighted_image = highlight_thick_lines(page_image, thick_blue_mask)
    
    # Save the highlighted image
    cv2.imwrite(output_path, highlighted_image)
    print(f"Highlighted image saved as '{output_path}'")
    
    # Save debug mask
    cv2.imwrite("thick_lines_mask.png", thick_blue_mask)
    print("Debug mask saved: 'thick_lines_mask.png'")
    
    return True

if __name__ == "__main__":
    # Look for the PDF file in attached_assets
    pdf_file = None
    if os.path.exists("attached_assets"):
        for file in os.listdir("attached_assets"):
            if file.endswith(".pdf"):
                pdf_file = os.path.join("attached_assets", file)
                break
    
    if pdf_file:
        print(f"Found PDF file: {pdf_file}")
        success = process_pdf_with_highlighting(pdf_file)
        if success:
            print("\n✅ SUCCESS! Thick blue lines highlighted with light yellow.")
            print("Check the following output files:")
            print("- 'highlighted_page2.png' - Final result with thick lines highlighted")
            print("- 'original_page2_ref.png' - Original extracted page for comparison")
            print("- 'thick_lines_mask.png' - Debug mask showing what was highlighted")
        else:
            print("❌ Processing failed")
    else:
        print("❌ No PDF file found in attached_assets directory")