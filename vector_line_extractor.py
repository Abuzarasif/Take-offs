#!/usr/bin/env python3
"""
Vector-based line extraction - get actual stroke width and color from PDF vectors
"""

import pymupdf
import cv2
import numpy as np
import os

def extract_vector_lines_from_pdf(pdf_path, page_number=1):
    """Extract vector line data directly from PDF"""
    
    doc = pymupdf.open(pdf_path)
    if page_number >= len(doc):
        print(f"PDF only has {len(doc)} pages")
        doc.close()
        return None, []
    
    page = doc.load_page(page_number)
    
    # Get high-res image for rendering
    matrix = pymupdf.Matrix(3.0, 3.0)
    pix = page.get_pixmap(matrix=matrix)
    img_data = pix.pil_tobytes(format="PNG")
    nparr = np.frombuffer(img_data, np.uint8)
    original_image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    
    # Extract vector drawing data
    print("Extracting vector data from PDF...")
    drawings = page.get_drawings()
    
    blue_lines = []
    all_strokes = []
    
    for item in drawings:
        # Only process items with stroke (not fills)
        if item.get("stroke") is None:
            continue
            
        stroke_color = item.get("stroke")
        stroke_width = item.get("width", 0)
        
        if stroke_color and stroke_width > 0:
            # Convert RGB to HSV to detect blue
            r, g, b = stroke_color[:3] if len(stroke_color) >= 3 else (0, 0, 0)
            
            # Store all stroke info for analysis
            all_strokes.append({
                'color': (r, g, b),
                'width': stroke_width,
                'item': item
            })
            
            # Convert to 0-255 range and then to HSV
            rgb = np.uint8([[[int(r*255), int(g*255), int(b*255)]]])
            hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)[0][0]
            hue, sat, val = hsv
            
            # Check if it's blue (hue range 100-130, decent saturation)
            if 100 <= hue <= 130 and sat > 50 and val > 50:
                blue_lines.append({
                    'width': stroke_width,
                    'color': (r, g, b),
                    'hue': hue,
                    'item': item
                })
                print(f"Blue line found: width={stroke_width:.2f}, color=({r:.2f},{g:.2f},{b:.2f}), hue={hue}")
    
    doc.close()
    
    print(f"Total strokes found: {len(all_strokes)}")
    print(f"Blue strokes found: {len(blue_lines)}")
    
    return original_image, blue_lines, page

def filter_thick_blue_lines(blue_lines):
    """Filter to keep only the thickest blue lines using much stricter criteria"""
    
    if not blue_lines:
        return []
    
    # Get stroke widths
    widths = [line['width'] for line in blue_lines]
    widths.sort(reverse=True)
    
    print(f"All blue line widths: {widths}")
    
    # Be much more selective - only top 10% or minimum threshold
    if len(widths) >= 10:
        # Top 10% for large sets
        threshold_idx = max(1, len(widths) // 10)
        threshold = widths[threshold_idx - 1]
    elif len(widths) >= 5:
        # Top 20% for medium sets  
        threshold_idx = max(1, len(widths) // 5)
        threshold = widths[threshold_idx - 1]
    else:
        # Only the thickest for small sets
        threshold = max(widths) * 0.9 if widths else 1.0
    
    # Also enforce a minimum absolute threshold
    min_threshold = 1.5  # PDF points
    threshold = max(threshold, min_threshold)
    
    print(f"Using stroke width threshold: {threshold:.2f} points")
    
    thick_lines = []
    for line in blue_lines:
        width = line['width']
        if width >= threshold:
            thick_lines.append(line)
            print(f"✅ THICK BLUE LINE: width={width:.2f}")
        else:
            print(f"❌ THIN BLUE LINE: width={width:.2f}")
    
    return thick_lines

def highlight_thick_lines_precise(original_image, thick_lines, page):
    """Highlight only the thick blue lines with precise vector rendering"""
    
    if not thick_lines:
        print("No thick lines to highlight")
        return original_image
    
    result = original_image.copy()
    
    # Get the transformation matrix used for the original image
    matrix = pymupdf.Matrix(3.0, 3.0)
    
    for line in thick_lines:
        item = line['item']
        stroke_width = line['width']
        
        # Process each drawing item
        for path_item in item.get("items", []):
            if path_item[0] == "l":  # Line segment
                p1, p2 = path_item[1], path_item[2]
                
                # Transform PDF coordinates to image coordinates
                img_p1 = matrix * p1
                img_p2 = matrix * p2
                
                # Draw bright red highlight over the thick line
                cv2.line(result, 
                        (int(img_p1.x), int(img_p1.y)), 
                        (int(img_p2.x), int(img_p2.y)), 
                        (0, 0, 255),  # Bright red
                        max(4, int(stroke_width * 3)))  # Make it clearly visible
    
    return result

def process_pdf_with_vectors(pdf_path):
    """Main processing function using vector data"""
    
    print(f"Processing PDF with vector extraction: {pdf_path}")
    
    # Extract original image and vector line data
    original_image, blue_lines, page = extract_vector_lines_from_pdf(pdf_path, page_number=1)
    
    if original_image is None:
        print("Failed to extract page 2")
        return False
    
    print(f"Original image extracted from page 2, size: {original_image.shape}")
    
    # Save original for comparison  
    cv2.imwrite("original_page2_vector.png", original_image)
    print("Saved original as: original_page2_vector.png")
    
    if not blue_lines:
        print("No blue lines found in vector data")
        return False
    
    # Filter to only the thickest lines with strict criteria
    thick_lines = filter_thick_blue_lines(blue_lines)
    
    if not thick_lines:
        print("No thick blue lines found after filtering")
        return False
    
    print(f"\n🎯 SELECTED: {len(thick_lines)} thick blue lines out of {len(blue_lines)} total blue lines")
    
    # Create highlighting with precise vector positioning
    result = highlight_thick_lines_precise(original_image, thick_lines, page)
    
    # Save results
    cv2.imwrite("vector_thick_lines_only.png", result)
    
    print("\n✅ Vector-based processing complete!")
    print("Files created:")
    print("- original_page2_vector.png (original page 2)")  
    print("- vector_thick_lines_only.png (ONLY thick blue lines highlighted)")
    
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
        print(f"Found PDF file: {pdf_file}")
        success = process_pdf_with_vectors(pdf_file)
        if success:
            print("\n🎯 SUCCESS! Vector-based thick blue line detection complete.")
        else:
            print("❌ Processing failed")
    else:
        print("❌ No PDF file found")