#!/usr/bin/env python3
"""
Legend Analysis for Technical Drawing PDFs
Extracts page 1, analyzes legend symbols using OpenAI Vision, and correlates with detected shapes
"""

import cv2
import numpy as np
import pymupdf
import json
import sys
import os
from openai import OpenAI

def extract_legend_page(pdf_path):
    """Extract page 1 (legend page) from PDF"""
    try:
        doc = pymupdf.open(pdf_path)
        if len(doc) < 1:
            return None, "PDF has no pages"
        
        # Extract page 1 (index 0)
        page = doc.load_page(0)
        matrix = pymupdf.Matrix(2.0, 2.0)  # High resolution for better OCR
        pix = page.get_pixmap(matrix=matrix)
        
        # Convert to numpy array
        img_data = pix.pil_tobytes(format="PNG")
        nparr = np.frombuffer(img_data, np.uint8)
        legend_image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        
        doc.close()
        return legend_image, None
        
    except Exception as e:
        return None, f"Error extracting legend page: {str(e)}"

def analyze_legend_with_openai(legend_image_path):
    """Use OpenAI Vision to analyze legend symbols and their meanings"""
    
    try:
        client = OpenAI()
        
        # Encode image to base64
        import base64
        with open(legend_image_path, 'rb') as image_file:
            base64_image = base64.b64encode(image_file.read()).decode('utf-8')
        
        # Create prompt for legend analysis
        prompt = """Analyze this technical drawing legend/symbol page. Please identify and categorize all legend items you can see.

For each legend symbol, provide:
1. Symbol description (what it looks like)
2. Meaning/purpose (what it represents in the drawing)
3. Category (existing vs proposed, line type, fixture type, etc.)
4. Typical size/thickness if visible

Focus on:
- Watermain lines (existing vs proposed, different sizes)
- Fixtures and fittings (valves, hydrants, meters, etc.)
- Connection symbols
- Directional indicators
- Any color coding or line styles

Return the results as a structured list that can help correlate with detected shapes in the technical drawing."""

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
        
        # Try to extract structured information
        legend_items = parse_legend_analysis(legend_analysis)
        
        return {
            "success": True,
            "legend_analysis": legend_analysis,
            "legend_items": legend_items,
            "total_legend_items": len(legend_items)
        }
        
    except Exception as e:
        return {
            "success": False,
            "error": f"OpenAI Vision analysis failed: {str(e)}",
            "legend_analysis": "",
            "legend_items": [],
            "total_legend_items": 0
        }

def parse_legend_analysis(analysis_text):
    """Parse OpenAI analysis to extract structured legend items"""
    
    legend_items = []
    
    # Common watermain legend patterns to look for
    legend_patterns = [
        {"keywords": ["existing", "watermain", "water main"], "category": "existing_watermain"},
        {"keywords": ["proposed", "new", "watermain", "water main"], "category": "proposed_watermain"},
        {"keywords": ["valve", "gate valve", "stop valve"], "category": "valve"},
        {"keywords": ["hydrant", "fire hydrant"], "category": "hydrant"},
        {"keywords": ["meter", "water meter"], "category": "meter"},
        {"keywords": ["fitting", "connection", "joint"], "category": "fitting"},
        {"keywords": ["manhole", "access"], "category": "manhole"},
        {"keywords": ["tee", "elbow", "bend"], "category": "pipe_fitting"},
        {"keywords": ["reducer", "expansion"], "category": "size_change"}
    ]
    
    lines = analysis_text.lower().split('\n')
    
    for line in lines:
        line = line.strip()
        if not line or len(line) < 10:
            continue
            
        # Look for lines that describe legend items
        for pattern in legend_patterns:
            if any(keyword in line for keyword in pattern["keywords"]):
                
                # Extract size information if present
                size_info = extract_size_from_text(line)
                
                legend_items.append({
                    "description": line,
                    "category": pattern["category"],
                    "size": size_info,
                    "keywords": pattern["keywords"]
                })
                break
    
    return legend_items

def extract_size_from_text(text):
    """Extract size/dimension information from text"""
    import re
    
    # Look for common size patterns
    size_patterns = [
        r'(\d+)\s*mm',  # 150mm, 200 mm
        r'(\d+)\s*inch',  # 6 inch
        r'(\d+)\"',  # 6"
        r'(\d+)\s*cm'  # 15 cm
    ]
    
    for pattern in size_patterns:
        match = re.search(pattern, text.lower())
        if match:
            return match.group(1) + "mm"  # Normalize to mm
    
    return None

def correlate_shapes_with_legend(detected_shapes, legend_items):
    """Correlate detected shapes with legend definitions"""
    
    correlations = []
    
    # Create correlation matrix
    shape_legend_mapping = {
        "fittings": ["valve", "fitting", "pipe_fitting", "meter"],
        "rectangles": ["meter", "valve", "manhole"],
        "circles": ["hydrant", "valve", "manhole"],
        "triangles": ["fitting", "directional"],
        "other_shapes": ["fitting", "meter", "manhole"]
    }
    
    # Count how many detected shapes could match each legend category
    legend_matches = {}
    
    for legend_item in legend_items:
        category = legend_item["category"]
        legend_matches[category] = {
            "legend_item": legend_item,
            "possible_matches": 0,
            "shape_types": []
        }
        
        # Check which detected shape types could match this legend item
        for shape_type, shape_data in detected_shapes["shape_breakdown"].items():
            if shape_data > 0:  # Only consider shapes that were actually found
                
                # Check if this shape type could represent this legend category
                if category in shape_legend_mapping.get(shape_type, []) or \
                   any(keyword in shape_type for keyword in legend_item["keywords"]):
                    
                    legend_matches[category]["possible_matches"] += shape_data
                    legend_matches[category]["shape_types"].append({
                        "shape_type": shape_type,
                        "count": shape_data
                    })
    
    return legend_matches

def create_legend_highlighted_image(original_image, thick_blue_mask, detected_shapes, legend_correlations):
    """Create image with thick lines in red and legend-matched shapes circled"""
    
    # Start with thick line highlighting
    result = original_image.copy()
    
    # Highlight thick lines in red (existing functionality)
    bright_red = [0, 0, 255]
    overlay = result.copy()
    overlay[thick_blue_mask > 0] = bright_red
    alpha = 0.75
    result = cv2.addWeighted(result, 1 - alpha, overlay, alpha, 0)
    
    # Circle legend-correlated shapes
    legend_colors = {
        "valve": (255, 0, 255),        # Magenta
        "hydrant": (0, 255, 255),      # Cyan  
        "meter": (255, 255, 0),        # Yellow
        "fitting": (128, 0, 255),      # Purple
        "manhole": (255, 128, 0),      # Orange
        "pipe_fitting": (0, 255, 128), # Green
        "watermain": (255, 0, 128)     # Pink
    }
    
    # Draw circles around shapes that match legend items
    for shape in detected_shapes["detailed_shapes"]:
        center = tuple(shape["center"])
        
        # Determine if this shape matches any legend category
        shape_type = shape["type"]
        matched_legend = None
        
        for legend_cat, correlation in legend_correlations.items():
            if correlation["possible_matches"] > 0:
                for shape_match in correlation["shape_types"]:
                    if shape_match["shape_type"] == shape_type:
                        matched_legend = legend_cat
                        break
                if matched_legend:
                    break
        
        if matched_legend:
            # Get color for this legend category
            color = legend_colors.get(matched_legend.split('_')[0], (128, 128, 128))
            
            # Draw circle around the shape
            cv2.circle(result, center, 25, color, 3)
            
            # Add label
            label = matched_legend.replace('_', ' ')[:8]
            cv2.putText(result, label, (center[0]-20, center[1]-30), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
    
    return result

def process_pdf_with_legend_analysis(input_path, output_path):
    """Complete PDF processing with legend analysis and shape correlation"""
    
    try:
        # Extract legend page (page 1)
        legend_image, error = extract_legend_page(input_path)
        if error:
            return {"success": False, "error": error}
        
        # Save legend image temporarily for OpenAI analysis
        legend_temp_path = "/tmp/legend_page.png"
        cv2.imwrite(legend_temp_path, legend_image)
        
        # Analyze legend with OpenAI
        legend_results = analyze_legend_with_openai(legend_temp_path)
        
        # Clean up temp file
        if os.path.exists(legend_temp_path):
            os.remove(legend_temp_path)
        
        return {
            "success": True,
            "legend_analysis": legend_results
        }
        
    except Exception as e:
        return {"success": False, "error": f"Legend analysis failed: {str(e)}"}

if __name__ == "__main__":
    # Test with command line arguments
    if len(sys.argv) != 3:
        print("Usage: python legendAnalyzer.py <input_pdf> <output_image>")
        sys.exit(1)
    
    input_path = sys.argv[1]
    output_path = sys.argv[2]
    
    result = process_pdf_with_legend_analysis(input_path, output_path)
    print(json.dumps(result, indent=2))