#!/usr/bin/env python3
"""
Automatic Legend Extraction using OpenAI Vision API
Dynamically extracts legend symbols from technical drawings
"""

import cv2
import numpy as np
import sys
import os
import base64
import json
from typing import List, Dict, Tuple, Optional
from openai import OpenAI

class LegendExtractor:
    """Extract and process legend symbols from technical drawings using AI"""
    
    def __init__(self):
        self.client = OpenAI(api_key=os.getenv('OPENAI_API_KEY'))
        self.model = os.getenv('OPENAI_VISION_MODEL', 'gpt-4o')
        self.timeout = 30
    
    def find_legend_region(self, image: np.ndarray) -> Optional[Tuple[int, int, int, int]]:
        """
        Use OpenAI Vision to locate the legend/key section in the drawing
        Returns: (x, y, w, h) bounding box of legend region, or None
        """
        print("🔍 Detecting legend region with AI...", file=sys.stderr)
        
        # Encode image
        _, buffer = cv2.imencode('.jpg', image, [cv2.IMWRITE_JPEG_QUALITY, 85])
        base64_image = base64.b64encode(buffer).decode('utf-8')
        
        try:
            response = self.client.chat.completions.create(
                model=self.model,
                timeout=self.timeout,
                messages=[
                    {
                        "role": "system",
                        "content": """You are a technical drawing analysis expert. Locate the LEGEND or KEY section that contains ENGINEERING SYMBOLS in this drawing.

The legend MUST contain:
- Engineering symbols (circles, X marks, lines, tees, elbows, valves, hydrants, etc.) with visual icons/graphics
- Descriptions next to each symbol (e.g., "PROPOSED HYDRANT", "STOP VALVE", "WATER MAIN")
- A title like "LEGEND", "KEY", "SYMBOLS", or "PROPOSED LEGEND"
- Usually in a table or box format with symbols and text aligned

DO NOT identify as a legend:
- Company logos or branding
- Title blocks with project information
- Text-only lists without graphical symbols
- Company names or contact information
- General notes or specifications
- Scale bars or north arrows

Respond with valid JSON:
{
  "found": true,
  "bbox": {"x": 100, "y": 200, "width": 300, "height": 400},
  "confidence": 0.95,
  "title": "PROPOSED LEGEND"
}

If no legend found, respond:
{
  "found": false,
  "confidence": 0.0
}"""
                    },
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "text",
                                "text": "Locate the legend section that contains engineering SYMBOLS (graphical icons like circles, valves, hydrants) with their descriptions. Ignore company logos and title blocks. Return the bounding box coordinates."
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
                max_tokens=500,
                temperature=0
            )
            
            content = response.choices[0].message.content
            result = json.loads(content)
            
            if result.get('found', False):
                bbox = result['bbox']
                print(f"✅ Legend found at ({bbox['x']}, {bbox['y']}) with size {bbox['width']}x{bbox['height']}", file=sys.stderr)
                return (bbox['x'], bbox['y'], bbox['width'], bbox['height'])
            else:
                print("❌ No legend region detected", file=sys.stderr)
                return None
                
        except Exception as e:
            print(f"❌ Error detecting legend region: {e}", file=sys.stderr)
            return None
    
    def extract_legend_symbols(self, image: np.ndarray, legend_bbox: Optional[Tuple[int, int, int, int]] = None) -> List[Dict]:
        """
        Extract individual symbols from the legend using AI
        Returns: List of symbol definitions with templates and descriptions
        """
        print("📖 Extracting symbols from legend...", file=sys.stderr)
        
        # If no bbox provided, try to find it
        if legend_bbox is None:
            legend_bbox = self.find_legend_region(image)
            if legend_bbox is None:
                print("⚠️  No legend found, using fallback detection", file=sys.stderr)
                return []
        
        # Crop legend region
        x, y, w, h = legend_bbox
        legend_crop = image[y:y+h, x:x+w]
        
        # Encode legend crop
        _, buffer = cv2.imencode('.jpg', legend_crop, [cv2.IMWRITE_JPEG_QUALITY, 90])
        base64_image = base64.b64encode(buffer).decode('utf-8')
        
        try:
            response = self.client.chat.completions.create(
                model=self.model,
                timeout=self.timeout,
                messages=[
                    {
                        "role": "system",
                        "content": """You are a technical drawing expert. Analyze this legend and extract ALL symbols with their descriptions.

For each symbol, identify:
- Symbol type (circle, X, line, tee, elbow, etc.)
- Description/label (e.g., "PROPOSED HYDRANT", "STOP VALVE")  
- Visual characteristics (filled/hollow, color, size)
- Bounding box within the legend (relative coordinates)

IMPORTANT: Respond with valid JSON object in this exact format:
{
  "symbols": [
    {
      "symbol_type": "circle",
      "description": "PROPOSED HYDRANT",
      "visual": {"filled": true, "color": "blue", "has_cross": false},
      "bbox": {"x": 10, "y": 20, "width": 30, "height": 30},
      "proposed": true
    },
    {
      "symbol_type": "x_pattern",
      "description": "PROPOSED STOP VALVE", 
      "visual": {"filled": false, "color": "blue", "pattern": "X"},
      "bbox": {"x": 10, "y": 60, "width": 30, "height": 30},
      "proposed": true
    }
  ]
}

Extract ALL symbols you can identify. Wrap the array in a "symbols" key."""
                    },
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "text",
                                "text": "Extract all symbols from this legend with their descriptions and visual characteristics."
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
                max_tokens=2000,
                temperature=0
            )
            
            content = response.choices[0].message.content
            if not content:
                print("❌ Empty response from OpenAI", file=sys.stderr)
                return []
            
            result = json.loads(content)
            
            # Extract symbols array from response - must be in "symbols" key
            if not isinstance(result, dict) or 'symbols' not in result:
                print(f"❌ Invalid JSON structure from OpenAI: {type(result)}", file=sys.stderr)
                return []
            
            symbols = result['symbols']
            if not isinstance(symbols, list):
                print(f"❌ Symbols is not a list: {type(symbols)}", file=sys.stderr)
                return []
            
            print(f"✅ Extracted {len(symbols)} symbols from legend", file=sys.stderr)
            
            # Process each symbol and create template
            processed_symbols = []
            for symbol_data in symbols:
                # Extract symbol image from legend
                bbox = symbol_data.get('bbox', {})
                sx, sy = bbox.get('x', 0), bbox.get('y', 0)
                sw, sh = bbox.get('width', 30), bbox.get('height', 30)
                
                # Crop symbol from legend
                symbol_crop = legend_crop[sy:sy+sh, sx:sx+sw]
                
                # Create template from symbol
                template = self._create_template_from_crop(symbol_crop)
                
                processed_symbols.append({
                    'type': symbol_data.get('symbol_type', 'unknown'),
                    'description': symbol_data.get('description', ''),
                    'visual': symbol_data.get('visual', {}),
                    'proposed': symbol_data.get('proposed', False),
                    'template': template,
                    'template_size': template.shape if template is not None else (0, 0)
                })
            
            return processed_symbols
            
        except Exception as e:
            print(f"❌ Error extracting legend symbols: {e}", file=sys.stderr)
            import traceback
            traceback.print_exc()
            return []
    
    def _create_template_from_crop(self, crop: np.ndarray) -> Optional[np.ndarray]:
        """Convert a legend symbol crop into a template for matching"""
        if crop is None or crop.size == 0:
            return None
        
        # Convert to grayscale
        if len(crop.shape) == 3:
            gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        else:
            gray = crop.copy()
        
        # Apply adaptive thresholding to create binary template
        binary = cv2.adaptiveThreshold(
            gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
            cv2.THRESH_BINARY_INV, 11, 2
        )
        
        # Clean up template
        kernel = np.ones((2,2), np.uint8)
        binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)
        binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)
        
        return binary
    
    def create_rotated_templates(self, base_template: np.ndarray, angles: List[int] = None) -> List[Dict]:
        """
        Create rotated versions of a template for rotation-invariant matching
        Based on Businessware's rotation handling approach
        """
        if angles is None:
            # Default rotation angles for comprehensive coverage
            angles = [0, 15, 30, 45, 60, 75, 90, 105, 120, 135, 150, 165]
        
        rotated_templates = []
        h, w = base_template.shape[:2]
        center = (w // 2, h // 2)
        
        for angle in angles:
            # Create rotation matrix
            rotation_matrix = cv2.getRotationMatrix2D(center, angle, 1.0)
            
            # Calculate new bounding box
            cos = np.abs(rotation_matrix[0, 0])
            sin = np.abs(rotation_matrix[0, 1])
            new_w = int((h * sin) + (w * cos))
            new_h = int((h * cos) + (w * sin))
            
            # Adjust rotation matrix to account for translation
            rotation_matrix[0, 2] += (new_w / 2) - center[0]
            rotation_matrix[1, 2] += (new_h / 2) - center[1]
            
            # Perform rotation
            rotated = cv2.warpAffine(base_template, rotation_matrix, (new_w, new_h),
                                    flags=cv2.INTER_LINEAR, borderValue=0)
            
            rotated_templates.append({
                'template': rotated,
                'angle': angle,
                'size': (new_w, new_h)
            })
        
        return rotated_templates
    
    def extract_all_legend_data(self, image: np.ndarray) -> Dict:
        """
        Complete legend extraction pipeline
        Returns all symbols with templates and metadata
        """
        print("🎯 Starting automatic legend extraction...", file=sys.stderr)
        
        # Step 1: Find legend region
        legend_bbox = self.find_legend_region(image)
        
        # Step 2: Extract symbols
        symbols = self.extract_legend_symbols(image, legend_bbox)
        
        # Step 3: Create rotation-invariant templates for each symbol
        for symbol in symbols:
            if symbol['template'] is not None:
                rotated_variants = self.create_rotated_templates(symbol['template'])
                symbol['rotated_templates'] = rotated_variants
        
        return {
            'legend_bbox': legend_bbox,
            'symbols': symbols,
            'total_symbols': len(symbols)
        }
