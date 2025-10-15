import OpenAI from "openai";
import { readFileSync } from "fs";
import { File } from "@google-cloud/storage";

// the newest OpenAI model is "gpt-5" which was released August 7, 2025. do not change this unless explicitly requested by the user
const openai = new OpenAI({ 
  apiKey: process.env.OPENAI_API_KEY || process.env.OPENAI_API_KEY_ENV_VAR || "default_key"
});

export interface LegendItem {
  text: string;
  type: "existing" | "proposed";
  description: string;
  visualCharacteristics: string;
}

export interface LegendAnalysisResult {
  totalItems: number;
  existingItems: LegendItem[];
  proposedItems: LegendItem[];
  analysisNotes: string;
  confidence: number;
}

export class OpenAIService {
  // Analyze legend image to identify existing vs proposed items
  async analyzeLegendImage(imageBuffer: Buffer): Promise<LegendAnalysisResult> {
    const base64Image = imageBuffer.toString('base64');
    
    try {
      const response = await openai.chat.completions.create({
        model: "gpt-5",
        messages: [
          {
            role: "system",
            content: `You are an expert at analyzing technical drawing legends. Your task is to:
1. Identify all legend items in the image
2. Categorize each item as either "existing" or "proposed" based on visual characteristics
3. Look for indicators like:
   - Line thickness (proposed items often have thicker lines)
   - Text formatting (proposed items may be bold or highlighted)
   - Color differences
   - Styling differences
   - Keywords like "PROPOSED", "EXISTING", "NEW"
   - Visual emphasis like borders, highlighting, or different backgrounds

Respond with JSON in this exact format: {
  "totalItems": number,
  "existingItems": [{"text": string, "type": "existing", "description": string, "visualCharacteristics": string}],
  "proposedItems": [{"text": string, "type": "proposed", "description": string, "visualCharacteristics": string}],
  "analysisNotes": string,
  "confidence": number (0-1)
}`
          },
          {
            role: "user",
            content: [
              {
                type: "text",
                text: "Analyze this technical drawing legend and identify which items are existing infrastructure vs proposed infrastructure. Pay special attention to visual differences like line thickness, text formatting, colors, and any explicit labeling."
              },
              {
                type: "image_url",
                image_url: {
                  url: `data:image/jpeg;base64,${base64Image}`
                }
              }
            ],
          },
        ],
        response_format: { type: "json_object" },
        max_completion_tokens: 2048,
      });

      const result = JSON.parse(response.choices[0].message.content || "{}");
      
      return {
        totalItems: result.totalItems || 0,
        existingItems: result.existingItems || [],
        proposedItems: result.proposedItems || [],
        analysisNotes: result.analysisNotes || "",
        confidence: Math.max(0, Math.min(1, result.confidence || 0))
      };
    } catch (error) {
      console.error("OpenAI Vision analysis failed:", error);
      throw new Error(`Legend analysis failed: ${error.message}`);
    }
  }

  // Generate a filtered legend image containing only proposed items
  async generateFilteredLegendImage(analysisResult: LegendAnalysisResult): Promise<string> {
    const proposedItemsText = analysisResult.proposedItems
      .map(item => `• ${item.text}`)
      .join('\n');

    const prompt = `Create a clean, professional technical drawing legend that shows only these proposed infrastructure items:

${proposedItemsText}

The legend should:
- Use a clean white background
- Display items in a vertical list format
- Use standard technical drawing symbols and line styles
- Include appropriate visual indicators (lines, symbols, etc.)
- Use clear, readable text
- Follow standard engineering drawing conventions
- Be suitable for technical documentation

Make it look professional and suitable for inclusion in construction/engineering documents.`;

    try {
      const response = await openai.images.generate({
        model: "dall-e-3",
        prompt: prompt,
        n: 1,
        size: "1024x1024",
        quality: "standard",
      });

      return response.data[0].url || "";
    } catch (error) {
      console.error("Image generation failed:", error);
      throw new Error(`Legend image generation failed: ${error.message}`);
    }
  }
}

export const openaiService = new OpenAIService();
