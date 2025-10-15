import type { Express } from "express";
import { createServer, type Server } from "http";
import { storage } from "./storage";
import { ObjectStorageService, ObjectNotFoundError } from "./objectStorage";
import { openaiService, type LegendAnalysisResult } from "./services/openai";
import { insertProcessingJobSchema, updateProcessingJobSchema } from "@shared/schema";
import { randomUUID } from "crypto";
import { exec } from "child_process";
import { promisify } from "util";
import { createWriteStream, createReadStream } from "fs";
import { unlink } from "fs/promises";
import path from "path";

const execAsync = promisify(exec);

export async function registerRoutes(app: Express): Promise<Server> {
  const objectStorageService = new ObjectStorageService();

  // Serve processed objects (public access for downloads)
  app.get("/objects/:objectPath(*)", async (req, res) => {
    try {
      const objectFile = await objectStorageService.getObjectEntityFile(req.path);
      objectStorageService.downloadObject(objectFile, res);
    } catch (error) {
      console.error("Error serving object:", error);
      if (error instanceof ObjectNotFoundError) {
        return res.sendStatus(404);
      }
      return res.sendStatus(500);
    }
  });

  // Get upload URL for original image
  app.post("/api/upload-url", async (req, res) => {
    try {
      const uploadURL = await objectStorageService.getObjectEntityUploadURL();
      res.json({ uploadURL });
    } catch (error) {
      console.error("Error getting upload URL:", error);
      res.status(500).json({ error: "Failed to get upload URL" });
    }
  });

  // Create processing job
  app.post("/api/processing-jobs", async (req, res) => {
    try {
      const validatedData = insertProcessingJobSchema.parse(req.body);
      const job = await storage.createProcessingJob(validatedData);
      res.json(job);
    } catch (error) {
      console.error("Error creating processing job:", error);
      res.status(400).json({ error: "Invalid job data" });
    }
  });

  // Start processing a job
  app.post("/api/processing-jobs/:id/process", async (req, res) => {
    const { id } = req.params;
    
    try {
      const job = await storage.getProcessingJob(id);
      if (!job) {
        return res.status(404).json({ error: "Job not found" });
      }

      if (job.status !== "pending") {
        return res.status(400).json({ error: "Job already processed or in progress" });
      }

      // Update job status to processing
      await storage.updateProcessingJob(id, { status: "processing" });
      
      // Check if file is PDF for thick line processing
      const isPDF = job.fileName.toLowerCase().endsWith('.pdf');
      
      if (isPDF) {
        // Start PDF thick line processing
        processPDFJobAsync(id, job.originalImagePath, job.fileName);
      } else {
        // Start original OpenAI processing for images
        processJobAsync(id, job.originalImagePath);
      }
      
      res.json({ message: "Processing started" });
    } catch (error) {
      console.error("Error starting job processing:", error);
      res.status(500).json({ error: "Failed to start processing" });
    }
  });

  // Get processing job status
  app.get("/api/processing-jobs/:id", async (req, res) => {
    const { id } = req.params;
    
    try {
      const job = await storage.getProcessingJob(id);
      if (!job) {
        return res.status(404).json({ error: "Job not found" });
      }
      res.json(job);
    } catch (error) {
      console.error("Error getting job:", error);
      res.status(500).json({ error: "Failed to get job" });
    }
  });

  // Get all processing jobs (for history)
  app.get("/api/processing-jobs", async (req, res) => {
    try {
      const jobs = await storage.getProcessingJobs();
      res.json(jobs);
    } catch (error) {
      console.error("Error getting jobs:", error);
      res.status(500).json({ error: "Failed to get jobs" });
    }
  });

  // Delete processing job
  app.delete("/api/processing-jobs/:id", async (req, res) => {
    const { id } = req.params;
    
    try {
      await storage.deleteProcessingJob(id);
      res.json({ message: "Job deleted" });
    } catch (error) {
      console.error("Error deleting job:", error);
      res.status(500).json({ error: "Failed to delete job" });
    }
  });

  // Download processed image
  app.get("/api/processing-jobs/:id/download/:format", async (req, res) => {
    const { id, format } = req.params;
    
    try {
      const job = await storage.getProcessingJob(id);
      if (!job || !job.processedImagePath) {
        return res.status(404).json({ error: "Processed image not found" });
      }

      const objectFile = await objectStorageService.getObjectEntityFile(job.processedImagePath);
      
      // Set appropriate headers for download
      res.set({
        'Content-Disposition': `attachment; filename="filtered_legend_${job.fileName}.${format}"`,
        'Content-Type': format === 'png' ? 'image/png' : 'image/jpeg'
      });
      
      objectStorageService.downloadObject(objectFile, res);
    } catch (error) {
      console.error("Error downloading processed image:", error);
      if (error instanceof ObjectNotFoundError) {
        return res.sendStatus(404);
      }
      return res.sendStatus(500);
    }
  });

  // PDF processing function for thick line detection
  async function processPDFJobAsync(jobId: string, originalImagePath: string, fileName: string) {
    try {
      console.log(`Processing PDF job ${jobId} with path: ${originalImagePath}`);
      
      // Normalize the object path if it's a full URL
      const normalizedPath = objectStorageService.normalizeObjectEntityPath(originalImagePath);
      console.log(`Normalized path: ${normalizedPath}`);
      
      // Get the original PDF file
      const objectFile = await objectStorageService.getObjectEntityFile(normalizedPath);
      
      // Create temporary files
      const tempDir = '/tmp';
      const tempInputPath = path.join(tempDir, `input_${jobId}.pdf`);
      const tempOutputPath = path.join(tempDir, `output_${jobId}.png`);
      
      // Download PDF to temporary file
      const inputStream = objectFile.createReadStream();
      const writeStream = createWriteStream(tempInputPath);
      
      await new Promise((resolve, reject) => {
        inputStream.pipe(writeStream);
        writeStream.on('finish', resolve);
        writeStream.on('error', reject);
        inputStream.on('error', reject);
      });

      // Process PDF with Python thick line detector  
      const pythonScript = path.join(process.cwd(), 'server/services/pdfLineProcessor.py');
      const { stdout, stderr } = await execAsync(`python3 ${pythonScript} "${tempInputPath}" "${tempOutputPath}"`);
      
      // Log stderr for debugging (contains instance segmentation logs)
      if (stderr) {
        console.error('Python stderr:', stderr);
      }
      
      // Python script outputs clean JSON to stdout, debug messages to stderr
      // Just parse stdout directly since it's clean JSON
      const result = JSON.parse(stdout.trim());
      
      if (!result.success) {
        throw new Error(result.error);
      }

      // Read processed image
      const processedImageBuffer = await new Promise<Buffer>((resolve, reject) => {
        const chunks: Buffer[] = [];
        const readStream = createReadStream(tempOutputPath);
        
        readStream.on('data', (chunk: Buffer) => chunks.push(chunk));
        readStream.on('end', () => resolve(Buffer.concat(chunks)));
        readStream.on('error', reject);
      });

      // Get upload URL for processed image
      const processedUploadUrl = await objectStorageService.getObjectEntityUploadURL();
      
      // Upload processed image
      await fetch(processedUploadUrl, {
        method: 'PUT',
        body: processedImageBuffer,
        headers: {
          'Content-Type': 'image/png'
        }
      });

      // Get the object path from the upload URL
      const processedImagePath = objectStorageService.normalizeObjectEntityPath(processedUploadUrl);

      // Prepare analysis result for enhanced detection with pipe bends
      const proposedSymbols = result.analysis.proposed_symbols || {};
      const symbolSummary = proposedSymbols.analysis_summary || 'No proposed symbols detected';

      const analysisResult = {
        existingItems: [], // For PDF processing, we don't distinguish existing vs proposed
        proposedItems: [
          // Water mains (thick lines)
          ...result.analysis.lines.map((line: any) => ({
            text: `Proposed Water Main ${line.line_id}: ${line.thickness}px thick, ${line.length}px long`,
            type: "proposed_water_main",
            thickness: line.thickness,
            length: line.length
          })),
          // Proposed symbols
          ...(proposedSymbols.detected_symbols || []).map((symbol: any) => ({
            text: symbol.type === 'proposed_hydrant' 
              ? `Proposed Hydrant: ${symbol.confidence}% confidence`
              : `Proposed Stop Valve: ${symbol.confidence}% confidence`,
            type: symbol.type,
            confidence: symbol.confidence,
            location: symbol.center
          })),
          // Pipe bends (NEW)
          ...(proposedSymbols.pipe_bends || []).map((bend: any) => ({
            text: `Pipe ${bend.bend_type} at (${bend.center[0]}, ${bend.center[1]})`,
            type: "pipe_bend",
            angle: bend.angle,
            bend_type: bend.bend_type,
            location: bend.center
          }))
        ],
        proposedSymbols: proposedSymbols,
        legend: result.analysis.legend || {},
        correlations: result.analysis.correlations || {},
        totalItems: result.analysis.thick_lines_found + (proposedSymbols.total_symbols_found || 0) + (proposedSymbols.symbol_breakdown?.pipe_bends || 0),
        analysisNotes: `${result.analysis.analysis_summary}. ${symbolSummary}`
      };

      // Update job with results
      await storage.updateProcessingJob(jobId, {
        status: "completed",
        processedImagePath,
        analysisResult: analysisResult as any,
        proposedItemsCount: result.analysis.thick_lines_found + (result.analysis.proposed_symbols?.total_symbols_found || 0) + (result.analysis.proposed_symbols?.symbol_breakdown?.pipe_bends || 0),
        totalItemsCount: result.analysis.thick_lines_found + (result.analysis.proposed_symbols?.total_symbols_found || 0) + (result.analysis.proposed_symbols?.symbol_breakdown?.pipe_bends || 0),
        processingLogs: stderr || '',
        completedAt: new Date()
      });

      // Clean up temporary files
      await unlink(tempInputPath).catch(() => {});
      await unlink(tempOutputPath).catch(() => {});

    } catch (error) {
      console.error("PDF processing job failed:", error);
      
      // Update job with error
      await storage.updateProcessingJob(jobId, {
        status: "failed",
        errorMessage: error instanceof Error ? error.message : String(error)
      });
      
      // Clean up temporary files on error
      const tempDir = '/tmp';
      const tempInputPath = path.join(tempDir, `input_${jobId}.pdf`);
      const tempOutputPath = path.join(tempDir, `output_${jobId}.png`);
      await unlink(tempInputPath).catch(() => {});
      await unlink(tempOutputPath).catch(() => {});
    }
  }

  // Async processing function
  async function processJobAsync(jobId: string, originalImagePath: string) {
    try {
      // Get the original image
      const objectFile = await objectStorageService.getObjectEntityFile(originalImagePath);
      const imageBuffer = await new Promise<Buffer>((resolve, reject) => {
        const chunks: Buffer[] = [];
        const stream = objectFile.createReadStream();
        
        stream.on('data', (chunk) => chunks.push(chunk));
        stream.on('end', () => resolve(Buffer.concat(chunks)));
        stream.on('error', reject);
      });

      // Analyze the legend with OpenAI Vision
      const analysisResult = await openaiService.analyzeLegendImage(imageBuffer);

      // Generate filtered legend image
      const filteredImageUrl = await openaiService.generateFilteredLegendImage(analysisResult);

      // Download the generated image and upload to object storage
      const imageResponse = await fetch(filteredImageUrl);
      const processedImageBuffer = Buffer.from(await imageResponse.arrayBuffer());

      // Get upload URL for processed image
      const processedUploadUrl = await objectStorageService.getObjectEntityUploadURL();
      
      // Upload processed image
      await fetch(processedUploadUrl, {
        method: 'PUT',
        body: processedImageBuffer,
        headers: {
          'Content-Type': 'image/png'
        }
      });

      // Get the object path from the upload URL
      const processedImagePath = objectStorageService.normalizeObjectEntityPath(processedUploadUrl);

      // Update job with results
      await storage.updateProcessingJob(jobId, {
        status: "completed",
        processedImagePath,
        analysisResult: analysisResult as any,
        proposedItemsCount: analysisResult.proposedItems.length,
        totalItemsCount: analysisResult.totalItems,
        completedAt: new Date()
      });

    } catch (error) {
      console.error("Processing job failed:", error);
      
      // Update job with error
      await storage.updateProcessingJob(jobId, {
        status: "failed",
        errorMessage: error instanceof Error ? error.message : String(error)
      });
    }
  }

  const httpServer = createServer(app);
  return httpServer;
}
