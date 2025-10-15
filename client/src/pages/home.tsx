import { useState, useEffect } from "react";
import { ObjectUploader } from "@/components/ObjectUploader";
import { Card, CardContent } from "@/components/ui/card";
import { Button } from "@/components/ui/button";
import { Progress } from "@/components/ui/progress";
import { Badge } from "@/components/ui/badge";
import { Separator } from "@/components/ui/separator";
import { useQuery, useMutation, useQueryClient } from "@tanstack/react-query";
import { apiRequest } from "@/lib/queryClient";
import { useToast } from "@/hooks/use-toast";
import { Upload, Eye, Filter, Download, Check, Clock, AlertCircle, Trash2, FileImage, History, Info, Settings, HelpCircle, Terminal, ChevronDown, ChevronUp } from "lucide-react";
import type { UploadResult } from "@uppy/core";
import type { ProcessingJob } from "@shared/schema";

export default function Home() {
  const [currentJobId, setCurrentJobId] = useState<string | null>(null);
  const [uploadedFile, setUploadedFile] = useState<{ name: string; size: string } | null>(null);
  const [showLogs, setShowLogs] = useState(false);
  const queryClient = useQueryClient();
  const { toast } = useToast();

  // Get current job details
  const { data: currentJob, isLoading: jobLoading } = useQuery<ProcessingJob>({
    queryKey: ["/api/processing-jobs", currentJobId],
    enabled: !!currentJobId,
  });

  // Set up refetch interval for active jobs
  useEffect(() => {
    let interval: NodeJS.Timeout | null = null;
    
    if (currentJobId && currentJob && ["pending", "processing"].includes(currentJob.status)) {
      interval = setInterval(() => {
        queryClient.invalidateQueries({ queryKey: ["/api/processing-jobs", currentJobId] });
      }, 2000);
    }
    
    return () => {
      if (interval) clearInterval(interval);
    };
  }, [currentJobId, currentJob?.status, queryClient]);

  // Get processing history
  const { data: processingHistory = [], isLoading: historyLoading } = useQuery<ProcessingJob[]>({
    queryKey: ["/api/processing-jobs"],
  });

  // Create processing job mutation
  const createJobMutation = useMutation({
    mutationFn: async (data: { fileName: string; fileSize: number; originalImagePath: string }) => {
      const response = await apiRequest("POST", "/api/processing-jobs", data);
      return response.json();
    },
    onSuccess: (job: ProcessingJob) => {
      setCurrentJobId(job.id);
      queryClient.invalidateQueries({ queryKey: ["/api/processing-jobs"] });
    },
    onError: (error) => {
      toast({
        title: "Error",
        description: "Failed to create processing job",
        variant: "destructive",
      });
    },
  });

  // Start processing mutation
  const startProcessingMutation = useMutation({
    mutationFn: async (jobId: string) => {
      const response = await apiRequest("POST", `/api/processing-jobs/${jobId}/process`);
      return response.json();
    },
    onSuccess: () => {
      queryClient.invalidateQueries({ queryKey: ["/api/processing-jobs", currentJobId] });
      toast({
        title: "Processing Started",
        description: "AI analysis has begun. This may take 2-3 minutes.",
      });
    },
    onError: (error) => {
      toast({
        title: "Error",
        description: "Failed to start processing",
        variant: "destructive",
      });
    },
  });

  // Delete job mutation
  const deleteJobMutation = useMutation({
    mutationFn: async (jobId: string) => {
      await apiRequest("DELETE", `/api/processing-jobs/${jobId}`);
    },
    onSuccess: () => {
      queryClient.invalidateQueries({ queryKey: ["/api/processing-jobs"] });
      toast({
        title: "Success",
        description: "Processing job deleted",
      });
    },
    onError: (error) => {
      toast({
        title: "Error",
        description: "Failed to delete job",
        variant: "destructive",
      });
    },
  });

  const handleFileUpload = async () => {
    const response = await apiRequest("POST", "/api/upload-url");
    const { uploadURL } = await response.json();
    return { method: "PUT" as const, url: uploadURL };
  };

  const handleUploadComplete = async (result: UploadResult<Record<string, unknown>, Record<string, unknown>>) => {
    if (result.successful.length > 0) {
      const uploadedFile = result.successful[0];
      const fileName = uploadedFile.name || "unknown";
      const fileSize = uploadedFile.size || 0;
      const originalImagePath = uploadedFile.uploadURL || "";

      setUploadedFile({
        name: fileName,
        size: formatFileSize(fileSize),
      });

      // Create processing job
      createJobMutation.mutate({
        fileName,
        fileSize,
        originalImagePath,
      });
    }
  };

  const handleStartProcessing = () => {
    if (currentJobId) {
      startProcessingMutation.mutate(currentJobId);
    }
  };

  const handleDownload = (jobId: string, format: "png" | "jpg") => {
    window.open(`/api/processing-jobs/${jobId}/download/${format}`, '_blank');
  };

  const handleDeleteJob = (jobId: string) => {
    deleteJobMutation.mutate(jobId);
  };

  const formatFileSize = (bytes: number): string => {
    if (bytes === 0) return "0 Bytes";
    const k = 1024;
    const sizes = ["Bytes", "KB", "MB", "GB"];
    const i = Math.floor(Math.log(bytes) / Math.log(k));
    return parseFloat((bytes / Math.pow(k, i)).toFixed(2)) + " " + sizes[i];
  };

  const formatTimeAgo = (date: string | Date): string => {
    const now = new Date();
    const past = new Date(date);
    const diffMs = now.getTime() - past.getTime();
    const diffHours = Math.floor(diffMs / (1000 * 60 * 60));
    const diffDays = Math.floor(diffHours / 24);

    if (diffDays > 0) {
      return `${diffDays} day${diffDays > 1 ? 's' : ''} ago`;
    } else if (diffHours > 0) {
      return `${diffHours} hour${diffHours > 1 ? 's' : ''} ago`;
    } else {
      return "Less than an hour ago";
    }
  };

  const getProcessingProgress = (status: string): number => {
    switch (status) {
      case "pending": return 25;
      case "processing": return 65;
      case "completed": return 100;
      case "failed": return 0;
      default: return 0;
    }
  };

  const getStepStatus = (stepIndex: number, jobStatus: string) => {
    const statusOrder = ["pending", "processing", "completed", "failed"];
    const currentIndex = statusOrder.indexOf(jobStatus);
    
    if (jobStatus === "failed") {
      return stepIndex === 0 ? "complete" : "error";
    }
    
    if (stepIndex === 0) return "complete";
    if (stepIndex === 1) return currentIndex >= 1 ? (currentIndex === 1 ? "processing" : "complete") : "waiting";
    if (stepIndex === 2) return currentIndex >= 2 ? "complete" : "waiting";
    if (stepIndex === 3) return currentIndex >= 2 ? "complete" : "waiting";
    
    return "waiting";
  };

  return (
    <div className="min-h-screen bg-background">
      {/* Header */}
      <header className="border-b border-border bg-card shadow-sm">
        <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8">
          <div className="flex items-center justify-between h-16">
            <div className="flex items-center space-x-3">
              <div className="w-8 h-8 bg-primary rounded-lg flex items-center justify-center">
                <svg className="w-4 h-4 text-primary-foreground" fill="currentColor" viewBox="0 0 20 20">
                  <path d="M3 4a1 1 0 011-1h12a1 1 0 011 1v2a1 1 0 01-1 1H4a1 1 0 01-1-1V4zM3 10a1 1 0 011-1h6a1 1 0 011 1v6a1 1 0 01-1 1H4a1 1 0 01-1-1v-6zM14 9a1 1 0 00-1 1v6a1 1 0 001 1h2a1 1 0 001-1v-6a1 1 0 00-1-1h-2z" />
                </svg>
              </div>
              <div>
                <h1 className="text-xl font-semibold text-foreground">Legend AI</h1>
                <p className="text-xs text-muted-foreground">Technical Drawing Legend Processor</p>
              </div>
            </div>
            <div className="flex items-center space-x-4">
              <span className="text-sm text-muted-foreground">
                Powered by Computer Vision & AI
              </span>
              <Button variant="ghost" size="sm" data-testid="button-help">
                <HelpCircle className="h-4 w-4" />
              </Button>
            </div>
          </div>
        </div>
      </header>

      <main className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 py-8">
        <div className="space-y-8">
          
          {/* Upload Section */}
          <Card data-testid="card-upload">
            <div className="px-6 py-4 border-b border-border">
              <h2 className="text-lg font-semibold text-foreground flex items-center">
                <Upload className="text-primary mr-3 h-5 w-5" />
                Upload Technical Drawing
              </h2>
              <p className="text-sm text-muted-foreground mt-1">
                Upload your technical drawing with legend to extract proposed items
              </p>
            </div>
            
            <CardContent className="p-6">
              {!uploadedFile ? (
                <ObjectUploader
                  maxNumberOfFiles={1}
                  maxFileSize={25 * 1024 * 1024} // 25MB
                  onGetUploadParameters={handleFileUpload}
                  onComplete={handleUploadComplete}
                  data-testid="uploader-main"
                >
                  <div className="border-2 border-dashed border-border rounded-lg p-8 text-center hover:border-primary/50 transition-colors cursor-pointer">
                    <div className="mx-auto w-12 h-12 bg-muted rounded-full flex items-center justify-center mb-4">
                      <Upload className="h-6 w-6 text-muted-foreground" />
                    </div>
                    <h3 className="text-lg font-medium text-foreground mb-2">Drag & drop your drawing here</h3>
                    <p className="text-muted-foreground mb-4">or click to browse your files</p>
                    <p className="text-sm text-muted-foreground mb-4">Supports: PNG, JPG, PDF, DWG (Max 25MB)</p>
                    <div className="bg-primary text-primary-foreground px-4 py-2 rounded-md hover:bg-primary/90 transition-colors inline-flex items-center">
                      <FileImage className="mr-2 h-4 w-4" />
                      Browse Files
                    </div>
                  </div>
                </ObjectUploader>
              ) : (
                <div className="mt-6 p-4 bg-muted rounded-lg">
                  <div className="flex items-center justify-between">
                    <div className="flex items-center space-x-3">
                      <div className="w-10 h-10 bg-primary/10 rounded-lg flex items-center justify-center">
                        <FileImage className="h-5 w-5 text-primary" />
                      </div>
                      <div>
                        <p className="font-medium text-foreground" data-testid="text-filename">{uploadedFile.name}</p>
                        <p className="text-sm text-muted-foreground" data-testid="text-filesize">{uploadedFile.size}</p>
                      </div>
                    </div>
                    <Button
                      variant="ghost"
                      size="sm"
                      onClick={() => {
                        setUploadedFile(null);
                        setCurrentJobId(null);
                      }}
                      data-testid="button-remove-file"
                    >
                      <Trash2 className="h-4 w-4" />
                    </Button>
                  </div>
                  
                  {currentJob?.status === "pending" && (
                    <div className="mt-4">
                      <Button 
                        onClick={handleStartProcessing}
                        disabled={startProcessingMutation.isPending}
                        className="w-full"
                        data-testid="button-start-processing"
                      >
                        <Eye className="mr-2 h-4 w-4" />
                        Start AI Analysis
                      </Button>
                    </div>
                  )}
                </div>
              )}
            </CardContent>
          </Card>

          {/* Processing Section */}
          {currentJob && (
            <Card data-testid="card-processing">
              <div className="px-6 py-4 border-b border-border">
                <h2 className="text-lg font-semibold text-foreground flex items-center">
                  <Eye className="text-primary mr-3 h-5 w-5" />
                  {currentJob.fileName.toLowerCase().endsWith('.pdf') ? 'PDF Line Analysis' : 'AI Analysis & Processing'}
                </h2>
                <p className="text-sm text-muted-foreground mt-1">
                  {currentJob.fileName.toLowerCase().endsWith('.pdf') 
                    ? 'Computer vision processing to detect and highlight thick watermain lines'
                    : 'Advanced AI processing to identify and extract proposed legend items'}
                </p>
              </div>
              
              <CardContent className="p-6">
                <div className="space-y-4">
                  {/* Processing Steps */}
                  {(currentJob.fileName.toLowerCase().endsWith('.pdf') ? [
                    { icon: Check, title: "PDF Upload & Validation", desc: "Extracting page 2 from technical drawing PDF" },
                    { icon: Eye, title: "Line Detection Analysis", desc: "Detecting blue lines and analyzing thickness patterns" },
                    { icon: Filter, title: "Thick Line Filtering", desc: "Identifying and isolating thick watermain infrastructure lines" },
                    { icon: Download, title: "Output Generation", desc: "Creating highlighted image with thick lines marked in red" }
                  ] : [
                    { icon: Check, title: "Image Upload & Validation", desc: "Analyzing image quality and format" },
                    { icon: Eye, title: "OpenAI Vision Analysis", desc: "Detecting legend elements and line characteristics" },
                    { icon: Filter, title: "Legend Filtering", desc: "Removing existing items, preserving proposed elements" },
                    { icon: Download, title: "Output Generation", desc: "Creating downloadable legend image" }
                  ]).map((step, index) => {
                    const stepStatus = getStepStatus(index, currentJob.status);
                    const Icon = step.icon;
                    
                    return (
                      <div 
                        key={index}
                        className={`flex items-center space-x-4 p-4 bg-muted rounded-lg ${
                          stepStatus === "processing" ? "animate-pulse" : ""
                        } ${stepStatus === "waiting" ? "opacity-50" : ""}`}
                        data-testid={`step-${index}`}
                      >
                        <div className={`w-8 h-8 rounded-full flex items-center justify-center ${
                          stepStatus === "complete" ? "bg-green-500" :
                          stepStatus === "processing" ? "bg-orange-500" :
                          stepStatus === "error" ? "bg-red-500" :
                          "bg-gray-300"
                        }`}>
                          <Icon className="h-4 w-4 text-white" />
                        </div>
                        <div className="flex-1">
                          <h4 className="font-medium text-foreground">{step.title}</h4>
                          <p className="text-sm text-muted-foreground">{step.desc}</p>
                          {stepStatus === "processing" && (
                            <Progress value={getProcessingProgress(currentJob.status)} className="mt-2" />
                          )}
                        </div>
                        <Badge variant={
                          stepStatus === "complete" ? "default" :
                          stepStatus === "processing" ? "secondary" :
                          stepStatus === "error" ? "destructive" :
                          "outline"
                        }>
                          {stepStatus === "complete" ? "Complete" :
                           stepStatus === "processing" ? "Processing..." :
                           stepStatus === "error" ? "Error" :
                           "Waiting"}
                        </Badge>
                      </div>
                    );
                  })}
                </div>
                
                <div className="mt-6 flex items-center justify-between">
                  <div className="flex items-center space-x-2 text-sm text-muted-foreground">
                    <Clock className="h-4 w-4" />
                    <span>Estimated time: 2-3 minutes</span>
                  </div>
                  {currentJob.status === "processing" && (
                    <Button variant="destructive" size="sm" data-testid="button-cancel">
                      Cancel Processing
                    </Button>
                  )}
                </div>

                {currentJob.status === "failed" && (
                  <div className="mt-4 p-4 bg-red-50 border border-red-200 rounded-lg">
                    <div className="flex items-center space-x-2 text-red-700">
                      <AlertCircle className="h-4 w-4" />
                      <span className="font-medium">Processing Failed</span>
                    </div>
                    <p className="text-sm text-red-600 mt-1">{currentJob.errorMessage}</p>
                  </div>
                )}
              </CardContent>
            </Card>
          )}

          {/* Results Section */}
          {currentJob?.status === "completed" && currentJob.analysisResult && (
            <Card data-testid="card-results">
              <div className="px-6 py-4 border-b border-border">
                <h2 className="text-lg font-semibold text-foreground flex items-center">
                  <Check className="text-green-500 mr-3 h-5 w-5" />
                  Processing Complete
                </h2>
                <p className="text-sm text-muted-foreground mt-1">
                  Successfully extracted proposed legend items
                </p>
              </div>
              
              <CardContent className="p-6">
                <div className="grid lg:grid-cols-2 gap-6">
                  {/* Original Preview */}
                  <div className="space-y-4">
                    <h3 className="font-medium text-foreground flex items-center">
                      <FileImage className="mr-2 h-4 w-4 text-muted-foreground" />
                      Analysis Results
                    </h3>
                    <div className="border border-border rounded-lg p-4 bg-muted">
                      <div className="space-y-3 text-sm">
                        <div>
                          <h4 className="font-medium mb-2">Existing Items Found:</h4>
                          {(currentJob.analysisResult as any)?.existingItems?.map((item: any, index: number) => (
                            <div key={index} className="flex items-start space-x-2 mb-2">
                              <span className="text-gray-600">•</span>
                              <span className="text-foreground">{item.text}</span>
                            </div>
                          ))}
                        </div>
                        <Separator />
                        <div>
                          <h4 className="font-medium mb-2 text-green-700">
                            {currentJob.fileName.toLowerCase().endsWith('.pdf') ? 'Thick Lines Found:' : 'Proposed Items Found:'}
                          </h4>
                          {(currentJob.analysisResult as any)?.proposedItems?.map((item: any, index: number) => (
                            <div key={index} className="flex items-start space-x-2 mb-2 p-2 bg-green-50 rounded">
                              <span className="text-green-600">•</span>
                              <span className="text-foreground font-medium">{item.text}</span>
                            </div>
                          ))}
                          
                          {/* Enhanced Analysis for PDFs with Pipe Bends */}
                          {currentJob.fileName.toLowerCase().endsWith('.pdf') && (currentJob.analysisResult as any)?.proposedSymbols && (
                            <>
                              <h4 className="font-medium mb-2 mt-4 text-blue-700">Infrastructure Analysis:</h4>
                              <div className="border border-blue-200 rounded-lg overflow-hidden">
                                <table className="w-full text-sm">
                                  <thead className="bg-blue-100">
                                    <tr>
                                      <th className="text-left p-3 font-medium text-blue-900">Infrastructure Type</th>
                                      <th className="text-right p-3 font-medium text-blue-900">Count</th>
                                    </tr>
                                  </thead>
                                  <tbody className="bg-white">
                                    {/* Symbol counts from symbol_breakdown */}
                                    {Object.entries((currentJob.analysisResult as any)?.proposedSymbols?.symbol_breakdown || {}).map(([symbolType, count]: [string, any]) => 
                                      count > 0 && symbolType !== 'pipe_bends' && (
                                        <tr key={symbolType} className="border-b border-blue-100">
                                          <td className="p-3 text-foreground capitalize">
                                            {symbolType.replace('proposed_', '').replace('_', ' ')}
                                          </td>
                                          <td className="p-3 text-right font-semibold text-blue-600">{count}</td>
                                        </tr>
                                      )
                                    )}
                                    
                                    {/* Pipe bend types aggregated by bend_type */}
                                    {(currentJob.analysisResult as any)?.proposedSymbols?.pipe_bends && (() => {
                                      // Aggregate pipe bends by type
                                      const bendCounts: { [key: string]: number } = {};
                                      (currentJob.analysisResult as any)?.proposedSymbols?.pipe_bends?.forEach((bend: any) => {
                                        const bendType = bend.bend_type || `${Math.round(bend.angle)}° bend`;
                                        bendCounts[bendType] = (bendCounts[bendType] || 0) + 1;
                                      });
                                      
                                      return Object.entries(bendCounts).map(([bendType, count]) => (
                                        <tr key={bendType} className="border-b border-blue-100">
                                          <td className="p-3 text-foreground">{bendType}</td>
                                          <td className="p-3 text-right font-semibold text-blue-600">{count}</td>
                                        </tr>
                                      ));
                                    })()}
                                  </tbody>
                                </table>
                              </div>
                            </>
                          )}

                          {/* Legend Analysis for PDFs */}
                          {currentJob.fileName.toLowerCase().endsWith('.pdf') && (currentJob.analysisResult as any)?.legend?.success && (
                            <>
                              <h4 className="font-medium mb-2 mt-4 text-purple-700">Legend Analysis (Page 1):</h4>
                              <div className="p-3 bg-purple-50 rounded text-sm">
                                <div className="flex justify-between items-center mb-2">
                                  <span className="text-foreground">Total Legend Items:</span>
                                  <span className="font-semibold text-purple-600">{(currentJob.analysisResult as any)?.legend?.total_legend_items}</span>
                                </div>
                                {(currentJob.analysisResult as any)?.legend?.legend_items && (currentJob.analysisResult as any)?.legend?.legend_items.length > 0 && (
                                  <div className="mt-2 space-y-1">
                                    {(currentJob.analysisResult as any)?.legend?.legend_items?.slice(0, 3).map((item: any, index: number) => (
                                      <div key={index} className="text-xs text-purple-700">
                                        • {item.category.replace('_', ' ')}: {item.description.length > 50 ? item.description.substring(0, 50) + '...' : item.description}
                                      </div>
                                    ))}
                                    {((currentJob.analysisResult as any)?.legend?.legend_items?.length || 0) > 3 && (
                                      <div className="text-xs text-purple-600 italic">
                                        +{((currentJob.analysisResult as any)?.legend?.legend_items?.length || 3) - 3} more legend items...
                                      </div>
                                    )}
                                  </div>
                                )}
                              </div>
                            </>
                          )}
                        </div>
                      </div>
                    </div>
                  </div>
                  
                  {/* Analysis Summary */}
                  <div className="space-y-4">
                    <h3 className="font-medium text-foreground flex items-center">
                      <Info className="mr-2 h-4 w-4 text-blue-500" />
                      Analysis Summary
                    </h3>
                    <div className="p-4 bg-blue-50 rounded-lg border border-blue-200">
                      <div className="grid grid-cols-3 gap-4 text-sm text-center">
                        <div>
                          <div className="text-lg font-semibold text-blue-700" data-testid="text-total-items">
                            {currentJob.totalItemsCount || 0}
                          </div>
                          <div className="text-blue-600">
                            {currentJob.fileName.toLowerCase().endsWith('.pdf') ? 'Total Lines' : 'Total Items'}
                          </div>
                        </div>
                        <div>
                          <div className="text-lg font-semibold text-green-600" data-testid="text-proposed-items">
                            {currentJob.proposedItemsCount || 0}
                          </div>
                          <div className="text-green-600">
                            {currentJob.fileName.toLowerCase().endsWith('.pdf') ? 'Thick Lines' : 'Proposed Items'}
                          </div>
                        </div>
                        <div>
                          <div className="text-lg font-semibold text-blue-600" data-testid="text-symbols-count">
                            {currentJob.fileName.toLowerCase().endsWith('.pdf') 
                              ? (((currentJob.analysisResult as any)?.proposedSymbols?.total_symbols_found || 0) + ((currentJob.analysisResult as any)?.proposedSymbols?.symbol_breakdown?.pipe_bends || 0))
                              : ((currentJob.totalItemsCount || 0) - (currentJob.proposedItemsCount || 0))
                            }
                          </div>
                          <div className="text-blue-600">
                            {currentJob.fileName.toLowerCase().endsWith('.pdf') ? 'Infrastructure Items' : 'Existing Items'}
                          </div>
                        </div>
                      </div>
                      
                      {(currentJob.analysisResult as any)?.analysisNotes && (
                        <div className="mt-4 pt-4 border-t border-blue-200">
                          <p className="text-sm text-blue-700">{(currentJob.analysisResult as any)?.analysisNotes}</p>
                        </div>
                      )}
                      
                      {/* Processing Logs */}
                      {currentJob.processingLogs && (
                        <div className="mt-4 pt-4 border-t border-blue-200">
                          <button
                            onClick={() => setShowLogs(!showLogs)}
                            className="flex items-center space-x-2 text-sm font-medium text-blue-700 hover:text-blue-800 transition-colors"
                            data-testid="button-toggle-logs"
                          >
                            <Terminal className="h-4 w-4" />
                            <span>Processing Logs</span>
                            {showLogs ? (
                              <ChevronUp className="h-4 w-4" />
                            ) : (
                              <ChevronDown className="h-4 w-4" />
                            )}
                          </button>
                          {showLogs && (
                            <div className="mt-3 p-3 bg-gray-900 text-green-400 rounded font-mono text-xs overflow-x-auto max-h-96 overflow-y-auto" data-testid="text-processing-logs">
                              <pre className="whitespace-pre-wrap">{currentJob.processingLogs}</pre>
                            </div>
                          )}
                        </div>
                      )}
                    </div>
                    
                    {/* Download Options */}
                    <div className="space-y-4">
                      <h4 className="font-medium text-foreground">Download Options</h4>
                      <div className="grid grid-cols-2 gap-4">
                        <Button 
                          onClick={() => handleDownload(currentJob.id, "png")}
                          className="flex items-center justify-center space-x-2"
                          data-testid="button-download-png"
                        >
                          <Download className="h-4 w-4" />
                          <span>PNG</span>
                        </Button>
                        <Button 
                          variant="secondary"
                          onClick={() => handleDownload(currentJob.id, "jpg")}
                          className="flex items-center justify-center space-x-2"
                          data-testid="button-download-jpg"
                        >
                          <Download className="h-4 w-4" />
                          <span>JPG</span>
                        </Button>
                      </div>
                    </div>
                  </div>
                </div>
              </CardContent>
            </Card>
          )}

          {/* History Section */}
          <Card data-testid="card-history">
            <div className="px-6 py-4 border-b border-border">
              <h2 className="text-lg font-semibold text-foreground flex items-center">
                <History className="text-primary mr-3 h-5 w-5" />
                Processing History
              </h2>
              <p className="text-sm text-muted-foreground mt-1">
                Recent processing jobs and downloads
              </p>
            </div>
            
            <div className="divide-y divide-border">
              {historyLoading ? (
                <div className="px-6 py-8 text-center text-muted-foreground">
                  <Clock className="h-8 w-8 mx-auto mb-2 animate-spin" />
                  <p>Loading history...</p>
                </div>
              ) : processingHistory.length === 0 ? (
                <div className="px-6 py-8 text-center text-muted-foreground">
                  <History className="h-8 w-8 mx-auto mb-2" />
                  <p>No processing history yet</p>
                </div>
              ) : (
                processingHistory.slice(0, 5).map((job: ProcessingJob) => (
                  <div 
                    key={job.id} 
                    className="px-6 py-4 flex items-center justify-between hover:bg-muted/50 transition-colors"
                    data-testid={`history-item-${job.id}`}
                  >
                    <div className="flex items-center space-x-4">
                      <div className={`w-10 h-10 rounded-lg flex items-center justify-center ${
                        job.status === "completed" ? "bg-green-100" :
                        job.status === "failed" ? "bg-red-100" :
                        job.status === "processing" ? "bg-orange-100" :
                        "bg-gray-100"
                      }`}>
                        {job.status === "completed" ? (
                          <Check className="h-5 w-5 text-green-600" />
                        ) : job.status === "failed" ? (
                          <AlertCircle className="h-5 w-5 text-red-600" />
                        ) : job.status === "processing" ? (
                          <Eye className="h-5 w-5 text-orange-600" />
                        ) : (
                          <Clock className="h-5 w-5 text-gray-600" />
                        )}
                      </div>
                      <div>
                        <p className="font-medium text-foreground" data-testid={`text-job-filename-${job.id}`}>
                          {job.fileName}
                        </p>
                        <p className="text-sm text-muted-foreground" data-testid={`text-job-details-${job.id}`}>
                          {job.status === "completed" 
                            ? `Processed ${formatTimeAgo(job.completedAt!)} • ${job.proposedItemsCount || 0} proposed items extracted`
                            : `${job.status.charAt(0).toUpperCase() + job.status.slice(1)} • ${formatTimeAgo(job.createdAt)}`
                          }
                        </p>
                      </div>
                    </div>
                    <div className="flex items-center space-x-2">
                      {job.status === "completed" && (
                        <Button 
                          variant="ghost" 
                          size="sm"
                          onClick={() => handleDownload(job.id, "png")}
                          data-testid={`button-download-${job.id}`}
                        >
                          <Download className="h-4 w-4" />
                        </Button>
                      )}
                      <Button 
                        variant="ghost" 
                        size="sm"
                        onClick={() => handleDeleteJob(job.id)}
                        data-testid={`button-delete-${job.id}`}
                      >
                        <Trash2 className="h-4 w-4" />
                      </Button>
                    </div>
                  </div>
                ))
              )}
            </div>
          </Card>

        </div>
      </main>

      {/* Footer */}
      <footer className="mt-16 border-t border-border bg-muted/30">
        <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 py-8">
          <div className="flex items-center justify-between">
            <div className="flex items-center space-x-6 text-sm text-muted-foreground">
              <span>© 2024 Legend AI</span>
              <a href="#" className="hover:text-foreground transition-colors">Privacy Policy</a>
              <a href="#" className="hover:text-foreground transition-colors">Terms of Service</a>
              <a href="#" className="hover:text-foreground transition-colors">Support</a>
            </div>
            <div className="flex items-center space-x-4 text-sm text-muted-foreground">
              <span>API Status: </span>
              <div className="flex items-center space-x-1">
                <div className="w-2 h-2 bg-green-500 rounded-full"></div>
                <span className="text-green-600">Operational</span>
              </div>
            </div>
          </div>
        </div>
      </footer>
    </div>
  );
}
