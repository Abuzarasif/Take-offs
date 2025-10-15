import { type User, type InsertUser, type ProcessingJob, type InsertProcessingJob, type UpdateProcessingJob } from "@shared/schema";
import { randomUUID } from "crypto";

export interface IStorage {
  getUser(id: string): Promise<User | undefined>;
  getUserByUsername(username: string): Promise<User | undefined>;
  createUser(user: InsertUser): Promise<User>;
  
  getProcessingJob(id: string): Promise<ProcessingJob | undefined>;
  createProcessingJob(job: InsertProcessingJob): Promise<ProcessingJob>;
  updateProcessingJob(id: string, updates: UpdateProcessingJob): Promise<void>;
  getProcessingJobs(): Promise<ProcessingJob[]>;
  deleteProcessingJob(id: string): Promise<void>;
}

export class MemStorage implements IStorage {
  private users: Map<string, User>;
  private processingJobs: Map<string, ProcessingJob>;

  constructor() {
    this.users = new Map();
    this.processingJobs = new Map();
  }

  async getUser(id: string): Promise<User | undefined> {
    return this.users.get(id);
  }

  async getUserByUsername(username: string): Promise<User | undefined> {
    return Array.from(this.users.values()).find(
      (user) => user.username === username,
    );
  }

  async createUser(insertUser: InsertUser): Promise<User> {
    const id = randomUUID();
    const user: User = { ...insertUser, id };
    this.users.set(id, user);
    return user;
  }

  async getProcessingJob(id: string): Promise<ProcessingJob | undefined> {
    return this.processingJobs.get(id);
  }

  async createProcessingJob(insertJob: InsertProcessingJob): Promise<ProcessingJob> {
    const id = randomUUID();
    const job: ProcessingJob = {
      ...insertJob,
      id,
      status: "pending",
      analysisResult: null,
      proposedItemsCount: null,
      totalItemsCount: null,
      processingLogs: null,
      createdAt: new Date(),
      completedAt: null,
      errorMessage: null,
      processedImagePath: null,
    };
    this.processingJobs.set(id, job);
    return job;
  }

  async updateProcessingJob(id: string, updates: UpdateProcessingJob): Promise<void> {
    const job = this.processingJobs.get(id);
    if (job) {
      const updatedJob = { ...job, ...updates };
      this.processingJobs.set(id, updatedJob);
    }
  }

  async getProcessingJobs(): Promise<ProcessingJob[]> {
    return Array.from(this.processingJobs.values())
      .sort((a, b) => b.createdAt.getTime() - a.createdAt.getTime());
  }

  async deleteProcessingJob(id: string): Promise<void> {
    this.processingJobs.delete(id);
  }
}

export const storage = new MemStorage();
