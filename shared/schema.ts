import { sql } from "drizzle-orm";
import { pgTable, text, varchar, timestamp, integer, jsonb } from "drizzle-orm/pg-core";
import { createInsertSchema } from "drizzle-zod";
import { z } from "zod";

export const users = pgTable("users", {
  id: varchar("id").primaryKey().default(sql`gen_random_uuid()`),
  username: text("username").notNull().unique(),
  password: text("password").notNull(),
});

export const processingJobs = pgTable("processing_jobs", {
  id: varchar("id").primaryKey().default(sql`gen_random_uuid()`),
  fileName: text("file_name").notNull(),
  fileSize: integer("file_size").notNull(),
  originalImagePath: text("original_image_path").notNull(),
  processedImagePath: text("processed_image_path"),
  status: text("status").notNull().default("pending"), // pending, processing, completed, failed
  analysisResult: jsonb("analysis_result"),
  proposedItemsCount: integer("proposed_items_count"),
  totalItemsCount: integer("total_items_count"),
  processingLogs: text("processing_logs"),
  createdAt: timestamp("created_at").notNull().default(sql`now()`),
  completedAt: timestamp("completed_at"),
  errorMessage: text("error_message"),
});

export const insertUserSchema = createInsertSchema(users).pick({
  username: true,
  password: true,
});

export const insertProcessingJobSchema = createInsertSchema(processingJobs).pick({
  fileName: true,
  fileSize: true,
  originalImagePath: true,
});

export const updateProcessingJobSchema = createInsertSchema(processingJobs).pick({
  processedImagePath: true,
  status: true,
  analysisResult: true,
  proposedItemsCount: true,
  totalItemsCount: true,
  processingLogs: true,
  completedAt: true,
  errorMessage: true,
}).partial();

export type InsertUser = z.infer<typeof insertUserSchema>;
export type User = typeof users.$inferSelect;
export type ProcessingJob = typeof processingJobs.$inferSelect;
export type InsertProcessingJob = z.infer<typeof insertProcessingJobSchema>;
export type UpdateProcessingJob = z.infer<typeof updateProcessingJobSchema>;
