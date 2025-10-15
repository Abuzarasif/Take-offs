# Overview

This is a full-stack web application for processing legend images from technical drawings. The system allows users to upload images, analyzes them using OpenAI's vision capabilities to identify existing vs proposed legend items, and provides a dashboard for managing processing jobs. Built with React frontend, Express backend, and designed for deployment on Replit with integrated object storage.

# User Preferences

Preferred communication style: Simple, everyday language.

# System Architecture

## Frontend Architecture
- **Framework**: React 18 with TypeScript and Vite as the build tool
- **UI Components**: Radix UI primitives with custom shadcn/ui components for consistent design
- **Styling**: Tailwind CSS with CSS variables for theming and design tokens
- **State Management**: TanStack Query for server state management and caching
- **Routing**: Wouter for lightweight client-side routing
- **File Upload**: Uppy dashboard with AWS S3 integration for direct-to-storage uploads

## Backend Architecture
- **Framework**: Express.js with TypeScript in ESM module format
- **Database**: PostgreSQL with Drizzle ORM for type-safe database operations
- **Storage**: In-memory storage implementation with interface for future database integration
- **File Processing**: Integration with Google Cloud Storage via Replit's sidecar service
- **API Design**: RESTful endpoints for job management and file operations

## Data Storage Solutions
- **Primary Database**: PostgreSQL (configured via Drizzle but currently using in-memory storage)
- **Object Storage**: Google Cloud Storage accessed through Replit's authentication sidecar
- **Schema Design**: 
  - Users table for basic user management
  - Processing jobs table tracking upload metadata, processing status, and analysis results
  - Support for JSONB fields to store complex analysis data from OpenAI

## Authentication and Authorization
- **Object ACL**: Custom access control system for managing file permissions
- **Group-based Access**: Flexible permission system supporting various access group types
- **Storage Security**: Integration with Google Cloud Storage ACL policies

## Image Processing Pipeline
- **Upload Flow**: Direct-to-storage uploads using presigned URLs
- **Processing**: Asynchronous job processing with status tracking
- **Analysis Engine**: OpenAI GPT-5 vision model for legend item categorization
- **Output**: Structured analysis identifying existing vs proposed legend items

# External Dependencies

## Cloud Services
- **Google Cloud Storage**: Primary object storage via Replit sidecar authentication
- **OpenAI API**: GPT-5 vision model for image analysis and legend interpretation
- **Neon Database**: PostgreSQL hosting service for production data storage

## Key Libraries
- **Database**: Drizzle ORM with PostgreSQL adapter (@neondatabase/serverless)
- **File Upload**: Uppy ecosystem (@uppy/core, @uppy/dashboard, @uppy/aws-s3, @uppy/react)
- **UI Framework**: Radix UI primitives for accessible component foundation
- **Validation**: Zod for runtime type validation and schema definition
- **HTTP Client**: TanStack Query for data fetching and caching strategies

## Development Tools
- **Build System**: Vite with React plugin and TypeScript support
- **Styling**: Tailwind CSS with PostCSS for processing
- **Type Safety**: TypeScript with strict mode enabled across frontend, backend, and shared code
- **Development**: Replit-specific plugins for enhanced development experience and error handling