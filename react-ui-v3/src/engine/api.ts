// 1.0's request functions with types. The transport itself (deadlines, compile suspension, error text) stays in
// @engine/api.js; T is the caller's claim about the answer, taken from the route in app/ it names.
import * as http from '@engine/api.js';
import { sendOnce as sendOnceJs } from '@engine/sendOnce.js';

export interface RequestOptions {
  /** Milliseconds; 0 waits as long as the engine works. Default 15 s. */
  timeout?: number;
  signal?: AbortSignal;
  /** Lets the request outlive a page teardown. */
  keepalive?: boolean;
}
/** 'analyse' = every byte is sent and the engine is decoding; `total` 0 = not known. */
export interface UploadProgress { loaded: number; total: number; phase: 'upload' | 'analyse' }
export interface UploadOptions { timeout?: number; signal?: AbortSignal; onProgress?: (progress: UploadProgress) => void }
export type UploadFields = Record<string, string>;
export type UploadFiles = FileList | File | File[];

/** What a failed request rejects with. */
export interface EngineError extends Error {
  detail: string;
  /** 0 when nothing answered. */
  status: number;
  method: string;
  path: string;
  endpoint: string;
  kind: 'http' | 'network' | 'timeout' | 'parse';
  body: Record<string, unknown> | null;
  elapsedMs: number | null;
  suspendedMs: number;
}
export const ApiError = http.ApiError as unknown as new (init: {
  detail: string; method: string; path: string; status?: number; kind?: EngineError['kind']; body?: unknown; cause?: unknown;
}) => EngineError;
export const isEngineError = (e: unknown): e is EngineError => e instanceof ApiError;

export const API: string = http.API;
export const DEFAULT_TIMEOUT_MS: number = http.DEFAULT_TIMEOUT_MS;
export const timeoutFor = http.timeoutFor as (method: string, path: string) => number | undefined;
export const getJSON = http.getJSON as <T = unknown>(path: string, opts?: RequestOptions) => Promise<T>;
export const postJSON = http.postJSON as <T = unknown>(path: string, body?: unknown, opts?: RequestOptions) => Promise<T>;
export const postFiles = http.postFiles as <T = unknown>(path: string, files: UploadFiles, fields?: UploadFields, opts?: UploadOptions) => Promise<T>;
export const postFile = http.postFile as <T = unknown>(path: string, file: File, fields?: UploadFields, opts?: UploadOptions) => Promise<T>;
/** The URL that serves an output or library file. */
export const fileUrl = http.fileUrl as (path: string | null | undefined) => string;
/** Repeats the same request, id included, after an unanswered one, so a command never runs twice. */
export const sendOnce = sendOnceJs as <B extends object, T>(path: string, body: B, send: (body: B & { command_id: string }) => Promise<T>) => Promise<T>;

/** The words of a caught error. */
export const messageOf = (e: unknown): string => (e instanceof Error ? e.message : String(e));
export const isAbort = (e: unknown): boolean => e instanceof Error && e.name === 'AbortError';
