/// <reference types="vitest/config" />
import react from "@vitejs/plugin-react";
import { defineConfig } from "vite";

// The API lives on another port in development. Proxying keeps the browser on one origin, so the
// backend needs no CORS configuration for local use.
const API = process.env.CORPGRAPH_API ?? "http://127.0.0.1:8000";
const API_PATHS = ["/companies", "/filings", "/health"];

export default defineConfig({
  plugins: [react()],
  // pdf.js uses top-level await.
  build: { target: "esnext" },
  esbuild: { target: "esnext" },
  optimizeDeps: { esbuildOptions: { target: "esnext" } },
  server: {
    port: 5173,
    proxy: Object.fromEntries(API_PATHS.map((p) => [p, { target: API, changeOrigin: true }])),
  },
  test: { environment: "node" },
});
