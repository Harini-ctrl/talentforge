import react from "@vitejs/plugin-react";
import { defineConfig } from "vite";

// The UI calls /api/...; in development Vite forwards those requests to the FastAPI backend.
export default defineConfig({
  plugins: [react()],
  server: { port: 5173, proxy: { "/api": "http://127.0.0.1:8000" } },
});
