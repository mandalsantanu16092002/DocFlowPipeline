import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

// The console calls /api/...; Vite forwards it to the FastAPI server (no CORS needed in development).
// PowerShell:  $env:VITE_API_TARGET="http://localhost:8001" ; npm run dev
const target = process.env.VITE_API_TARGET || "http://localhost:8000";

export default defineConfig({
  plugins: [react()],
  server: {
    port: 5173,
    proxy: {
      "/api": { target, changeOrigin: true, rewrite: (path) => path.replace(/^\/api/, "") },
    },
  },
});
