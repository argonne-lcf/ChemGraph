import { readFileSync } from "node:fs";
import { defineConfig } from "vitest/config";
import type { Plugin } from "vite";
import react from "@vitejs/plugin-react";

const library = "node_modules/3dmol/build/3Dmol-min.js";

/** Serve 3Dmol.js next to the app so agent-written pages can load it offline. */
const vendor = (): Plugin => ({
  name: "chemgraph-vendor",
  generateBundle() {
    this.emitFile({
      type: "asset",
      fileName: "vendor/3Dmol-min.js",
      source: readFileSync(library),
    });
  },
  configureServer(server) {
    server.middlewares.use("/vendor/3Dmol-min.js", (_, response) => {
      response.setHeader("Content-Type", "text/javascript");
      response.end(readFileSync(library));
    });
  },
});

export default defineConfig({
  plugins: [react(), vendor()],
  build: { chunkSizeWarningLimit: 900 },
  server: {
    port: 8080,
    strictPort: true,
    proxy: { "/api": "http://127.0.0.1:8000" },
  },
  test: {
    environment: "jsdom",
    setupFiles: ["./src/test-setup.ts"],
    exclude: ["e2e/**", "node_modules/**"],
  },
});
