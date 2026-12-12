import { defineConfig } from 'vite';
import react from '@vitejs/plugin-react';

export default defineConfig({
  base: './',
  plugins: [react()],
  worker: {
    format: 'es',
  },
  optimizeDeps: {
    exclude: ['sure-tricks-wasm'],
  },
  server: {
    fs: {
      allow: ['..'],
    },
  },
});
