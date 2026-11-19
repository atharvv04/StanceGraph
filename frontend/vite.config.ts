import { defineConfig } from 'vite';
import react from '@vitejs/plugin-react';
import tailwindcss from '@tailwindcss/vite';

const proxy = { '/api': 'http://127.0.0.1:8765' };
export default defineConfig({ plugins: [react(), tailwindcss()], publicDir: false,
  server: { strictPort: true, proxy }, preview: { strictPort: true, proxy } });
