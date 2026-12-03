import { defineConfig } from 'vitest/config';
import react from '@vitejs/plugin-react';

export default defineConfig({
  plugins: [react()],
  server: {
    proxy: {
      '/api': process.env.LOCAL_AI_DEV_API ?? 'http://127.0.0.1:8020',
    },
  },
  test: { environment: 'jsdom', clearMocks: true },
});
