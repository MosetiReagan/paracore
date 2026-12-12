import { readFileSync } from 'node:fs';
import { defineConfig } from 'vitest/config';
import react from '@vitejs/plugin-react';

export default defineConfig({
  plugins: [
    react(),
    {
      name: 'paracore-license-notices',
      generateBundle() {
        const packages = ['react', 'react-dom', 'scheduler', 'lucide-react', 'vite', '@fontsource-variable/inter', '@fontsource/ibm-plex-mono'];
        const source = packages.map((name) => {
          const filename = name === 'vite' ? 'LICENSE.md' : 'LICENSE';
          const license = readFileSync(new URL(`./node_modules/${name}/${filename}`, import.meta.url), 'utf8');
          return `${name}\n${'='.repeat(name.length)}\n\n${license.trim()}\n`;
        }).join('\n');
        this.emitFile({ type: 'asset', fileName: 'third-party-licenses.txt', source });
      },
    },
  ],
  server: {
    proxy: {
      '/api': process.env.PARACORE_DEV_API ?? process.env.LOCAL_AI_DEV_API ?? 'http://127.0.0.1:8020',
    },
  },
  test: { environment: 'jsdom', clearMocks: true },
});
