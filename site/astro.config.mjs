import {defineConfig} from 'astro/config';
import tailwindcss from '@tailwindcss/vite';
// Served by GitHub Pages from the astraspeed/mini-vllm-cpp repository.
export default defineConfig({
  site: 'https://astraspeed.github.io',
  base: '/mini-vllm-cpp',
  trailingSlash: 'always',
  markdown: {shikiConfig: {theme: 'tokyo-night'}},
  vite: {plugins: [tailwindcss()]},
});
