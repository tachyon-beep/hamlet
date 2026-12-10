import { defineConfig } from 'vite'
import vue from '@vitejs/plugin-vue'

// https://vite.dev/config/
export default defineConfig({
  plugins: [vue()],
  server: {
    // Loopback only, like the viewer backend (townlet.demo.viewer_access.LOOPBACK_HOST);
    // its CORS allow-list names this origin (FRONTEND_DEV_ORIGINS).
    host: '127.0.0.1',
    port: 5173,
    // No proxy needed - WebSocket connects directly to live inference server on port 8766
  },
  test: {
    environment: 'jsdom'
  }
})
