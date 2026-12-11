import { describe, it, expect } from 'vitest'
import config from './vite.config.js'

describe('dev server', () => {
  it('listens on loopback only, like the viewer backend', () => {
    // townlet.demo.viewer_access.LOOPBACK_HOST; FRONTEND_DEV_ORIGINS names http://127.0.0.1:5173.
    expect(config.server.host).toBe('127.0.0.1')
    expect(config.server.port).toBe(5173)
  })
})
