/** What the page does when the server closes the connection. */
import { afterEach, beforeEach, expect, it, vi } from 'vitest'
import { mount } from '@vue/test-utils'
import { createPinia, setActivePinia } from 'pinia'
import { nextTick } from 'vue'
import App from '../App.vue'
import { useSimulationStore } from './simulation'
import { connected, frame, recording, source } from './fixtures'

let sockets
let store
let app
class FakeWebSocket {
  constructor() { sockets.push(this) }
  send() {}
  close() {}
  open(first) {
    this.onopen()
    for (const text of [first, connected({ action_labels: { 0: 'WAIT' } })]) this.onmessage({ data: JSON.stringify(text) })
  }
  drop(code) {
    if (code === 1006) this.onerror({})
    this.onclose({ code })
  }
}

beforeEach(() => {
  sockets = []
  vi.useFakeTimers()
  vi.stubGlobal('WebSocket', FakeWebSocket)
  for (const level of ['log', 'error']) vi.spyOn(console, level).mockImplementation(() => {})
  setActivePinia(createPinia())
  store = useSimulationStore()
  app = mount(App)
  store.connect()
})
afterEach(() => {
  app.unmount()
  vi.useRealTimers()
  vi.unstubAllGlobals()
  vi.restoreAllMocks()
})

for (const [code, ended] of [[1001, 'complete'], [1012, 'complete'], [1001, 'unknown'], [1012, 'unknown'], [1001, 'unrecorded']]) {
  it(`rests on the last evidence when a server closes with ${code} after a source ended as ${ended}`, async () => {
    sockets[0].open(source())
    store.handleMessage(frame(3))
    store.handleMessage(source({ ended }))
    sockets[0].drop(code)
    await vi.advanceTimersByTimeAsync(120_000)
    expect(sockets).toHaveLength(1)
    expect(store.connectionError).toBeNull()
    expect(app.find('[role="alert"]').exists()).toBe(false)
    expect(app.get('[data-stopped]').text()).toContain("The viewer's server has stopped.")
    // Only a complete source is known to hold no decision that went unseen.
    const claims = [/This is the last it sent/, /There may be decisions that it never showed/].map(text => text.test(app.text()))
    expect(claims).toEqual([ended === 'complete', ended !== 'complete'])
    expect(app.get('[data-ended]').exists()).toBe(true)
    expect(app.get('[data-decision="3"]').text()).toContain('WAIT')
    expect(app.find('.source button').exists()).toBe(false)
    expect(app.text()).not.toMatch(/withdrawn|not connected/i)
  })
}

it('connects again when asked, and starts afresh', async () => {
  sockets[0].open(source({ ended: 'complete' }))
  store.handleMessage(frame(3))
  sockets[0].drop(1001)
  await nextTick()
  await app.get('[data-stopped] button').trigger('click')
  expect(app.find('[data-stopped]').exists()).toBe(false)
  sockets[1].open(recording(2))
  await nextTick()
  expect(app.find('[data-stopped]').exists()).toBe(false)
  expect(app.findAll('[data-decision]')).toHaveLength(0)
  sockets[1].drop(1006)
  await nextTick()
  expect(app.find('[data-stopped]').exists()).toBe(false)
})

it('shows no stopped server to someone who has disconnected', async () => {
  sockets[0].open(source({ ended: 'complete' }))
  store.disconnect()
  sockets[0].drop(1001)
  await nextTick()
  expect(app.find('[data-stopped]').exists()).toBe(false)
  expect(app.text()).toContain('Not connected')
})

for (const [why, code, ended] of [
  ['the connection broke', 1006, 'complete'], ['the server failed', 1011, 'complete'], ['the source had not ended', 1001, null],
]) {
  it(`tries ten times and then reports it when ${why}`, async () => {
    sockets[0].open(source({ ended }))
    sockets[0].drop(code)
    for (let attempt = 1; attempt <= 10; attempt++) {
      await vi.advanceTimersByTimeAsync(3000)
      expect(sockets).toHaveLength(attempt + 1)
      sockets[attempt].drop(1006)
    }
    await vi.advanceTimersByTimeAsync(120_000)
    expect(sockets).toHaveLength(11)
    expect(store.connectionError.title).toBe('Connection Lost')
    expect(app.find('[data-stopped]').exists()).toBe(false)
  })
}
