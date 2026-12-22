/** What the viewer keeps from one source and what it may claim from it. */
import { beforeEach, describe, it, expect, vi, afterEach } from 'vitest'
import { setActivePinia, createPinia } from 'pinia'
import { mount } from '@vue/test-utils'
import { nextTick } from 'vue'
import App from '../App.vue'
import { useSimulationStore } from './simulation'
import { HISTORY_LIMIT } from './history'
import { connected, frame, message, offer, payments, source } from './fixtures'

const METERS = [{ name: 'heat', index: 0, bounds: { min: 0, max: 10 } }]
const PRESENTATION = {
  meters: { heat: { label: 'Heat', format: { kind: 'plain', decimals: 0 }, color: null, critical_below: null, critical_above: 3 } },
  affordances: {},
}
const hot = { agent_meters: { agent_0: { meters: { heat: 4 } } } }

let store
beforeEach(() => {
  setActivePinia(createPinia())
  store = useSimulationStore()
  store.handleMessage(connected({ meters: METERS, presentation: PRESENTATION, action_labels: { 0: 'WAIT', 1: 'USE' } }))
  store.handleMessage(source())
})
afterEach(() => vi.useRealTimers())

describe('decisions are counted by identity', () => {
  for (const [speed, gap] of [['in one burst', 0], ['at ten a second', 100], ['at one in six seconds', 6000]]) {
    it(`keeps four identical alerts and four identical actions ${speed}`, async () => {
      vi.useFakeTimers()
      const app = mount(App)
      store.isConnected = true
      for (let tick = 0; tick < 4; tick++) {
        store.handleMessage(frame(tick, hot))
        vi.advanceTimersByTime(gap)
        if (gap) await nextTick()
      }
      await nextTick()
      expect(store.alerts.map(alert => [alert.label, alert.display, alert.tick])).toEqual(
        [0, 1, 2, 3].map(tick => ['Heat', '4', tick])
      )
      expect(app.findAll('.event-item')).toHaveLength(4)
      expect(app.findAll('[data-decision]')).toHaveLength(4)
      app.unmount()
    })
  }

  it('does not count a decision again when a seek delivers it again', () => {
    for (const tick of [0, 1, 2, 1]) store.handleMessage(frame(tick, { ...hot, reward: 1 }))
    expect(store.alerts).toHaveLength(3)
    expect(store.history).toHaveLength(3)
    expect(store.recentDecisions.map(row => row.tick)).toEqual([1, 0]) // Nothing later than the one on display.
  })

  it('clears the alert log without changing a reading or a count', () => {
    store.handleMessage(frame(0, hot))
    store.handleMessage(frame(1, hot))
    const before = [store.agentMeters, store.totals, store.recentDecisions.length]
    store.clearAlertLog()
    expect(store.alerts).toEqual([])
    expect([store.agentMeters, store.totals, store.recentDecisions.length]).toEqual(before)
    store.handleMessage(frame(1, hot)) // Delivered again: still cleared.
    expect(store.alerts).toEqual([])
    store.handleMessage(frame(2, hot))
    expect(store.alerts.map(alert => alert.tick)).toEqual([2])
  })

  it('keeps the displayed decision when a seek reaches further back than the history', () => {
    for (let tick = 1; tick <= HISTORY_LIMIT; tick++) store.handleMessage(frame(tick))
    store.handleMessage(frame(0))
    expect(store.history).toHaveLength(HISTORY_LIMIT)
    expect(store.displayed.tick).toBe(0)
    store.handleMessage(frame(HISTORY_LIMIT + 1))
    expect(store.displayed.tick).toBe(HISTORY_LIMIT + 1)
  })

  it('shows the episode the decision names', async () => {
    store.isConnected = true
    const app = mount(App)
    store.handleMessage(frame(7))
    await nextTick()
    expect(app.get('.stats-panel').text()).toMatch(/Decision tick\s*7\s*Episode\s*4/)
    expect(app.get('[data-decision-identity]').text()).toContain('Episode 4 · actor 0 · tick 7')
    app.unmount()
  })
})

describe('attempts and standing', () => {
  const paid = (tick, attempt, reward, cursor = tick) => frame(tick, { cursor, reward, decision: { attempt } })
  const status = (attempt, standing, first, last, totals = null) =>
    message('status', { source_id: 'live', attempt, status: standing, first_cursor: first, last_cursor: last, totals })

  it('takes a withdrawn attempt out of the totals and marks it in the history', async () => {
    store.isConnected = true
    const app = mount(App)
    store.handleMessage(paid(0, 'first', 1))
    store.handleMessage({ ...paid(1, 'second', 5), ...hot, totals: { provisional: 6, accepted: 0, retained: 0 } })
    await nextTick()
    expect(app.get('[data-totals]').text()).toContain('Provisional 6 ·')
    store.handleMessage(status('second', 'withdrawn', 1, 1, { provisional: 1, accepted: 0, retained: 0 }))
    await nextTick()
    expect(app.get('[data-totals]').text()).toContain('Provisional 1 ·')
    expect(app.get('[data-decision="1"]').text()).toContain('withdrawn')
    expect(app.get('[data-decision="0"]').text()).not.toContain('withdrawn')
    expect(app.get('.event-item').text()).toContain('withdrawn')
    expect(app.get('[data-standing]').text()).toContain('Withdrawn')
    store.handleMessage(frame(2, { totals: undefined }))
    await nextTick()
    expect(app.get('[data-totals]').text()).toBe('Not supplied.')
    app.unmount()
  })

  it('keeps both attempts at a retried decision apart', () => {
    store.handleMessage(paid(0, 'first', 5))
    store.handleMessage(status('first', 'withdrawn', 0, 0))
    store.handleMessage(paid(0, 'second', 2, 1))
    expect(store.history.map(row => [row.tick, row.attempt, row.status])).toEqual([[0, 'first', 'withdrawn'], [0, 'second', 'observed']])
  })

  it('moves only the named attempt and cursors to a new standing', () => {
    for (const tick of [0, 1, 2]) store.handleMessage(paid(tick, 'first', 1))
    store.handleMessage(status('first', 'accepted', 0, 1))
    store.handleMessage(status('other', 'retained', 0, 2))
    expect(store.history.map(row => row.status)).toEqual(['accepted', 'accepted', 'observed'])
  })
})

it('takes an attempt withdrawn before this connection as a whole, and keeps the totals', () => {
  const totals = { provisional: 2, accepted: 0, retained: 0 }
  for (const [tick, attempt] of [[3, 'old'], [4, 'old'], [5, 'new']]) store.handleMessage(frame(tick, { decision: { attempt }, totals }))
  store.handleMessage(message('status', {
    source_id: 'live', attempt: 'old', status: 'withdrawn', first_cursor: null, last_cursor: null, totals: null,
  }))
  expect(store.history.map(row => row.status)).toEqual(['withdrawn', 'withdrawn', 'observed'])
  expect(store.totals).toEqual(totals)
})

describe('one source at a time', () => {
  it('clears every history when the source changes, and none when it is described again', async () => {
    store.isConnected = true
    const app = mount(App)
    const at = (x, tick) => ({ ...hot, grid: { width: 3, height: 1, blocked: [], affordances: [], agents: [{ id: 'agent_0', x, y: 0, color: 'blue' }] },
      offers: [offer('Desk', { arrivals: 3 })], temporal: { time_of_day: 1, interaction_progress: 0.5, agent_age: tick, lifetime_progress: 0.5 } })
    for (const tick of [0, 1, 2]) store.handleMessage(frame(tick, at(tick, tick)))
    store.handleMessage(message('gap', { source_id: 'live', first_cursor: 3, last_cursor: 5, reason: 'The viewer fell behind.' }))
    store.handleMessage(message('episode_end', { ...payments, source_id: 'live', episode: 4, steps: 3, total_reward: 1, reason: 'cap', terminal_id: null,
      measurements: null, events: [], final_meters: {}, affordance_stats: [] }))
    store.handleMessage(source({ retained_range: { first: 0, last: 9 } }))
    const kept = () => [store.history.length, store.alerts.length, store.recentDecisions.length, store.gaps.length, store.agentTrail.length,
      store.episodeHistory.length, store.visibleSummaries.length]
    expect(kept()).toEqual([3, 3, 3, 1, 2, 1, 1])
    await nextTick()
    expect(app.get('[data-gap]').text()).toBe('Missing decisions 3 to 5: The viewer fell behind.')

    store.handleMessage(source({ source_id: 'other', world_id: 'w1', offers: [{ name: 'Desk', label: 'Desk', coordinates: null }] }))
    expect(kept()).toEqual([0, 0, 0, 0, 0, 0, 0])
    expect([store.frame, store.grid, store.transition, store.totals, store.capProgress, store.interactionProgress, store.lastAction]).toEqual(
      Array(7).fill(null)
    )
    expect(store.agentMeters).toEqual({})
    await nextTick()
    expect(app.findAll('[data-decision], .event-item, [data-gap], .trail-dot, [data-episode]')).toHaveLength(0)
    expect(app.get('[data-offer="Desk"] [data-column="arrivals"]').text()).toBe('—')
    app.unmount()
  })

  it('ignores what is still arriving from the source it left', () => {
    store.handleMessage(source({ source_id: 'other' }))
    store.handleMessage(frame(3, hot))
    store.handleMessage(message('gap', { source_id: 'live', first_cursor: 0, last_cursor: 1, reason: 'late' }))
    store.handleMessage(message('status', { source_id: 'live', attempt: 'first', status: 'accepted', first_cursor: 0, last_cursor: 9,
      totals: { provisional: 0, accepted: 7, retained: 0 } }))
    store.handleMessage(message('episode_start', { source_id: 'live', episode: 5, checkpoint_episode: 70, total_episodes: 90 }))
    store.handleMessage(message('episode_end', { ...payments, source_id: 'live', episode: 4, steps: 3, total_reward: 1, reason: 'cap',
      terminal_id: null, measurements: null, events: [], final_meters: {}, affordance_stats: [] }))
    expect([store.frame, store.history, store.gaps, store.totals]).toEqual([null, [], [], null])
    expect([store.episodeHistory, store.episodeSummaries, store.checkpointEpisode]).toEqual([[], [], 0])
  })
})
