import { it, expect } from 'vitest'
import { mount } from '@vue/test-utils'
import { createPinia, setActivePinia } from 'pinia'
import { nextTick } from 'vue'
import App from './App.vue'
import { useSimulationStore } from './stores/simulation'
import { connected, frame, offer, participantFrame, recording, recordingFrame, source } from './stores/fixtures'

it('shows a mapless decision with its recorded target, positions as numbers and possible causes', async () => {
  setActivePinia(createPinia())
  const store = useSimulationStore()
  const app = mount(App)
  store.isConnected = true
  store.handleMessage(source({
    offers: [{ name: 'Gate', label: 'Gate', coordinates: [1, 2, 3, 4] }, { name: 'Bell', label: 'Bell', coordinates: [1, 2, 3, 4] }],
    dependencies: [{ variable: 'heat', writer: 'Bell', kind: 'affordance' }],
  }))
  store.handleMessage(connected({
    meters: [{ name: 'heat', index: 0, bounds: { min: 0, max: 1 } }], action_labels: { 0: 'USE' },
    substrate: { kind: 'gridnd', rank: 4 },
  }))
  store.handleMessage(frame(0, {
    agent_meters: { agent_0: { meters: { heat: 0.5 } } },
    entry: { observation: null, action_masks: [true], q_values: [0], epsilon: 0, position: [4, 3, 2, 1] },
    resolution: { attempted: 'INTERACT', resolved: 'Bell', fell_through: [{ offer: 'Gate', reason: null }] },
    offers: [offer('Gate'), offer('Bell', { interaction_ticks: 1 })],
  }))
  await nextTick()
  expect(app.find('.grid-svg').exists()).toBe(false)
  expect(app.findAll('[data-offer] [data-column="position"]').map(cell => cell.text())).toEqual(['(1, 2, 3, 4)', '(1, 2, 3, 4)'])
  expect(app.get('[data-position]').text()).toBe('Chosen at: (4, 3, 2, 1)')
  expect(app.get('.offers .target').attributes('data-offer')).toBe('Bell')
  expect(app.get('[data-resolved]').text()).toBe('Target used: Bell')
  expect(app.get('[data-decision="0"]').text()).toContain('→ Bell')
  expect(app.get('[data-writer]').text()).toBe('Bell (affordance)')
  store.handleMessage(frame(1, { grid: { width: 1, height: 1, blocked: [], affordances: [], agents: [] } }))
  await nextTick()
  expect(app.find('[data-position]').exists()).toBe(false)
  app.unmount()
})

const opened = message => {
  setActivePinia(createPinia())
  const store = useSimulationStore()
  store.isConnected = true
  store.handleMessage(message)
  store.handleMessage(connected({ action_labels: { 0: 'WAIT', 1: 'USE' } }))
  return { store, app: mount(App) }
}

it('shows an operator the stage each decision was collected in, across a change between batches', async () => {
  const { store, app } = opened(source())
  store.handleMessage(frame(0, { cursor: 7, decision: { world_episode: 4, stage: 'near' } }))
  await nextTick()
  expect(app.get('[data-decision-identity]').text()).toContain('practice stage near')
  store.handleMessage(frame(0, { cursor: 8, decision: { world_episode: 5, attempt: 'second', stage: 'far' } }))
  await nextTick()
  expect(app.get('[data-decision-identity]').text()).toContain('practice stage far')
  expect(app.findAll('[data-decision] .tick').map(row => row.text())).toEqual([
    'Episode 5 · tick 0 · practice stage far', 'Episode 4 · tick 0 · practice stage near',
  ])
  app.unmount()
})

it('shows a participant what it was sent, and nothing about a stage or a missing number', async () => {
  const { store, app } = opened(source({ view: 'participant', withheld: true, worlds: ['w0'] }))
  for (const world_episode of [4, 5]) {
    store.handleMessage(participantFrame(0, {
      cursor: world_episode, reward: 1.5, cumulative_total_reward: 1.5, last_action: 1, decision: { world_episode },
      resolution: { attempted: 'INTERACT', resolved: 'Bell', fell_through: [] },
      offers: [offer('Bell', { available: null, interaction_ticks: 2 })],
    }))
  }
  await nextTick()
  expect(app.findAll('[data-decision]')).toHaveLength(2)
  expect(app.get('[data-offer="Bell"] [data-column="interaction_ticks"]').text()).toBe('2')
  expect(app.get('.payment').text()).toContain('This view does not supply the parts of the payment.')
  expect(app.html()).not.toMatch(/stage|undefined|NaN|"null"/i)
  app.unmount()
})

it('gives a participant the result of a recording from its final frame', async () => {
  const { store, app } = opened(recording(2, { view: 'participant', withheld: true }))
  const last = { source_id: 'recorded', episode_id: 9, latest_cursor: 1, cumulative_total_reward: 2.5 }
  store.handleMessage(participantFrame(0, last))
  await nextTick()
  expect(app.get('.summaries').text()).toContain('The result appears on the final frame.')
  const events = { world_id: 'w0', actor: 0, tick: 2, matched: [] }
  store.handleMessage(participantFrame(1, { ...last, completion_reason: 'cap', events }))
  await nextTick()
  expect(app.get('[data-episode]').text()).not.toContain('actor') // A cap is no event.
  expect(app.get('[data-episode]').text()).toMatch(/Episode 9\s*2 steps\s*cap\s*Delivered 2.5/)
  expect(app.html()).not.toMatch(/undefined|NaN/)
  store.handleMessage(recordingFrame(0, 2))
  await nextTick()
  expect(app.find('[data-episode]').exists()).toBe(false)
  app.unmount()
})
