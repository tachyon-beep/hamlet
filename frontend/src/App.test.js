import { it, expect } from 'vitest'
import { mount } from '@vue/test-utils'
import { createPinia, setActivePinia } from 'pinia'
import { nextTick } from 'vue'
import App from './App.vue'
import { useSimulationStore } from './stores/simulation'
import { connected, frame, offer, source } from './stores/fixtures'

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
    resolution: { attempted: 'Gate', resolved: 'Bell', fell_through: [{ offer: 'Gate', reason: null }] },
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
