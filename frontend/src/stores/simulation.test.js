/**
 * Wiring test: the store judges a summary from DECLARED meter metadata, not from a
 * hardcoded [0,1] range or a meter's name.
 */
import { describe, it, expect, beforeEach } from 'vitest'
import { setActivePinia, createPinia } from 'pinia'
import { useSimulationStore } from './simulation'
import { connected, frame, message, recording, recordingFrame, source } from './fixtures'

const METERS = [
  { name: 'energy', index: 0, bounds: { min: 0, max: 1 } },
  { name: 'money', index: 1, bounds: { min: 0, max: 999999 } },
  { name: 'heat', index: 2, bounds: { min: 0, max: 10 } },
]

const plain = decimals => ({ kind: 'plain', decimals })
const PRESENTATION = {
  meters: {
    energy: { label: 'Energy', format: plain(2), color: null, critical_below: 0.2, critical_above: null },
    money: { label: 'Money', format: plain(0), color: null, critical_below: null, critical_above: null },
    heat: { label: 'Heat', format: plain(1), color: null, critical_below: null, critical_above: 8 },
  },
  affordances: {},
}

function connect(store, presentation = PRESENTATION) {
  store.handleMessage(connected({ meters: METERS, presentation }))
  store.handleMessage(source())
}

describe('summary meters come from declared metadata', () => {
  beforeEach(() => {
    setActivePinia(createPinia())
  })

  it('lists only meters near a declared critical threshold, formatted honestly', () => {
    const store = useSimulationStore()
    connect(store)
    store.handleMessage(message('episode_end', {
      source_id: 'live',
      episode: 1, steps: 40, total_reward: 1.5, affordance_stats: [],
      final_meters: { energy: 0.05, money: 22.5, heat: 9.2 },
    }))
    const summary = store.episodeSummaries[0]
    const byName = Object.fromEntries(summary.criticalMeters.map(m => [m.name, m]))
    expect(byName.money).toBeUndefined() // no declared threshold → never "critical", whatever its magnitude
    expect(byName.energy.severity).toBe('critical')
    expect(byName.energy.display).toBe('0.05') // not "5%"
    expect(byName.heat.severity).toBe('critical') // past its declared critical_above
    expect(byName.heat.display).toBe('9.2')
    expect(summary.criticalMeters.map(m => m.name)).toEqual(['energy', 'heat']) // furthest past a threshold first
    expect(JSON.stringify(summary)).not.toMatch(/[%$]/)
  })

  it('applies a declared presentation to the summary display', () => {
    const store = useSimulationStore()
    connect(store, { meters: { energy: { label: 'Vigour', format: { kind: 'percent', decimals: 0 }, color: '#0f0', critical_below: 0.2, critical_above: null } }, affordances: {} })
    store.handleMessage(message('episode_end', {
      source_id: 'live',
      episode: 2, steps: 4, total_reward: 0, affordance_stats: [],
      final_meters: { energy: 0.25 },
    }))
    const m = store.episodeSummaries[0].criticalMeters[0]
    expect(m.label).toBe('Vigour')
    expect(m.severity).toBe('low') // within 0.1 of the range above its threshold
    expect(m.display).toBe('25%')
  })

  it('lists nothing without a declared presentation', () => {
    const store = useSimulationStore()
    connect(store, null)
    store.handleMessage(message('episode_end', {
      source_id: 'live',
      episode: 4, steps: 1, total_reward: 0, affordance_stats: [],
      final_meters: { energy: 0.0, heat: 10 },
    }))
    expect(store.episodeSummaries[0].criticalMeters).toEqual([])
  })

  it('renders nothing for meters the server did not describe', () => {
    const store = useSimulationStore()
    store.handleMessage(connected())
    store.handleMessage(source())
    store.handleMessage(message('episode_end', { source_id: 'live', episode: 3, steps: 1, total_reward: 0, affordance_stats: [], final_meters: { energy: 0.0 } }))
    expect(store.episodeSummaries[0].criticalMeters).toEqual([])
  })
})


it('keeps the selected cumulative reward at zero when the last step was nonzero', () => {
  setActivePinia(createPinia())
  const store = useSimulationStore()
  store.handleMessage(source())
  store.handleMessage(frame(0, { cumulative_reward: 2, reward: 2 }))
  store.handleMessage(frame(1, { cumulative_reward: 0, reward: -2 }))
  expect(store.transition.selectedTotal).toBe(0)
})

it('uses the same entry tick for the clock in live play and a recording', () => {
  setActivePinia(createPinia())
  const store = useSimulationStore()
  store.handleMessage(connected({ day_length: 7 }))
  const clock = { events: { decision_tick: 6, tick: 7 }, temporal: { time_of_day: 6, agent_age: 7 } }
  for (const [from, shown] of [[source(), frame(6, clock)], [recording(9), recordingFrame(6, 9, clock)]]) {
    store.handleMessage(from)
    expect(store.temporalEnabled).toBe(false) // No reading yet from this source.
    store.handleMessage(shown)
    expect(store.temporalEnabled).toBe(true)
    expect(store.dayLength).toBe(7)
    expect(store.transition.events.decision_tick).toBe(6)
  }
})

it('replaces live telemetry when a recording supplies the same state_update shape', () => {
  setActivePinia(createPinia())
  const store = useSimulationStore()
  store.handleMessage(source())
  store.handleMessage(frame(20, {
    step_reward: 2, temporal: { time_of_day: 12, interaction_progress: 0.5, agent_age: 20, lifetime_progress: 0.2 },
    entry: { observation: null, q_values: [8], action_masks: [true], epsilon: 0 },
  }))
  store.handleMessage(recording(2))
  store.handleMessage(recordingFrame(0, 2, {
    step_reward: 0, temporal: { time_of_day: 3, interaction_progress: 0.25, agent_age: 1, lifetime_progress: null },
    entry: { observation: null, q_values: [], action_masks: [], epsilon: null },
  }))
  expect(store.transition.selected).toBe(0)
  expect(store.timeOfDay).toBe(3)
  expect(store.interactionProgress).toBe(0.25)
  expect(store.agentAge).toBe(1)
  expect(store.capProgress).toBeNull()
  expect(store.frame.entry.q_values).toEqual([])
  expect(store.frame.entry.action_masks).toEqual([])
  store.handleMessage(recordingFrame(1, 2, {
    step_reward: -1, temporal: { time_of_day: null, interaction_progress: null, agent_age: 2, lifetime_progress: null },
  }))
  expect(store.temporalEnabled).toBe(false)
  expect(store.timeOfDay).toBeNull()
  expect(store.interactionProgress).toBeNull()
  expect(store.agentAge).toBe(2)
  expect(store.transition.selected).toBe(-1)
})
