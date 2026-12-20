/**
 * Wiring test: the store judges a summary from DECLARED meter metadata, not from a
 * hardcoded [0,1] range or a meter's name.
 */
import { describe, it, expect, beforeEach } from 'vitest'
import { setActivePinia, createPinia } from 'pinia'
import { useSimulationStore, VIEWER_SCHEMA } from './simulation'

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
  store.handleMessage({ schema_version: VIEWER_SCHEMA, type: 'connected', meters: METERS, presentation })
}

describe('summary meters come from declared metadata', () => {
  beforeEach(() => {
    setActivePinia(createPinia())
  })

  it('lists only meters near a declared critical threshold, formatted honestly', () => {
    const store = useSimulationStore()
    connect(store)
    store.handleMessage({
      schema_version: VIEWER_SCHEMA, type: 'episode_end', episode: 1, steps: 40, total_reward: 1.5, affordance_stats: [],
      final_meters: { energy: 0.05, money: 22.5, heat: 9.2 },
    })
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
    store.handleMessage({
      schema_version: VIEWER_SCHEMA, type: 'episode_end', episode: 2, steps: 4, total_reward: 0, affordance_stats: [],
      final_meters: { energy: 0.25 },
    })
    const m = store.episodeSummaries[0].criticalMeters[0]
    expect(m.label).toBe('Vigour')
    expect(m.severity).toBe('low') // within 0.1 of the range above its threshold
    expect(m.display).toBe('25%')
  })

  it('lists nothing without a declared presentation', () => {
    const store = useSimulationStore()
    connect(store, null)
    store.handleMessage({
      schema_version: VIEWER_SCHEMA, type: 'episode_end', episode: 4, steps: 1, total_reward: 0, affordance_stats: [],
      final_meters: { energy: 0.0, heat: 10 },
    })
    expect(store.episodeSummaries[0].criticalMeters).toEqual([])
  })

  it('renders nothing for meters the server did not describe', () => {
    const store = useSimulationStore()
    store.handleMessage({ schema_version: VIEWER_SCHEMA, type: 'connected', meters: [], presentation: null })
    store.handleMessage({ schema_version: VIEWER_SCHEMA, type: 'episode_end', episode: 3, steps: 1, total_reward: 0, affordance_stats: [], final_meters: { energy: 0.0 } })
    expect(store.episodeSummaries[0].criticalMeters).toEqual([])
  })
})


it('keeps the selected cumulative reward at zero when the last step was nonzero', () => {
  setActivePinia(createPinia())
  const store = useSimulationStore()
  store.handleMessage({ schema_version: VIEWER_SCHEMA, type: 'state_update', step: 1, cumulative_reward: 2, reward: 2 })
  store.handleMessage({ schema_version: VIEWER_SCHEMA, type: 'state_update', step: 2, cumulative_reward: 0, reward: -2 })
  expect(store.cumulativeReward).toBe(0)
})

it('uses the same entry tick for the clock in checkpoint play and replay', () => {
  setActivePinia(createPinia())
  const store = useSimulationStore()
  store.handleMessage({ schema_version: VIEWER_SCHEMA, type: 'connected', day_length: 7, mode: 'replay' })
  for (const [mode, step] of [['live', 7], ['replay', 6]]) {
    store.handleMessage({
      schema_version: VIEWER_SCHEMA, type: 'state_update', mode, step,
      events: { decision_tick: 6, tick: 7 }, temporal: { time_of_day: 6, agent_age: 7 },
    })
    expect(store.temporalEnabled).toBe(true)
    expect(store.dayLength).toBe(7)
    expect(store.transition.events.decision_tick).toBe(6)
  }
  store.handleMessage({ schema_version: VIEWER_SCHEMA, type: 'episode_start', episode: 2 })
  expect(store.temporalEnabled).toBe(false)
})

it('replaces live telemetry when replay supplies the same state_update shape', () => {
  setActivePinia(createPinia())
  const store = useSimulationStore()
  store.handleMessage({
    schema_version: VIEWER_SCHEMA, type: 'state_update', step: 20, step_reward: 2,
    temporal: { time_of_day: 12, interaction_progress: 0.5, agent_age: 20, lifetime_progress: 0.2 },
    q_values: [8], action_masks: [true],
  })
  store.handleMessage({
    schema_version: VIEWER_SCHEMA, type: 'state_update', mode: 'replay', step: 0, step_reward: 0,
    temporal: { time_of_day: 3, interaction_progress: 0.25, agent_age: 1, lifetime_progress: null },
    q_values: [], action_masks: [],
  })
  expect(store.stepReward).toBe(0)
  expect(store.timeOfDay).toBe(3)
  expect(store.interactionProgress).toBe(0.25)
  expect(store.agentAge).toBe(1)
  expect(store.lifetimeProgress).toBeNull()
  expect(store.qValues).toEqual([])
  expect(store.actionMasks).toEqual([])
  store.handleMessage({
    schema_version: VIEWER_SCHEMA, type: 'state_update', mode: 'replay', step: 1, step_reward: -1,
    temporal: { time_of_day: null, interaction_progress: null, agent_age: 2, lifetime_progress: null },
    q_values: [], action_masks: [],
  })
  expect(store.temporalEnabled).toBe(false)
  expect(store.timeOfDay).toBeNull()
  expect(store.interactionProgress).toBeNull()
  expect(store.agentAge).toBe(2)
  expect(store.stepReward).toBe(-1)
})
