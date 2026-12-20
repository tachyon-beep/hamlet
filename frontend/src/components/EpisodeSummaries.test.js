import { beforeEach, describe, expect, it } from 'vitest'
import { mount } from '@vue/test-utils'
import { createPinia, setActivePinia } from 'pinia'
import { useSimulationStore, VIEWER_SCHEMA } from '../stores/simulation'
import EpisodeSummaries from './EpisodeSummaries.vue'
import RewardPanel from './RewardPanel.vue'

const payments = {
  extrinsic_reward: 2, intrinsic_reward: 1, shaping_reward: 0,
  adjustment_reward: -1, composition_reward: 0,
}
const event = {
  world_id: 'w3', actor: 0, world_episode_seq: 4, decision_tick: 9, tick: 10,
  matched: ['saved', 'report_only'], terminal_id: 'saved',
}
const measurements = {
  world_count: 2,
  measure_declarations: {
    health: { better: null, perspective: 'actor' },
    duration: { better: 'lower', perspective: 'actor' },
    deposits: { better: 'higher', perspective: 'bank' },
  },
  aggregates: {
    health: { value: 0, samples: 2, excluded: 0 },
    duration: { value: 10, samples: 1, excluded: 1 },
    deposits: { value: null, samples: 0, excluded: 2 },
  },
  measures: { health: 0, duration: 10, deposits: null },
}
const frame = {
  schema_version: VIEWER_SCHEMA, type: 'state_update', step: 10,
  reward_metric: 'intrinsic', step_reward: 1, cumulative_reward: 4,
  reward: 2, cumulative_total_reward: 8, events: event, ...payments,
  reward_inputs: {
    terms: [
      { id: 'work', ledger: 'extrinsic', value: 2, weight: 1, contribution: 2, fired: true },
      { id: 'rest', ledger: 'shaping', value: 1, weight: 0, contribution: 0, fired: true },
      { id: 'other', ledger: 'extrinsic', value: 0, weight: 1, contribution: 0, fired: false },
    ],
    subtotal: 3, novelty: { fired: true, raw: 2, base_weight: 0.5, base_weighted: 1, weight: 1, scale: 1 },
  },
  interaction: { resolved: 'counter', completed: true, interrupted: 'queue', elapsed_ticks: 3 },
  agent_meters: { agent_0: { meters: {} } }, affordance_stats: [],
  action_masks: [true, false], successor_action_masks: [false, false],
}

describe('episode facts and payment', () => {
  beforeEach(() => setActivePinia(createPinia()))

  it('waits for the first transition without displaying a payment or an undefined tooltip', () => {
    const store = useSimulationStore()
    const warnings = []
    const panel = mount(RewardPanel, {
      props: { transition: store.transition },
      global: { config: { warnHandler: message => warnings.push(message) } },
    })
    expect(panel.get('strong').text()).toBe('—')
    expect(panel.get('strong').attributes('title')).toBeUndefined()
    expect(warnings).toEqual([])
  })

  it('keeps the selected metric, delivered amount, unweighted inputs and signed adjustment distinct', () => {
    const store = useSimulationStore()
    store.handleMessage(frame)
    expect(store.actionMasks).toEqual([true, false])
    expect(store.transition.successorMask).toEqual([false, false])
    const panel = mount(RewardPanel, { props: { transition: store.transition } })
    expect(panel.get('strong').text()).toBe('2')
    for (const item of ['Selected intrinsic · 1 this step · 4 total', 'Adjustment -1', 'shaping · rest · 1 × 0 = 0', 'base weight 0.5',
      'other · inactive', 'counter · 3 ticks', 'Interrupted · queue', 'Stop · saved', 'saved, report_only']) {
      expect(panel.text()).toContain(item)
    }
    expect(panel.text()).not.toMatch(/excellent|critical|poor|%/i)
  })

  it('lists the latest ending first regardless of duration and distinguishes empty readings from zero', () => {
    const store = useSimulationStore()
    const ended = {
      schema_version: VIEWER_SCHEMA, type: 'episode_end', ...payments,
      total_reward: 2, steps: 10, final_meters: {}, affordance_stats: [{ name: 'Desk', count: 4 }],
      measurements, events: [event], reason: 'authored_terminal', terminal_id: 'saved',
    }
    store.handleMessage({ ...ended, episode: 2, steps: 60, reason: 'cap', terminal_id: null, events: [], measurements: null })
    store.handleMessage({ ...ended, episode: 3 })
    const panel = mount(EpisodeSummaries, { props: { summaries: store.visibleSummaries, replay: false } })
    const [latest, earlier] = panel.findAll('[data-episode]')
    expect(latest.text()).toContain('Episode 3')
    for (const item of ['saved', 'report_only', 'health0', 'unranked', '1 included · 1 excluded',
      'depositsNo sample', 'bank · higher', 'Desk ×4']) {
      expect(latest.text()).toContain(item)
    }
    expect(earlier.text()).toContain('cap')
    expect(panel.text()).not.toMatch(/death|survival|failure|success|winner|best/i)
  })

  it('keeps a recorded result separate from live history and clears it on replay restart', () => {
    const store = useSimulationStore()
    store.handleMessage({ schema_version: VIEWER_SCHEMA, type: 'replay_loaded', lane: 3, episode_id: 4, total_steps: 10 })
    const replay = {
      ...frame, mode: 'replay', episode_id: 4, step: 9, measurements,
      replay_metadata: {
        ...payments, current_step: 9, total_steps: 10, total_reward: 2, measurements,
        completion_reason: 'authored_terminal', terminal_id: 'saved', live_transitions: 10, events: [event],
      },
    }
    store.handleMessage(replay)
    expect(store.visibleSummaries[0].measurements).toEqual(measurements)
    expect(store.visibleSummaries[0].ledger.adjustment).toBe(-1)
    expect(store.episodeHistory).toHaveLength(0)
    store.handleMessage({ ...replay, step: 0, replay_metadata: { ...replay.replay_metadata, current_step: 0 } })
    expect(store.visibleSummaries).toHaveLength(0)
  })

  it('refuses old frames before mutating the current episode', () => {
    const store = useSimulationStore()
    store.handleMessage({ ...frame, schema_version: '4.1.0' })
    expect(store.transition).toBeNull()
    expect(store.connectionError.message).toContain(VIEWER_SCHEMA)
  })
})
