import { beforeEach, describe, expect, it } from 'vitest'
import { mount } from '@vue/test-utils'
import { createPinia, setActivePinia } from 'pinia'
import { useSimulationStore } from '../stores/simulation'
import * as protocol from '../stores/fixtures'
import { VIEWER_PROTOCOL } from '../stores/protocol'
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
const frame = protocol.frame(9, {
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
  entry: { observation: null, action_masks: [true, false], q_values: [1, 0], epsilon: 0 },
  successor: { observation: null, action_masks: [false, false] },
})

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
    store.handleMessage(protocol.source())
    store.handleMessage(frame)
    expect(store.frame.entry.action_masks).toEqual([true, false])
    expect(store.frame.successor.action_masks).toEqual([false, false])
    const panel = mount(RewardPanel, { props: { transition: store.transition } })
    expect(panel.get('strong').text()).toBe('2')
    for (const item of ['Selected intrinsic · 1 this step · 4 total', 'Adjustment -1', 'shaping · rest · 1 × 0 = 0', 'base weight 0.5',
      'other · inactive', 'counter · 3 ticks', 'Interrupted · queue', 'Stop · saved', 'saved, report_only']) {
      expect(panel.text()).toContain(item)
    }
    expect(panel.text()).not.toMatch(/excellent|critical|poor|%/i)
    const quiet = { ...store.transition, events: { ...event, matched: [], terminal_id: null } }
    expect(mount(RewardPanel, { props: { transition: quiet } }).text()).not.toContain('Events')
  })

  it('lists the latest ending first regardless of duration and distinguishes empty readings from zero', () => {
    const store = useSimulationStore()
    store.handleMessage(protocol.source())
    const ended = {
      type: 'episode_end', protocol: VIEWER_PROTOCOL, source_id: 'live', ...payments,
      total_reward: 2, steps: 10, final_meters: {}, affordance_stats: [{ name: 'Desk', count: 4 }],
      measurements, events: [event], reason: 'authored_terminal', terminal_id: 'saved',
    }
    store.handleMessage({ ...ended, episode: 2, steps: 60, reason: 'cap', terminal_id: null, events: [], measurements: null })
    store.handleMessage({ ...ended, episode: 3 })
    const panel = mount(EpisodeSummaries, { props: { summaries: store.visibleSummaries, replay: false } })
    const [latest, earlier] = panel.findAll('[data-episode]')
    expect(latest.text()).toContain('Episode 3')
    for (const item of ['saved', 'report_only', 'health0', 'unranked', '1 included · 1 excluded',
      'depositsNo sample', 'bank · higher', 'Interaction ticks · Desk ×4']) {
      expect(latest.text()).toContain(item)
    }
    expect(earlier.text()).toContain('cap')
    expect(earlier.text()).not.toContain('not supplied') // An empty list is a fact.
    store.handleMessage({ ...ended, episode: 4, terminal_id: null, reason: 'cap', events: null, measurements: null })
    store.handleMessage({ ...ended, episode: 5, events: [{ ...event, matched: null }] })
    const later = mount(EpisodeSummaries, { props: { summaries: store.visibleSummaries, replay: false } })
    const [unnamed, withheld] = later.findAll('[data-episode]')
    expect(withheld.text()).toContain('Events are not supplied.')
    expect(unnamed.text()).toContain('tick 10 · not supplied')
    expect(panel.text()).not.toMatch(/death|survival|failure|success|winner|best/i)
  })

  it('rounds what it shows and keeps the exact amounts in tooltips', () => {
    const store = useSimulationStore()
    const exact = 32.419737339019775
    store.handleMessage(protocol.source())
    store.handleMessage({
      ...frame, reward_inputs: {
        terms: [{ id: 'work', ledger: 'extrinsic', value: exact, weight: 0.1 + 0.2, contribution: 9.725921201705933, fired: true }],
        subtotal: exact, novelty: { ...frame.reward_inputs.novelty, raw: exact, base_weighted: exact },
      },
    })
    store.handleMessage({
      type: 'episode_end', protocol: VIEWER_PROTOCOL, source_id: 'live', ...payments, episode: 3, total_reward: exact, steps: 10,
      final_meters: {}, affordance_stats: [], events: [], reason: 'cap', terminal_id: null,
      measurements: {
        ...measurements, measures: { ...measurements.measures, health: exact },
        aggregates: { ...measurements.aggregates, health: { value: exact / 3, samples: 2, excluded: 0 } },
      },
    })
    const summary = mount(EpisodeSummaries, { props: { summaries: store.visibleSummaries, replay: false } })
    expect(summary.text()).toContain('Delivered 32.4197')
    expect(summary.text()).toContain('health10.8066')
    expect(summary.text()).toContain('This world · 32.4197')
    expect(summary.find(`[title="${exact}"]`).text()).toBe('Delivered 32.4197')
    const inputs = mount(RewardPanel, { props: { transition: store.transition } })
    expect(inputs.text()).toContain('32.41974 × 0.3 = 9.725921')
    for (const panel of [summary, inputs]) expect(panel.text()).not.toMatch(/\d\.\d{7}/)
  })

  it('keeps a recorded result separate from live history and clears it on replay restart', () => {
    const store = useSimulationStore()
    store.handleMessage(protocol.recording(10, { lane: 3 }))
    const at = index => ({
      ...frame, source_id: 'recorded', cursor: index, decision: protocol.decision(index), episode_id: 4, measurements,
      completion_reason: index === 9 ? 'authored_terminal' : null, terminal_id: index === 9 ? 'saved' : null,
      offers: [protocol.offer('Desk', { interaction_ticks: 4, completions: 0 })],
      replay_metadata: {
        ...payments, adjustment_reward: -3, current_step: index, total_steps: 10, total_reward: 2, measurements,
        completion_reason: 'authored_terminal', terminal_id: 'saved', live_transitions: 10, events: [{ ...event, tick: 3 }, event],
      },
    })
    store.handleMessage(at(9))
    expect(store.visibleSummaries[0].measurements).toEqual(measurements)
    expect(store.visibleSummaries[0].events.map(row => row.tick)).toEqual([3, 10]) // The whole episode's.
    expect(store.visibleSummaries[0].ledger.adjustment).toBe(-3) // The episode's, not the last step's.
    expect(store.visibleSummaries[0].interactionTicks).toEqual([{ name: 'Desk', count: 4 }])
    expect(store.episodeHistory).toHaveLength(0)
    store.handleMessage(at(0))
    expect(store.visibleSummaries).toHaveLength(0)
  })

  it('refuses old frames before mutating the current episode', () => {
    for (const version of [{ protocol: '5.0.0' }, { protocol: undefined, schema_version: '5.0.0' }]) {
      setActivePinia(createPinia())
      const store = useSimulationStore()
      store.handleMessage(protocol.source())
      store.handleMessage({ ...frame, ...version })
      expect(store.transition).toBeNull()
      expect(store.connectionError.message).toContain(VIEWER_PROTOCOL)
    }
  })

  it('refuses a message without the fields that place it', () => {
    const store = useSimulationStore()
    store.handleMessage(protocol.source())
    store.handleMessage({ ...frame, decision: { ...frame.decision, attempt: undefined, tick: 9 } })
    expect(store.frame).not.toBeNull() // A present field may be empty.
    const { attempt, ...unplaced } = frame.decision
    store.handleMessage({ ...frame, decision: unplaced })
    expect(store.connectionError.message).toContain('decision.attempt')
    const { ended, ...endless } = protocol.source()
    store.handleMessage(endless)
    expect(store.connectionError.message).toContain('lacks ended')
    const { world_episode, reason, ...unexplained } = protocol.status('first', 'withdrawn')
    store.handleMessage(unexplained)
    expect(store.connectionError.message).toContain('lacks world_episode, reason')
    store.handleMessage(protocol.source({ playback: { paused: false } }))
    expect(store.connectionError.message).toContain('playback.speed')
  })
})
