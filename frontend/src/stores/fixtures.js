/** Viewer protocol messages for tests, in the shapes `protocol.js` states. */
import { VIEWER_PROTOCOL } from './protocol'

export const message = (type, fields) => ({ type, protocol: VIEWER_PROTOCOL, ...fields })

export const connected = (fields = {}) => message('connected', {
  meters: [], presentation: null, action_labels: {}, day_length: null, ...fields,
})

export const source = (fields = {}) => message('source', {
  source_id: 'live', kind: 'training', run_id: 'run-a', level: 'L0', world_id: 'w0', lane: 0, view: 'operator',
  withheld: false, offers: [], dependencies: [], retained_range: null, worlds: ['w0', 'w1', 'w2', 'w3'],
  playback: { paused: false, speed: 1 }, ended: null, ...fields,
})

export const decision = (tick, fields = {}) => ({
  run_id: 'run-a', level: 'L0', world_id: 'w0', world_episode: 4, actor: 0, tick,
  attempt: 'first', status: 'observed', optimizer_updates: 12, stage: null, ...fields,
})

/** One decision at `tick`. The cursor equals the tick unless stated. */
export function frame(tick, fields = {}) {
  const { decision: identity = {}, ...rest } = fields
  return message('state_update', {
    source_id: 'live', cursor: tick, latest_cursor: tick, decision: decision(tick, identity),
    entry: { observation: [{ name: 'heat', value: 0.5 }], action_masks: [true, true], q_values: [0.25, -0.5], epsilon: 0.1, position: null },
    successor: { observation: [{ name: 'heat', value: 0.75 }], action_masks: [true, true], position: null },
    resolution: { attempted: null, resolved: null, fell_through: [] },
    offers: [], totals: { provisional: 0, accepted: 0, retained: 0 },
    last_action: 0, grid: null, agent_meters: { agent_0: { meters: {} } }, temporal: null,
    reward: 0, reward_metric: 'total', step_reward: 0, cumulative_reward: 0, cumulative_total_reward: 0,
    extrinsic_reward: 0, intrinsic_reward: 0, shaping_reward: 0, adjustment_reward: 0, composition_reward: 0,
    events: null, interaction: null, reward_inputs: null, measurements: null,
    ...rest,
  })
}

/** An attempt that changed standing. Null cursors and totals unless stated: it was withdrawn before this connection. */
export const status = (attempt, standing, fields = {}) => message('status', {
  source_id: 'live', attempt, status: standing, world_episode: 4, reason: null,
  first_cursor: null, last_cursor: null, totals: null, ...fields,
})

export const offer = (name, fields = {}) => ({
  name, available: true, occupied_ticks: 0, arrivals: 0, uncounted: null, interaction_ticks: 0, interruptions: 0, completions: 0, ...fields,
})

export const payments = {
  extrinsic_reward: 0, intrinsic_reward: 0, shaping_reward: 0, adjustment_reward: 0, composition_reward: 0,
}

/** The same decision as a participant receives it: no scores, terms, stage or refusals, and no field for some of them. */
export function participantFrame(tick, fields = {}) {
  const { decision: identity = {}, ...rest } = fields
  const shown = frame(tick, {
    decision: { optimizer_updates: null, stage: null, ...identity },
    entry: { observation: [{ name: 'heat', value: 0.5 }], action_masks: [true, true], q_values: null, epsilon: null, position: null },
    completion_reason: null, terminal_id: null, ...rest,
  })
  for (const name of ['reward_inputs', 'measurements', ...Object.keys(payments)]) delete shown[name]
  return shown
}

/** A recording of `total` frames, positioned at `index`. */
export function recordingFrame(index, total, fields = {}) {
  return frame(index, {
    source_id: 'recorded', episode_id: 9, latest_cursor: total - 1, terminal_id: null,
    completion_reason: index + 1 === total ? 'cap' : null,
    decision: { world_episode: 9, status: 'retained' },
    replay_metadata: {
      ...payments, total_steps: total, current_step: index, completion_reason: 'cap', terminal_id: null,
      live_transitions: total, total_reward: 0, measurements: null, events: [],
    },
    ...fields,
  })
}

export const recording = (total, fields = {}) => source({
  source_id: 'recorded', kind: 'recording', lane: 2, retained_range: { first: 0, last: total - 1 }, ended: 'complete', ...fields,
})
