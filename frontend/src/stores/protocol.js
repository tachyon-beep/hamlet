/**
 * Viewer protocol 7.1.0. The one place the viewer states what crosses the WebSocket.
 *
 * Every message is JSON with `type` and `protocol`. The viewer refuses any other version and any
 * message without its required fields before it changes what is on screen. A restricted view can
 * leave out other fields, or send null for them. The viewer then says the reading was not supplied.
 * Where a list can be null, null means withheld and an empty list means there is none.
 *
 * source        what this connection follows. First message, and again on every change.
 *   offers: [{ name, label, coordinates: number[] | null }] | null
 *                                                             every deployed offer
 *   dependencies: [{ variable, writer, kind, reads: [variable] }] | null
 *                                                             declared possibilities, never causes. `reads`: what
 *                                                             the writer reads to decide or to work out this value
 *   retained_range: { first, last } | null                    for a recording, its first and last frame
 *   worlds: [world_id]                                        the worlds this connection can follow
 *   playback: { paused, speed }                               the state of this connection
 *   ended: null | 'complete' | 'unknown' | 'unrecorded'       see SOURCE_ENDINGS. A recording is always complete.
 * state_update  one decision.
 *   decision: { run_id, level, world_id, world_episode, actor, tick, attempt, status, optimizer_updates, stage }
 *                                                             stage: the author's name, or null
 *   entry: { observation: [{ name, value }], action_masks, q_values, epsilon, position }
 *                                                             what the actor had when it chose
 *   successor: { observation: [{ name, value }], action_masks, position }
 *                                                             what the choice led to
 *   observation[].name: type[entity].feature                  type[slot].feature in a restricted view, where the
 *                                                             name would tell of something the actor has not observed
 *   position: number[] | null                                 at any rank, with or without a map
 *   resolution: { attempted: 'INTERACT' | null, resolved: name | null,
 *                 fell_through: [{ offer, reason: string | null }] | null }
 *                                                             null: the source or the view does not say
 *   offers: [{ name, available, occupied_ticks, arrivals, uncounted, interaction_ticks, interruptions, completions }]
 *                                                             uncounted: why occupied_ticks and arrivals are null, or null
 *   totals: { provisional, accepted, retained }               delivered payment of the followed world in its
 *                                                             current episode. Each decision counts once, in one of them.
 *   grid.blocked, substrate.blocked: [[x, y]] | null          the walls
 *   grid.affordances: [{ type, icon, x, y }] | null           the offers on the map, or only those the actor observes
 *   events.matched: [id] | null
 *   and these fields of 5.0.0: last_action, grid, substrate, agent_meters, temporal, events, interaction,
 *   active_effects, measurements, reward, cumulative_total_reward, reward_metric, step_reward,
 *   cumulative_reward, *_reward components, reward_inputs, checkpoint_episode, total_episodes,
 *   and for a recording episode_id and replay_metadata.
 * status        an attempt changed standing. Applies to its decisions from first_cursor to last_cursor.
 *   world_episode: the episode the attempt played
 *   reason: why it was withdrawn, see DISCARD_REASONS. Null for any other standing and in a restricted view.
 *   totals: as above, recomputed for the new standing. Null cursors and totals: the attempt was withdrawn
 *   before this connection began, or an earlier source showed it.
 * episode_start, episode_end  name their source_id. episode_end.events: a list, or null.
 * gap           decisions this connection will not receive. Null cursors: earlier withdrawn attempts exist
 *               that no status message lists.
 * refused       a command the server did not carry out.
 * save_refused  the latest save cannot be served, so policy play keeps the policy it has. Sent once for each
 *               such save, and to a new connection while it stands. A model_loaded ends it.
 *   model, episode                                          as in model_loaded. Null when the file's name does not say.
 *   reason                                                  null in a restricted view, which gets no model either
 *
 * A server that stops closes the connection with one of STOP_CODES.
 */
export const VIEWER_PROTOCOL = '7.1.0'

export const SOURCE_KINDS = {
  training: 'Training',
  checkpoint: 'Checkpoint play',
  fresh_policy: 'Fresh policy',
  recording: 'Recording',
}

export const STANDINGS = {
  observed: 'Observed. The learner has not accepted this batch.',
  accepted: 'Accepted. No save holds it yet.',
  retained: 'Retained by a save.',
  withdrawn: 'Withdrawn. It counts towards no total.',
}

/** Why training discarded an attempt, to follow "was discarded". */
export const DISCARD_REASONS = {
  crash: 'when training crashed',
  failure: 'when training failed',
  shutdown: 'when training was stopped',
  rewind: 'when training went back to an earlier save',
}

/** Why no further decision will come. None changes the standing of a decision already received. */
export const SOURCE_ENDINGS = {
  complete: 'Complete. No further decision will come.',
  unknown: 'The trainer stopped without saying how its work ended. The next launch settles whether that work is kept.',
  unrecorded: 'Training goes on, but its decisions are no longer recorded. None will be shown here.',
}

/** WebSocket close codes of a server that is going away or restarting. */
export const STOP_CODES = [1001, 1012]

/** Fields without which a message cannot be placed. */
export const REQUIRED_FIELDS = {
  source: ['source_id', 'kind', 'run_id', 'level', 'world_id', 'lane', 'view', 'withheld', 'offers', 'dependencies', 'retained_range', 'worlds',
    'playback', 'ended'],
  state_update: ['source_id', 'cursor', 'latest_cursor', 'decision'],
  status: ['source_id', 'attempt', 'status', 'world_episode', 'reason', 'first_cursor', 'last_cursor', 'totals'],
  gap: ['source_id', 'first_cursor', 'last_cursor', 'reason'],
  refused: ['command', 'reason'],
  save_refused: ['episode', 'reason'],
  // Messages kept from 5.0.0.
  connected: ['meters', 'presentation', 'action_labels', 'day_length'],
  episode_start: ['source_id'],
  episode_end: ['source_id'],
  model_loaded: [],
  auto_checkpoint_mode: ['enabled'],
  recordings_list: ['recordings'],
}

/** Fields a nested object of a message must carry. */
export const REQUIRED_PARTS = {
  source: { playback: ['paused', 'speed'] },
  state_update: { decision: ['run_id', 'level', 'world_id', 'world_episode', 'actor', 'tick', 'attempt', 'status'] },
}

/** Why the viewer cannot use a message, or null. */
export function messageFault(message) {
  if (message.protocol !== VIEWER_PROTOCOL) {
    return `Expected ${VIEWER_PROTOCOL}. Received ${message.protocol ?? 'an unversioned message'}.`
  }
  const required = REQUIRED_FIELDS[message.type]
  if (!required) return null // The store reports a type it does not handle. It changes nothing.
  const missing = required.filter(name => !(name in message))
  for (const [part, names] of Object.entries(REQUIRED_PARTS[message.type] ?? {})) {
    missing.push(...names.filter(name => !(name in (message[part] ?? {}))).map(name => `${part}.${name}`))
  }
  return missing.length ? `Message ${message.type} lacks ${missing.join(', ')}.` : null
}

/** One attempt at one logical decision. */
export function attemptKey(decision) {
  const identity = ['run_id', 'level', 'world_id', 'world_episode', 'actor', 'tick', 'attempt']
  return JSON.stringify(identity.map(name => decision[name]))
}

/**
 * Commands. Each affects only this connection, except the three kept from 5.0.0:
 * list_recordings, refresh_checkpoint and toggle_auto_checkpoint.
 */
export const commands = {
  follow: target => ({ command: 'follow', ...target }), // { kind, world_id }, and episode for a recording
  pause: () => ({ command: 'pause' }),
  resume: () => ({ command: 'resume' }),
  step: () => ({ command: 'step' }),
  seek: cursor => ({ command: 'seek', cursor }),
  speed: value => ({ command: 'speed', value }),
  listRecordings: () => ({ command: 'list_recordings' }),
  refreshCheckpoint: () => ({ command: 'refresh_checkpoint' }),
  toggleAutoCheckpoint: () => ({ command: 'toggle_auto_checkpoint' }),
}
