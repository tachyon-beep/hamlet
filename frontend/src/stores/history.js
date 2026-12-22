/**
 * What this viewer received from one source, one record for each attempt at a decision.
 *
 * Records are keyed by decision identity. Arrival time, playback speed and repeated labels never
 * decide what counts. All functions return new arrays and leave their input alone.
 */
import { attemptKey } from './protocol'

export const HISTORY_LIMIT = 1000

/** Add a record, or replace the one with its key. A repeat keeps a cleared alert log cleared. */
export function remember(records, record) {
  const known = records.findIndex(row => row.key === record.key)
  if (known >= 0) {
    const next = records.slice()
    next[known] = { ...record, alertsCleared: records[known].alertsCleared }
    return next
  }
  const next = [...records, record]
  if (records.length && records[records.length - 1].cursor > record.cursor) next.sort((a, b) => a.cursor - b.cursor)
  // Drop from the far end, so a seek to an old decision keeps the decision it displays.
  if (next.length > HISTORY_LIMIT) next.splice(next[0] === record ? -1 : 0, 1)
  return next
}

export function makeRecord(message, alerts) {
  const { decision } = message
  const agent = message.grid?.agents?.[0]
  return {
    key: attemptKey(decision),
    cursor: message.cursor,
    episode: decision.world_episode,
    tick: decision.tick,
    stage: decision.stage ?? null,
    attempt: decision.attempt,
    status: decision.status,
    action: message.last_action ?? null,
    delivered: message.reward ?? null,
    resolution: message.resolution ?? null,
    interaction: message.interaction ?? null,
    position: agent ? { x: agent.x, y: agent.y } : null,
    alerts,
    alertsCleared: false,
  }
}

/** Apply a `status` message to the decisions it names. Null cursors name the whole attempt. */
export function restate(records, { attempt, status, first_cursor: first, last_cursor: last }) {
  return records.map(row =>
    row.attempt === attempt && (first === null || (row.cursor >= first && row.cursor <= last)) ? { ...row, status } : row
  )
}

/** Whether another attempt at a discarded episode is among the records: null, 'open' or 'passed' by a later episode. */
export function replayOf(records, { attempt, episode }) {
  const others = records.filter(row => row.attempt !== attempt && row.status !== 'withdrawn' && row.episode >= episode)
  if (!others.length) return null
  return others.some(row => row.episode > episode) ? 'passed' : 'open'
}

export function clearAlerts(records) {
  return records.map(row => ({ ...row, alertsCleared: true }))
}

/** Up to two earlier distinct positions in the displayed attempt's episode, oldest first. */
export function trail(records, key) {
  const end = records.findIndex(row => row.key === key)
  if (end < 0 || !records[end].position) return []
  const here = records[end]
  const path = []
  for (const row of records.slice(0, end + 1)) {
    if (row.episode !== here.episode || row.status === 'withdrawn' || !row.position) continue
    const last = path[path.length - 1]
    if (!last || last.x !== row.position.x || last.y !== row.position.y) path.push(row.position)
  }
  return path.slice(-3, -1)
}
