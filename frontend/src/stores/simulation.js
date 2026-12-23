import { defineStore } from 'pinia'
import { ref, shallowRef, computed } from 'vue'
import { criticalMargin, criticalNote, formatMeterValue, isMeterCritical, meterLabel } from '../utils/formatting'
import { attemptKey, commands, messageFault, STOP_CODES } from './protocol'
import { clearAlerts, makeRecord, remember, replayOf, restate, trail } from './history'

/** Fraction of the declared range inside a critical threshold that still reads as 'low'. */
const LOW_MARGIN = 0.1

function ledger(message, delivered) {
  return {
    delivered,
    extrinsic: message.extrinsic_reward,
    intrinsic: message.intrinsic_reward,
    shaping: message.shaping_reward,
    adjustment: message.adjustment_reward,
    rounding: message.composition_reward,
  }
}

export const useSimulationStore = defineStore('simulation', () => {
  // WebSocket connection
  const ws = ref(null)
  const isConnected = ref(false)
  const reconnectAttempts = ref(0)
  const maxReconnectAttempts = 10
  const reconnectDelay = 3000 // ms
  const manualDisconnect = ref(false) // Track if user manually disconnected

  // ✅ Connection states for UI feedback
  const isConnecting = ref(false)
  const connectionError = ref(null)
  // The server stopped after its source had ended. What it sent stays on screen.
  const serverStopped = ref(false)

  // What this connection follows, as the last `source` message describes it.
  const source = shallowRef(null)
  const sourceKind = computed(() => source.value?.kind ?? null)
  const watching = ref(null) // The last source that was not a recording, to return to.
  // This connection's playback, as the server reports it. Null before the first source.
  const paused = computed(() => source.value?.playback.paused ?? null)
  const speed = computed(() => source.value?.playback.speed ?? null)

  // The displayed decision, exactly as its state_update carried it.
  const frame = shallowRef(null)
  const history = shallowRef([])
  const gaps = shallowRef([])
  // Attempts that training discarded, once each, in the order they were reported.
  const withdrawn = shallowRef([])
  const unlistedDiscards = ref(false) // The server knows of more than it reports.
  const discards = computed(() => withdrawn.value.map(row => ({ ...row, replay: replayOf(history.value, row) })))
  const totals = shallowRef(null) // The server's latest. A status message recomputes them.

  const decision = computed(() => frame.value?.decision ?? null)
  const displayed = computed(() => {
    if (!frame.value) return null
    const key = attemptKey(frame.value.decision)
    return history.value.find(row => row.key === key) ?? null
  })
  // Decisions up to the displayed one, newest first.
  const recentDecisions = computed(() =>
    frame.value ? history.value.filter(row => row.cursor <= frame.value.cursor).reverse() : []
  )
  const agentTrail = computed(() => (displayed.value ? trail(history.value, displayed.value.key) : []))
  const alerts = computed(() =>
    history.value.filter(row => !row.alertsCleared).flatMap(row =>
      row.alerts.map(alert => ({
        ...alert,
        id: `${row.key}/${alert.name}`,
        cursor: row.cursor,
        episode: row.episode,
        tick: row.tick,
        withdrawn: row.status === 'withdrawn',
      }))
    )
  )

  const currentEpisode = computed(() => decision.value?.world_episode ?? null)
  const currentStep = computed(() => decision.value?.tick ?? null)
  const lastAction = ref(null)

  // Checkpoint progress (for checkpoint play)
  const checkpointEpisode = ref(null)
  const checkpointTotalEpisodes = ref(null)
  // The save the server could not serve: { model, episode, reason }. Null while the policy in use is the latest.
  const refusedSave = ref(null)
  const autoCheckpointMode = ref(false)  // Auto-update to latest checkpoint after each episode

  // Grid state
  const grid = ref(null)
  const agents = computed(() => grid.value?.agents ?? [])
  const gridZoom = ref(1.0) // Zoom level for grid scaling (0.5 - 2.0)
  const substrateMetadata = ref(null)

  // Agent meters
  const agentMeters = ref({})

  // Observer metadata — static per universe, sent on `connected`.
  // meterMetadata: each drawn meter's name, agent-state index and declared bounds, in drawing order.
  // presentation: the pack's opt-in presentation.yaml as JSON, or null (the honest default).
  const meterMetadata = ref([])
  const presentation = ref(null)
  const meterMetaByName = computed(() => {
    const byName = {}
    for (const meta of meterMetadata.value) byName[meta.name] = meta
    return byName
  })

  // History
  const episodeHistory = ref([])
  const maxHistoryLength = 10

  const episodeSummaries = ref([])
  const replaySummary = ref(null)
  const visibleSummaries = computed(() => sourceKind.value === 'recording'
    ? (replaySummary.value ? [replaySummary.value] : [])
    : episodeSummaries.value.slice().reverse())
  let nextSummaryId = 0

  // Recordings
  const recordings = ref([])  // recordings_list rows: run_id, lane, episode_id, metadata
  const recordingsListed = ref(false)
  // The followed recording: { runId, lane, episodeId, totalSteps, currentStep, finished }, or null.
  const replay = computed(() => {
    if (sourceKind.value !== 'recording') return null
    const range = source.value.retained_range
    const totalSteps = range ? range.last - range.first + 1 : null
    const currentStep = frame.value && range ? frame.value.cursor - range.first : null
    return {
      runId: source.value.run_id,
      lane: source.value.lane,
      episodeId: frame.value?.episode_id ?? null,
      tick: frame.value?.decision.tick ?? null,
      totalSteps,
      currentStep,
      finished: currentStep !== null && currentStep + 1 === totalSteps,
    }
  })
  const viewerProgress = computed(() => {
    if (replay.value) {
      // Count the displayed frame, including a one-frame recording.
      const step = replay.value.currentStep
      return { kind: 'recording', current: step === null ? null : step + 1, total: replay.value.totalSteps }
    }
    if (sourceKind.value === 'checkpoint') {
      return { kind: 'checkpoint', current: checkpointEpisode.value, total: checkpointTotalEpisodes.value }
    }
    return null
  })
  const lastError = ref(null)  // { command, message } from the server's last refusal

  const actionLabels = ref({})  // Dynamic action labels (received at connection time)

  // Temporal mechanics state
  const dayLength = ref(null)
  const timeOfDay = ref(null)  // Clock phase at the decision, before the tick advances.
  const interactionProgress = ref(null)  // Current interaction progress (0-1). Null when the source has none.
  const agentAge = ref(null)  // Agent age in steps. Null when not supplied.
  const capProgress = ref(null)  // Steps against the episode's step cap (0-1). Null when the source has no cap.

  // Reward tracking
  const transition = ref(null)
  const temporalEnabled = computed(() =>
    dayLength.value > 0 && timeOfDay.value !== null && transition.value?.events?.decision_tick != null
  )

  // WebSocket connection
  function connect() {
    manualDisconnect.value = false // User is connecting, not disconnecting

    // ✅ Set connecting state and clear previous errors
    isConnecting.value = true
    connectionError.value = null

    // Use same host as frontend, allowing remote access
    const protocol = window.location.protocol === 'https:' ? 'wss:' : 'ws:'
    const host = window.location.hostname

    // Connect to live inference server on port 8766
    const port = 8766
    const wsUrl = `${protocol}//${host}:${port}/ws`

    console.log(`Connecting to live inference server:`, wsUrl)

    ws.value = new WebSocket(wsUrl)

    ws.value.onopen = () => {
      console.log('WebSocket connected')
      isConnected.value = true
      isConnecting.value = false  // ✅ Stop loading state
      serverStopped.value = false
      reconnectAttempts.value = 0

      // A new connection starts with no source. The server names one first.
      source.value = null
      refusedSave.value = null
      clearHistory()
    }

    ws.value.onclose = ({ code }) => {
      console.log('WebSocket disconnected')
      isConnected.value = false
      isConnecting.value = false  // ✅ Stop loading state

      // Nothing more was to come, so a server that stops now is no fault and need not be looked for.
      if (!manualDisconnect.value && STOP_CODES.includes(code) && source.value && source.value.ended !== null) {
        serverStopped.value = true
        return
      }

      // Only attempt reconnection if it wasn't a manual disconnect
      if (!manualDisconnect.value && reconnectAttempts.value < maxReconnectAttempts) {
        reconnectAttempts.value++
        console.log(`Reconnecting... attempt ${reconnectAttempts.value}`)
        setTimeout(() => {
          connect()
        }, reconnectDelay)
      } else if (manualDisconnect.value) {
        console.log('Manual disconnect - not reconnecting')
        reconnectAttempts.value = 0
        // Manual disconnect clears any previous error before closing the socket.
      } else {
        console.error('Max reconnect attempts reached')
        // ✅ Set error state when max reconnects reached
        connectionError.value = {
          title: 'Connection Lost',
          message: `Failed to reconnect after ${maxReconnectAttempts} attempts. Please check if the backend server is running.`
        }
      }
    }

    ws.value.onerror = (error) => {
      console.error('WebSocket error:', error)
      // ✅ Set error state for UI feedback
      connectionError.value = {
        title: 'Connection Failed',
        message: `Could not connect to the viewer server. Please check if the backend server is running on port 8766.`
      }
      isConnecting.value = false  // ✅ Stop loading state
    }

    ws.value.onmessage = (event) => {
      try {
        const message = JSON.parse(event.data)
        handleMessage(message)
      } catch (error) {
        console.error('Error handling message:', error, event.data)
      }
    }
  }

  function disconnect() {
    if (ws.value) {
      manualDisconnect.value = true // Mark as manual disconnect
      connectionError.value = null  // ✅ Clear error state
      ws.value.close()
      ws.value = null
    }
  }

  function updateCheckpoint(message) {
    if (message.checkpoint_episode !== undefined) checkpointEpisode.value = message.checkpoint_episode
    if (message.total_episodes !== undefined) checkpointTotalEpisodes.value = message.total_episodes
  }

  /** Nothing seen from one source may be read as evidence about another. */
  function clearHistory() {
    history.value = []
    gaps.value = []
    withdrawn.value = []
    unlistedDiscards.value = false
    frame.value = null
    totals.value = null
    transition.value = null
    lastAction.value = null
    grid.value = null
    agentMeters.value = {}
    timeOfDay.value = null
    interactionProgress.value = null
    agentAge.value = null
    capProgress.value = null
    episodeSummaries.value = []
    episodeHistory.value = []
    replaySummary.value = null
    nextSummaryId = 0
  }

  function handleMessage(message) {
    const fault = messageFault(message)
    if (fault) {
      disconnect()
      isConnected.value = false
      connectionError.value = { title: 'Unsupported viewer format', message: fault }
      return
    }

    switch (message.type) {
      case 'connected':
        // The selected pack's static description. It outlives a change of source.
        actionLabels.value = message.action_labels
        dayLength.value = message.day_length
        meterMetadata.value = message.meters
        presentation.value = message.presentation
        if ('substrate' in message) substrateMetadata.value = message.substrate
        if (message.auto_checkpoint_mode !== undefined) autoCheckpointMode.value = message.auto_checkpoint_mode
        updateCheckpoint(message)
        break

      case 'source':
        if (message.source_id !== source.value?.source_id) clearHistory()
        source.value = message
        if (message.kind !== 'recording') watching.value = { kind: message.kind, world_id: message.world_id }
        break

      case 'state_update':
        // A frame already in flight when the source changed belongs to the source that was left.
        if (message.source_id === source.value?.source_id) updateState(message)
        break

      case 'status':
        if (message.source_id !== source.value?.source_id) break
        history.value = restate(history.value, message)
        if (message.status === 'withdrawn' && !withdrawn.value.some(row => row.attempt === message.attempt)) {
          withdrawn.value = [...withdrawn.value, { attempt: message.attempt, episode: message.world_episode, reason: message.reason }]
        }
        if (message.totals) totals.value = message.totals // An attempt from before this connection has none.
        break

      case 'gap':
        if (message.source_id !== source.value?.source_id) break
        if (message.first_cursor === null) unlistedDiscards.value = true
        else gaps.value = [...gaps.value, { first: message.first_cursor, last: message.last_cursor, reason: message.reason }].slice(-20)
        break

      case 'refused':
        lastError.value = { command: message.command, message: message.reason }
        break

      case 'episode_start':
        if (message.source_id === source.value?.source_id) updateCheckpoint(message)
        break

      case 'episode_end':
        if (message.source_id === source.value?.source_id) handleEpisodeEnd(message)
        break

      case 'save_refused':
        refusedSave.value = { model: message.model ?? null, episode: message.episode, reason: message.reason }
        break

      case 'model_loaded':
        refusedSave.value = null
        if (message.episode !== undefined) checkpointEpisode.value = message.episode
        if (message.total_episodes !== undefined) checkpointTotalEpisodes.value = message.total_episodes
        break

      case 'auto_checkpoint_mode':
        autoCheckpointMode.value = message.enabled
        break

      case 'recordings_list':
        recordings.value = message.recordings
        recordingsListed.value = true
        lastError.value = null
        break

      default:
        console.warn('Unhandled message type:', message.type, message)
    }
  }

  function updateState(message) {
    const meters = message.agent_meters?.agent_0?.meters ?? {}
    history.value = remember(history.value, makeRecord(message, criticalAlerts(meters)))
    frame.value = message
    totals.value = message.totals ?? null

    if ('substrate' in message) substrateMetadata.value = message.substrate
    grid.value = message.grid ?? null
    lastAction.value = message.last_action ?? null
    agentMeters.value = message.agent_meters ?? {}

    // Null marks a reading the source does not have.
    const temporal = message.temporal
    timeOfDay.value = temporal?.time_of_day ?? null
    interactionProgress.value = temporal?.interaction_progress ?? null
    agentAge.value = temporal?.agent_age ?? null
    capProgress.value = temporal?.lifetime_progress ?? null
    transition.value = {
      metric: message.reward_metric,
      selected: message.step_reward,
      selectedTotal: message.cumulative_reward,
      deliveredTotal: message.cumulative_total_reward,
      ledger: ledger(message, message.reward),
      events: message.events,
      interaction: message.interaction,
      inputs: message.reward_inputs,
      measurements: message.measurements,
    }
    const metadata = message.replay_metadata
    // Shown for a recording, whose final frame carries its ending. A restricted view gets no metadata with it.
    replaySummary.value = message.completion_reason
      ? {
          id: message.episode_id,
          episode: message.episode_id,
          steps: metadata?.live_transitions ?? message.latest_cursor + 1,
          reason: message.completion_reason,
          terminalId: message.terminal_id,
          ledger: ledger(metadata ?? message, metadata?.total_reward ?? message.cumulative_total_reward),
          measurements: metadata?.measurements ?? null,
          events: metadata ? metadata.events : message.events?.matched ? [message.events] : null,
          criticalMeters: criticalReadings(meters),
          interactionTicks: (message.offers ?? []).map(offer => ({ name: offer.name, count: offer.interaction_ticks })),
        }
      : null
    updateCheckpoint(message)
  }

  /** The drawn meters past a threshold the pack's presentation declares. */
  function criticalAlerts(meters) {
    const found = []
    for (const meta of meterMetadata.value) {
      const value = meters[meta.name]
      const entry = presentation.value?.meters?.[meta.name] ?? null
      if (value === undefined || !isMeterCritical(value, meta.bounds, entry)) continue
      found.push({
        name: meta.name,
        label: meterLabel(meta.name, entry),
        display: formatMeterValue(value, meta.bounds, entry),
        note: criticalNote(meta.bounds, entry),
      })
    }
    return found
  }

  function criticalReadings(meters) {
    const readings = []
    for (const [name, value] of Object.entries(meters)) {
      const meta = meterMetaByName.value[name]
      if (!meta) continue
      const entry = presentation.value?.meters?.[name] ?? null
      const distance = criticalMargin(value, meta.bounds, entry)
      if (distance === null || distance > LOW_MARGIN) continue
      readings.push({
        name,
        label: meterLabel(name, entry),
        display: formatMeterValue(value, meta.bounds, entry),
        distance,
        severity: distance < 0 ? 'critical' : 'low',
      })
    }
    return readings.sort((a, b) => a.distance - b.distance)
  }

  function handleEpisodeEnd(message) {
    episodeHistory.value.push({
      episode: message.episode,
      steps: message.steps,
      reward: message.total_reward,
      reason: message.reason,
    })
    episodeHistory.value = episodeHistory.value.slice(-maxHistoryLength)
    episodeSummaries.value.push({
      id: nextSummaryId++,
      episode: message.episode,
      steps: message.steps,
      reason: message.reason,
      terminalId: message.terminal_id,
      ledger: ledger(message, message.total_reward),
      measurements: message.measurements,
      events: message.events,
      criticalMeters: criticalReadings(message.final_meters),
      interactionTicks: message.affordance_stats,
    })
    episodeSummaries.value = episodeSummaries.value.slice(-20)
  }

  // Control commands
  function send(command) {
    if (!ws.value || !isConnected.value) {
      console.error('WebSocket not connected')
      return
    }
    lastError.value = null // A new command supersedes the last refusal.
    ws.value.send(JSON.stringify(command))
  }

  const follow = target => send(commands.follow(target))
  const pause = () => send(commands.pause())
  const resume = () => send(commands.resume())
  const step = () => send(commands.step())
  const seek = cursor => send(commands.seek(cursor))
  const setSpeed = value => send(commands.speed(value))
  const refreshCheckpoint = () => send(commands.refreshCheckpoint())
  const toggleAutoCheckpoint = () => send(commands.toggleAutoCheckpoint())
  const listRecordings = () => send(commands.listRecordings())
  const loadReplay = row => follow({ kind: 'recording', episode: row.episode_id, world_id: row.world_id })

  function restartReplay() {
    if (source.value?.retained_range) seek(source.value.retained_range.first)
  }

  function leaveReplay() {
    if (watching.value) follow(watching.value)
    else lastError.value = { command: null, message: 'There is no earlier source to return to. Choose a world to follow.' }
  }

  /** Empties the alert log. The readings, the decision log and every count stay as they are. */
  function clearAlertLog() {
    history.value = clearAlerts(history.value)
  }

  function dismissError() {
    lastError.value = null
  }

  function setZoom(zoom) {
    gridZoom.value = Math.max(0.5, Math.min(2.0, zoom))
  }

  return {
    // Connection
    isConnected,
    isConnecting,
    connectionError,
    serverStopped,
    connect,
    disconnect,
    handleMessage,

    // Source and navigation
    source,
    sourceKind,
    watching,
    paused,
    speed,
    gaps,
    discards,
    unlistedDiscards,
    lastError,
    follow,
    pause,
    resume,
    step,
    seek,
    setSpeed,
    dismissError,

    // The displayed decision and what was received around it
    frame,
    decision,
    displayed,
    history,
    recentDecisions,
    totals,
    alerts,
    clearAlertLog,
    agentTrail,
    currentEpisode,
    currentStep,
    lastAction,
    transition,

    // World
    grid,
    agents,
    gridZoom,
    setZoom,
    substrateMetadata,
    agentMeters,
    meterMetadata,
    presentation,
    actionLabels,
    temporalEnabled,
    dayLength,
    timeOfDay,
    interactionProgress,
    agentAge,
    capProgress,

    // Episodes, checkpoints and recordings
    episodeHistory,
    episodeSummaries,
    visibleSummaries,
    checkpointEpisode,
    checkpointTotalEpisodes,
    viewerProgress,
    autoCheckpointMode,
    refusedSave,
    refreshCheckpoint,
    toggleAutoCheckpoint,
    recordings,
    recordingsListed,
    replay,
    listRecordings,
    loadReplay,
    restartReplay,
    leaveReplay,
  }
})
