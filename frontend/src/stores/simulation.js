import { defineStore } from 'pinia'
import { ref, computed } from 'vue'
import { criticalMargin, formatMeterValue, meterLabel } from '../utils/formatting'

/** Fraction of the declared range inside a critical threshold that still reads as 'low'. */
const LOW_MARGIN = 0.1
export const VIEWER_SCHEMA = '5.0.0'
const versionedMessages = new Set([
  'connected', 'model_loaded', 'episode_start', 'state_update', 'episode_end', 'replay_loaded', 'recordings_list',
])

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
  const mode = ref('inference') // 'inference' or 'training'
  const manualDisconnect = ref(false) // Track if user manually disconnected

  // ✅ Connection states for UI feedback
  const isConnecting = ref(false)
  const connectionError = ref(null)

  // Server availability detection
  const serverAvailability = ref({
    inference: false,
    training: false,
    checked: false
  })

  // Simulation state
  const currentEpisode = ref(0)
  const currentStep = ref(0)
  const cumulativeReward = ref(0)
  const lastAction = ref(null)

  const trainingMetrics = ref({
    epsilon: 1.0,
  })

  // Checkpoint progress (for inference mode)
  const checkpointEpisode = ref(0)
  const checkpointTotalEpisodes = ref(0)  // Default to 0, component handles divide-by-zero
  const autoCheckpointMode = ref(false)  // Auto-update to latest checkpoint after each episode

  // Grid state
  const grid = ref(null)
  const agents = computed(() => grid.value?.agents ?? [])
  const affordances = ref([])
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
  const visibleSummaries = computed(() => serverMode.value === 'replay'
    ? (replaySummary.value ? [replaySummary.value] : [])
    : episodeSummaries.value.slice().reverse())
  let nextSummaryId = 0

  // Replay screen. serverMode is the server's mode ('inference' or 'replay'); `mode` above is
  // the connection mode and is reused on reconnect, so the two stay separate.
  const serverMode = ref('inference')
  const recordings = ref([])  // recordings_list rows: run_id, lane, episode_id, metadata
  const recordingsListed = ref(false)
  const replay = ref(null)  // { runId, lane, episodeId, totalSteps, currentStep, finished } while replaying
  const replayPlaying = ref(false)
  const viewerProgress = computed(() => {
    if (serverMode.value === 'replay') {
      // Replay steps are zero-based. Count the displayed frame, including a one-frame recording.
      const step = replay.value?.currentStep
      return { kind: 'replay', current: step == null ? null : step + 1, total: replay.value?.totalSteps }
    }
    return { kind: 'checkpoint', current: checkpointEpisode.value, total: checkpointTotalEpisodes.value }
  })
  const lastError = ref(null)  // { command, message } from the server's last error frame

  // Q-values and affordance stats (for agent behavior panel)
  const actionLabels = ref({})  // Dynamic action labels (received at connection time)
  const actionNames = ref({})  // Canonical action names (received at connection time); labels may be renamed
  const qValues = ref([])  // Q-values for all actions (dynamic length based on action space)
  const actionMasks = ref([])  // Which actions are valid (dynamic length)
  const affordanceStats = ref([])  // Affordance interaction counts

  // Temporal mechanics state
  const dayLength = ref(null)
  const timeOfDay = ref(null)  // Clock phase at the decision, before the tick advances.
  const interactionProgress = ref(0)  // Current interaction progress (0-1)
  const agentAge = ref(0)  // Agent age in steps
  const lifetimeProgress = ref(0)  // Progress toward the episode step cap (0-1)

  // Reward tracking
  const stepReward = ref(null)
  const transition = ref(null)
  const temporalEnabled = computed(() =>
    dayLength.value > 0 && timeOfDay.value !== null && transition.value?.events?.decision_tick != null
  )

  // Computed
  const averageDuration = computed(() => {
    if (episodeHistory.value.length === 0) return 0
    const sum = episodeHistory.value.reduce((acc, ep) => acc + ep.steps, 0)
    return Math.round(sum / episodeHistory.value.length)
  })

  // Check which servers are available
  async function checkServerAvailability() {
    const protocol = window.location.protocol === 'https:' ? 'wss:' : 'ws:'
    const host = window.location.hostname
    const port = 8766  // Live inference server port

    const checkEndpoint = (endpoint) => {
      return new Promise((resolve) => {
        const wsUrl = `${protocol}//${host}:${port}${endpoint}`
        const testWs = new WebSocket(wsUrl)

        const timeout = setTimeout(() => {
          testWs.close()
          resolve(false)
        }, 2000) // 2 second timeout

        testWs.onopen = () => {
          clearTimeout(timeout)
          testWs.close()
          resolve(true)
        }

        testWs.onerror = () => {
          clearTimeout(timeout)
          resolve(false)
        }
      })
    }

    // Check both endpoints (they're the same in live_inference, but kept for compatibility)
    serverAvailability.value.inference = await checkEndpoint('/ws')
    serverAvailability.value.training = await checkEndpoint('/ws/training')
    serverAvailability.value.checked = true

    console.log('Server availability:', serverAvailability.value)
  }

  // WebSocket connection
  function connect(connectionMode = 'inference') {
    mode.value = connectionMode
    manualDisconnect.value = false // User is connecting, not disconnecting

    // ✅ Set connecting state and clear previous errors
    isConnecting.value = true
    connectionError.value = null

    // Use same host as frontend, allowing remote access
    const protocol = window.location.protocol === 'https:' ? 'wss:' : 'ws:'
    const host = window.location.hostname

    // Connect to live inference server on port 8766
    const port = 8766
    const endpoint = '/ws'  // Both modes use same endpoint now
    const wsUrl = `${protocol}//${host}:${port}${endpoint}`

    console.log(`Connecting to live inference server:`, wsUrl)

    ws.value = new WebSocket(wsUrl)

    ws.value.onopen = () => {
      console.log('WebSocket connected')
      isConnected.value = true
      isConnecting.value = false  // ✅ Stop loading state
      reconnectAttempts.value = 0

      // Clear ephemeral UI data on new connection
      episodeSummaries.value = []
      episodeHistory.value = []
      replaySummary.value = null
      transition.value = null
      nextSummaryId = 0
    }

    ws.value.onclose = () => {
      console.log('WebSocket disconnected')
      isConnected.value = false
      isConnecting.value = false  // ✅ Stop loading state

      // Only attempt reconnection if it wasn't a manual disconnect
      if (!manualDisconnect.value && reconnectAttempts.value < maxReconnectAttempts) {
        reconnectAttempts.value++
        console.log(`Reconnecting... attempt ${reconnectAttempts.value}`)
        setTimeout(() => {
          connect(mode.value)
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
        message: `Could not connect to ${connectionMode} server. Please check if the backend server is running on port 8766.`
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

  function handleMessage(message) {
    if (versionedMessages.has(message.type) && message.schema_version !== VIEWER_SCHEMA) {
      disconnect()
      isConnected.value = false
      connectionError.value = {
        title: 'Unsupported viewer format',
        message: `Expected ${VIEWER_SCHEMA}. Received ${message.schema_version ?? 'an unversioned message'}.`,
      }
      return
    }

    // Handle substrate metadata (present in connected, episode_start, state_update)
    if ('substrate' in message) {
      substrateMetadata.value = message.substrate
      if (message.type === 'connected') grid.value = null
    }

    switch (message.type) {
      case 'connected':
        serverMode.value = message.mode
        lastError.value = null
        if (message.mode === 'replay') {
          // Another viewer is replaying; its frames name the episode.
          replay.value = { runId: null, lane: null, episodeId: null, totalSteps: null, currentStep: null, finished: false }
        } else {
          replay.value = null
          // Live inference plays as soon as a viewer connects (no manual play button).
          sendCommand('play')
        }
        // Capture dynamic action labels (static for session)
        if (message.action_names) {
          actionNames.value = message.action_names
        }
        if (message.action_labels) {
          actionLabels.value = message.action_labels
        }
        updateCheckpoint(message)
        if (message.epsilon !== undefined) {
          trainingMetrics.value.epsilon = message.epsilon
        }
        if (message.auto_checkpoint_mode !== undefined) {
          autoCheckpointMode.value = message.auto_checkpoint_mode
        }
        // Observer metadata comes from the selected pack.
        dayLength.value = message.day_length
        meterMetadata.value = Array.isArray(message.meters) ? message.meters : []
        presentation.value = message.presentation ?? null
        break

      case 'episode_start':
        console.log(`[EPISODE_START] Episode ${message.episode} starting`)
        currentEpisode.value = message.episode
        currentStep.value = 0
        cumulativeReward.value = 0
        lastAction.value = null
        transition.value = null
        stepReward.value = null
        if (message.epsilon !== undefined) {
          trainingMetrics.value.epsilon = message.epsilon
        }
        updateCheckpoint(message)
        console.log(`Episode ${message.episode} started`)
        break

      case 'state_update':
        updateState(message)
        if (message.replay_metadata && replay.value) {
          replay.value = {
            ...replay.value,
            episodeId: message.episode_id,
            totalSteps: message.replay_metadata.total_steps,
            currentStep: message.replay_metadata.current_step,
          }
        }
        break

      case 'recordings_list':
        recordings.value = message.recordings
        recordingsListed.value = true
        lastError.value = null
        break

      case 'replay_loaded':
        serverMode.value = 'replay'
        transition.value = null
        replaySummary.value = null
        replay.value = {
          runId: message.run_id,
          lane: message.lane,
          episodeId: message.episode_id,
          totalSteps: message.total_steps,
          currentStep: 0,
          finished: false,
        }
        replayPlaying.value = false
        lastError.value = null
        break

      case 'replay_finished':
        replayPlaying.value = false
        if (replay.value) replay.value = { ...replay.value, finished: true }
        break

      case 'mode_changed':
        serverMode.value = message.mode
        if (message.mode !== 'replay') {
          transition.value = null
          replaySummary.value = null
          replay.value = null
          replayPlaying.value = false
          updateCheckpoint(message)
        }
        break

      case 'episode_end':
        handleEpisodeEnd(message)
        break

      case 'model_loaded':
        console.log(`Model loaded: ${message.model}`)
        // Handle checkpoint progress update
        if (message.episode !== undefined) {
          checkpointEpisode.value = message.episode
        }
        if (message.total_episodes !== undefined) {
          checkpointTotalEpisodes.value = message.total_episodes
        }
        if (message.epsilon !== undefined) {
          trainingMetrics.value.epsilon = message.epsilon
        }
        break

      case 'auto_checkpoint_mode':
        autoCheckpointMode.value = message.enabled
        console.log(`Auto checkpoint mode ${message.enabled ? 'enabled' : 'disabled'}`)
        break

      case 'error':
        console.error('Server error:', message.message)
        lastError.value = { command: message.command ?? null, message: message.message }
        break

      default:
        console.warn('Unhandled message type:', message.type, message)
    }
  }

  function updateState(message) {
    currentStep.value = message.step
    cumulativeReward.value = message.cumulative_reward

    grid.value = message.grid
    affordances.value = message.grid ? message.grid.affordances : message.affordances
    lastAction.value = message.last_action
    agentMeters.value = message.agent_meters

    // Handle Q-values and affordance stats (agent behavior panel)
    if (message.q_values) {
      console.log('[DEBUG Q-VALUES] Received:', message.q_values, 'Type:', typeof message.q_values, 'Length:', message.q_values.length)
      console.log('[DEBUG Q-VALUES] First 3 elements:', message.q_values.slice(0, 3))
      qValues.value = message.q_values
    }
    if (message.action_masks) {
      actionMasks.value = message.action_masks
    }
    if (message.affordance_stats) {
      affordanceStats.value = message.affordance_stats
    }

    // Live and replay share one telemetry shape. Null marks unavailable data.
    const temporal = message.temporal
    timeOfDay.value = temporal?.time_of_day ?? null
    interactionProgress.value = temporal?.interaction_progress ?? null
    agentAge.value = temporal?.agent_age ?? 0
    lifetimeProgress.value = temporal?.lifetime_progress ?? null
    stepReward.value = message.step_reward
    transition.value = {
      metric: message.reward_metric,
      selected: message.step_reward,
      selectedTotal: message.cumulative_reward,
      deliveredTotal: message.cumulative_total_reward,
      ledger: ledger(message, message.reward),
      events: message.events,
      interaction: message.interaction,
      inputs: message.reward_inputs,
      successorMask: message.successor_action_masks,
      measurements: message.measurements,
    }
    if (message.mode === 'replay') {
      const metadata = message.replay_metadata
      replaySummary.value = metadata && metadata.current_step + 1 === metadata.total_steps
        ? {
            id: message.episode_id,
            episode: message.episode_id,
            steps: metadata.live_transitions,
            reason: metadata.completion_reason,
            terminalId: metadata.terminal_id,
            ledger: ledger(metadata, metadata.total_reward),
            measurements: metadata.measurements,
            events: metadata.events,
            criticalMeters: criticalReadings(message.agent_meters.agent_0.meters),
            topAffordances: message.affordance_stats.slice(0, 5),
          }
        : null
    }

    // Handle epsilon updates (exploration rate)
    if (message.epsilon !== undefined) {
      trainingMetrics.value.epsilon = message.epsilon
    }

    if (serverMode.value === 'inference') updateCheckpoint(message)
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
      topAffordances: message.affordance_stats.slice(0, 5),
    })
    episodeSummaries.value = episodeSummaries.value.slice(-20)
  }

  // Control commands
  function sendCommand(command, params = {}) {
    if (!ws.value || !isConnected.value) {
      console.error('WebSocket not connected')
      return
    }

    ws.value.send(JSON.stringify({
      command,
      ...params
    }))
  }

  // Live inference auto-plays on connect; replay has its own controls below

  function setSpeed(speed) {
    sendCommand('set_speed', { speed })
  }

  function refreshCheckpoint() {
    sendCommand('refresh_checkpoint')
  }

  function toggleAutoCheckpoint() {
    sendCommand('toggle_auto_checkpoint')
  }

  // Replay commands (protocol: docs/manual/REPLAY_USAGE.md)
  function listRecordings() {
    sendCommand('list_recordings')
  }

  function loadReplay(row) {
    sendCommand('load_replay', { run_id: row.run_id, lane: row.lane, episode_id: row.episode_id })
  }

  function playReplay() {
    sendCommand('play')
    replayPlaying.value = true
  }

  function pauseReplay() {
    sendCommand('pause')
    replayPlaying.value = false
  }

  function stepReplay() {
    sendCommand('step')
  }

  function restartReplay() {
    sendCommand('reset')
    if (replay.value) replay.value = { ...replay.value, finished: false }
  }

  function leaveReplay() {
    sendCommand('leave_replay')
  }

  function dismissError() {
    lastError.value = null
  }

  function setZoom(zoom) {
    gridZoom.value = Math.max(0.5, Math.min(2.0, zoom))
  }

  return {
    // State
    isConnected,
    isConnecting,
    connectionError,
    serverAvailability,
    mode,
    currentEpisode,
    currentStep,
    cumulativeReward,
    lastAction,
    grid,
    agents,
    affordances,
    gridZoom,
    substrateMetadata,
    agentMeters,
    meterMetadata,
    meterMetaByName,
    presentation,
    handleMessage,
    episodeHistory,
    episodeSummaries,
    visibleSummaries,
    transition,
    averageDuration,
    actionLabels,
    actionNames,
    qValues,
    actionMasks,
    affordanceStats,
    temporalEnabled,
    dayLength,
    timeOfDay,
    interactionProgress,
    agentAge,
    lifetimeProgress,
    stepReward,

    trainingMetrics,

    // Checkpoint progress
    checkpointEpisode,
    checkpointTotalEpisodes,
    viewerProgress,
    autoCheckpointMode,

    // Replay screen
    serverMode,
    recordings,
    recordingsListed,
    replay,
    replayPlaying,
    lastError,

    // Actions
    checkServerAvailability,
    connect,
    disconnect,
    sendCommand,
    setSpeed,
    setZoom,
    refreshCheckpoint,
    toggleAutoCheckpoint,
    listRecordings,
    loadReplay,
    playReplay,
    pauseReplay,
    stepReplay,
    restartReplay,
    leaveReplay,
    dismissError,
  }
})
