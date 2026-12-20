/**
 * The replay screen's state transitions in the store, driven through a fake WebSocket that
 * records every command the store sends.
 */
import { describe, it, expect, beforeEach, afterEach, vi } from 'vitest'
import { setActivePinia, createPinia } from 'pinia'
import { mount } from '@vue/test-utils'
import { nextTick } from 'vue'
import App from '../App.vue'
import { useSimulationStore, VIEWER_SCHEMA } from './simulation'

class FakeWebSocket {
  static last = null
  constructor(url) {
    this.url = url
    this.sent = []
    FakeWebSocket.last = this
  }
  send(text) { this.sent.push(JSON.parse(text)) }
  close() {}
  receive(message) { this.onmessage({ data: JSON.stringify(message) }) }
}

const ROW = { run_id: 'run-a', lane: 2, episode_id: 9, live_transitions: 40, total_reward: 3.5, recording_reason: 'periodic' }

function connected(mode = 'inference') {
  const store = useSimulationStore()
  store.connect()
  const socket = FakeWebSocket.last
  socket.onopen()
  socket.receive({ schema_version: VIEWER_SCHEMA, type: 'connected', mode, meters: [], presentation: null })
  return { store, socket }
}

function replayFrame(currentStep, totalSteps = 3) {
  return {
    schema_version: VIEWER_SCHEMA, type: 'state_update', mode: 'replay', episode_id: 9, step: currentStep, cumulative_reward: 0, grid: null,
    affordances: [], agent_meters: { agent_0: { meters: {} } }, affordance_stats: [], step_reward: 0, temporal: null,
    replay_metadata: { total_steps: totalSteps, current_step: currentStep, completion_reason: "cap", terminal_id: null, live_transitions: totalSteps, total_reward: 0, measurements: null },
  }
}

describe('replay screen state', () => {
  beforeEach(() => {
    setActivePinia(createPinia())
    vi.stubGlobal('WebSocket', FakeWebSocket)
  })
  afterEach(() => {
    vi.unstubAllGlobals()
    vi.restoreAllMocks()
  })

  it('plays live inference once the server says it is live, and not while it is replaying', () => {
    const live = connected('inference')
    expect(live.socket.sent).toEqual([{ command: 'play' }])
    expect(live.store.serverMode).toBe('inference')
    expect(live.store.replay).toBeNull()

    setActivePinia(createPinia())
    const replaying = connected('replay')
    expect(replaying.socket.sent).toEqual([])
    expect(replaying.store.serverMode).toBe('replay')
    expect(replaying.store.viewerProgress).toEqual({ kind: 'replay', current: null, total: null })
    replaying.socket.receive(replayFrame(1))
    expect(replaying.store.replay).toMatchObject({ episodeId: 9, currentStep: 1, totalSteps: 3 })
  })

  it('keeps live playback and checkpoint progress when an episode reports its random streams', () => {
    const { store, socket } = connected()
    socket.receive({
      schema_version: VIEWER_SCHEMA, type: 'model_loaded', model: 'checkpoint-7', episode: 7, total_episodes: 50, epsilon: 0.1,
    })
    socket.receive({
      schema_version: VIEWER_SCHEMA, type: 'episode_start', episode: 3, checkpoint_episode: 7, total_episodes: 50,
      policy_mode: 'mc_dropout', epsilon: 0, decision_stream: { seed: 137, decisions: 0 },
      randomness: {
        simulation_seed: 42, dropout_seed: 137,
        command_domain: 'townlet.simulator.command-draw.v2',
        selection_domain: 'townlet.learner.action-selection.world-draw.v1',
        dropout_domain: 'townlet.evaluation.policy-dropout.v1',
      },
    })
    socket.receive({
      schema_version: VIEWER_SCHEMA, type: 'state_update', step: 1, cumulative_reward: 4, step_reward: 4,
      q_values: [2, 7], grid: null, affordances: [], agent_meters: {},
    })
    expect(socket.sent).toEqual([{ command: 'play' }])
    expect(store.viewerProgress).toEqual({ kind: 'checkpoint', current: 7, total: 50 })
    expect(store.currentEpisode).toBe(3)
    expect(store.currentStep).toBe(1)
    expect(store.qValues).toEqual([2, 7])
    expect(store.trainingMetrics.epsilon).toBe(0)
  })

  it('lists recordings, loads the selected run, lane and episode, steps, plays, finishes and leaves', () => {
    const { store, socket } = connected()
    socket.sent = []

    store.listRecordings()
    expect(socket.sent.at(-1)).toEqual({ command: 'list_recordings' })
    socket.receive({ schema_version: VIEWER_SCHEMA, type: 'recordings_list', recordings: [ROW] })
    expect(store.recordings).toEqual([ROW])
    expect(store.recordingsListed).toBe(true)

    store.loadReplay(ROW)
    expect(socket.sent.at(-1)).toEqual({ command: 'load_replay', run_id: 'run-a', lane: 2, episode_id: 9 })
    expect(store.serverMode).toBe('inference') // nothing changes until the server confirms
    socket.receive({ schema_version: VIEWER_SCHEMA, type: 'replay_loaded', run_id: 'run-a', lane: 2, episode_id: 9, total_steps: 3, metadata: {} })
    socket.receive(replayFrame(0))
    expect(store.serverMode).toBe('replay')
    expect(store.replay).toEqual({ runId: 'run-a', lane: 2, episodeId: 9, totalSteps: 3, currentStep: 0, finished: false })

    store.stepReplay()
    expect(socket.sent.at(-1)).toEqual({ command: 'step' })
    socket.receive(replayFrame(1))
    expect(store.replay.currentStep).toBe(1)

    store.playReplay()
    expect(socket.sent.at(-1)).toEqual({ command: 'play' })
    expect(store.replayPlaying).toBe(true)
    socket.receive(replayFrame(2))
    socket.receive({ type: 'replay_finished', episode_id: 9 })
    expect(store.replayPlaying).toBe(false)
    expect(store.replay.finished).toBe(true)

    store.restartReplay()
    expect(socket.sent.at(-1)).toEqual({ command: 'reset' })
    expect(store.replay.finished).toBe(false)

    store.playReplay()
    store.pauseReplay()
    expect(socket.sent.slice(-2)).toEqual([{ command: 'play' }, { command: 'pause' }])
    expect(store.replayPlaying).toBe(false)

    store.leaveReplay()
    expect(socket.sent.at(-1)).toEqual({ command: 'leave_replay' })
    socket.receive({ type: 'mode_changed', mode: 'inference', checkpoint: 'c', checkpoint_episode: 1 })
    expect(store.serverMode).toBe('inference')
    expect(store.replay).toBeNull()
    // The server resumes live inference itself; the viewer does not need to send play.
    expect(socket.sent.at(-1)).toEqual({ command: 'leave_replay' })
  })

  it('shows recorded progress instead of the live checkpoint until live inference returns', async () => {
    const { store, socket } = connected()
    vi.spyOn(store, 'checkServerAvailability').mockResolvedValue()
    socket.receive({ schema_version: VIEWER_SCHEMA, type: 'episode_start', episode: 54, checkpoint_episode: 60, total_episodes: 100 })
    const app = mount(App, { global: { stubs: { Grid: true } } })
    try {
      const progress = () => app.get('.learning-section')
      const percent = () => progress().get('.bar-fill').element.style.width
      expect(progress().text()).toContain('TRAINING CHECKPOINT')
      expect(progress().text()).toContain('60 / 100 episodes')
      expect(progress().text()).not.toContain('Converged')
      expect(percent()).toBe('60%')
      expect(app.get('.checkpoint-ref').text()).toContain('60')

      socket.receive({ schema_version: VIEWER_SCHEMA, type: 'replay_loaded', run_id: 'run-a', lane: 2, episode_id: 9, total_steps: 4 })
      await nextTick()
      expect(progress().text()).toContain('REPLAY')
      expect(progress().text()).not.toContain('Training')
      expect(app.find('.checkpoint-ref').exists()).toBe(false)
      expect(app.get('[data-replay-identity]').text()).toContain('episode 9')
      socket.receive(replayFrame(1, 4))
      await nextTick()
      expect(percent()).toBe('50%')
      expect(app.get('[data-replay-progress]').text()).toContain('Decision tick 1 · frame 2 / 4')

      socket.receive({ schema_version: VIEWER_SCHEMA, type: 'replay_loaded', run_id: 'run-a', lane: 2, episode_id: 0, total_steps: 1 })
      await nextTick()
      expect(progress().text()).toContain('Frame 1 of 1')
      expect(percent()).toBe('100%')

      socket.receive({ type: 'mode_changed', mode: 'inference', checkpoint_episode: 80 })
      await nextTick()
      expect(progress().text()).toContain('80 / 100 episodes')
      expect(percent()).toBe('80%')
      expect(app.get('.checkpoint-ref').text()).toContain('80')
      expect(app.find('[data-replay-progress]').exists()).toBe(false)

      socket.receive({ schema_version: VIEWER_SCHEMA, type: 'model_loaded', episode: 100, total_episodes: 100 })
      await nextTick()
      expect(percent()).toBe('100%')
      expect(progress().text()).toContain('100 / 100 episodes')
      expect(progress().text()).not.toContain('Converged')
    } finally {
      app.unmount()
    }
  })

  it('keeps the server error for the screen until it is dismissed or superseded', () => {
    const { store, socket } = connected()
    socket.receive({ type: 'error', command: 'load_replay', message: 'Run recorded no episodes on lane 1' })
    expect(store.lastError).toEqual({ command: 'load_replay', message: 'Run recorded no episodes on lane 1' })
    expect(store.serverMode).toBe('inference')
    store.dismissError()
    expect(store.lastError).toBeNull()
    socket.receive({ type: 'error', command: 'list_recordings', message: 'Replay is not available' })
    socket.receive({ schema_version: VIEWER_SCHEMA, type: 'recordings_list', recordings: [] })
    expect(store.lastError).toBeNull()
  })

  it('sends no command the server does not handle', () => {
    const { store } = connected()
    expect(store.loadModel).toBeUndefined()
    expect(store.startTraining).toBeUndefined()
  })
})
