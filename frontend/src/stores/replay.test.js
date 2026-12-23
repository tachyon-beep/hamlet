/**
 * Following sources and recordings, driven through a fake WebSocket that records every command
 * the store sends.
 */
import { describe, it, expect, beforeEach, afterEach, vi } from 'vitest'
import { setActivePinia, createPinia } from 'pinia'
import { mount } from '@vue/test-utils'
import { nextTick } from 'vue'
import App from '../App.vue'
import { useSimulationStore } from './simulation'
import { connected, frame, message, recording, recordingFrame, source } from './fixtures'

class FakeWebSocket {
  static last = null
  constructor(url) {
    this.url = url
    this.sent = []
    FakeWebSocket.last = this
  }
  send(text) { this.sent.push(JSON.parse(text)) }
  close() {}
  receive(text) { this.onmessage({ data: JSON.stringify(text) }) }
}

const ROW = { run_id: 'run-a', world_id: 'w2', lane: 2, episode_id: 9, live_transitions: 40, total_reward: 3.5, recording_reason: 'periodic' }
const CHECKPOINT = { source_id: 'live', kind: 'checkpoint', world_id: 'w0' }

function open(first = source(CHECKPOINT)) {
  const store = useSimulationStore()
  store.connect()
  const socket = FakeWebSocket.last
  socket.onopen()
  socket.receive(first)
  socket.receive(connected())
  return { store, socket }
}

describe('sources and recordings', () => {
  beforeEach(() => {
    setActivePinia(createPinia())
    vi.stubGlobal('WebSocket', FakeWebSocket)
  })
  afterEach(() => {
    vi.unstubAllGlobals()
    vi.restoreAllMocks()
  })

  it('takes the source the server names and sends nothing on connecting', () => {
    const live = open()
    expect(live.socket.sent).toEqual([])
    expect(live.store.sourceKind).toBe('checkpoint')
    expect(live.store.replay).toBeNull()

    setActivePinia(createPinia())
    const replaying = open(recording(3))
    expect(replaying.socket.sent).toEqual([])
    expect(replaying.store.sourceKind).toBe('recording')
    expect(replaying.store.viewerProgress).toEqual({ kind: 'recording', current: null, total: 3 })
    replaying.socket.receive(recordingFrame(1, 3))
    expect(replaying.store.replay).toMatchObject({ episodeId: 9, currentStep: 1, totalSteps: 3 })
  })

  it('keeps checkpoint progress when an episode reports its random streams', () => {
    const { store, socket } = open()
    socket.receive(message('model_loaded', { model: 'checkpoint-7', episode: 7, total_episodes: 50, epsilon: 0.1 }))
    socket.receive(message('episode_start', {
      source_id: 'live', episode: 3, checkpoint_episode: 7, total_episodes: 50,
      policy_mode: 'mc_dropout', epsilon: 0, decision_stream: { seed: 137, decisions: 0 },
      randomness: {
        simulation_seed: 42, dropout_seed: 137,
        command_domain: 'townlet.simulator.command-draw.v2',
        selection_domain: 'townlet.learner.action-selection.world-draw.v1',
        dropout_domain: 'townlet.evaluation.policy-dropout.v1',
      },
    }))
    socket.receive(frame(1, { decision: { world_episode: 3 }, entry: { observation: null, action_masks: [true, true], q_values: [2, 7], epsilon: 0 } }))
    expect(socket.sent).toEqual([])
    expect(store.viewerProgress).toEqual({ kind: 'checkpoint', current: 7, total: 50 })
    expect(store.currentEpisode).toBe(3)
    expect(store.currentStep).toBe(1)
    expect(store.frame.entry.q_values).toEqual([2, 7])
    expect(store.frame.entry.epsilon).toBe(0)
  })

  it('lists recordings, follows the selected episode, steps, plays, finishes and leaves', () => {
    const { store, socket } = open()

    store.listRecordings()
    expect(socket.sent.at(-1)).toEqual({ command: 'list_recordings' })
    socket.receive(message('recordings_list', { recordings: [ROW] }))
    expect(store.recordings).toEqual([ROW])
    expect(store.recordingsListed).toBe(true)

    store.loadReplay(ROW)
    expect(socket.sent.at(-1)).toEqual({ command: 'follow', kind: 'recording', episode: 9, world_id: 'w2' })
    expect(store.sourceKind).toBe('checkpoint') // nothing changes until the server confirms
    socket.receive(recording(3))
    socket.receive(recordingFrame(0, 3))
    expect(store.replay).toEqual({ runId: 'run-a', lane: 2, episodeId: 9, tick: 0, totalSteps: 3, currentStep: 0, finished: false })

    store.pause()
    store.step()
    expect(socket.sent.slice(-2)).toEqual([{ command: 'pause' }, { command: 'step' }])
    expect(store.paused).toBe(false) // nothing changes until the server reports it
    socket.receive(recording(3, { playback: { paused: true, speed: 1 } }))
    expect(store.paused).toBe(true)
    expect(store.replay.currentStep).toBe(0) // The same source described again keeps its frame.
    socket.receive(recordingFrame(1, 3))
    expect(store.replay.currentStep).toBe(1)

    store.resume()
    expect(socket.sent.at(-1)).toEqual({ command: 'resume' })
    socket.receive(recording(3))
    expect(store.paused).toBe(false)
    socket.receive(recordingFrame(2, 3))
    expect(store.replay.finished).toBe(true)

    store.restartReplay()
    expect(socket.sent.at(-1)).toEqual({ command: 'seek', cursor: 0 })
    socket.receive(recordingFrame(0, 3))
    expect(store.replay.finished).toBe(false)

    store.setSpeed(4)
    expect(socket.sent.at(-1)).toEqual({ command: 'speed', value: 4 })
    expect(store.speed).toBe(1)
    socket.receive(recording(3, { playback: { paused: false, speed: 4 } }))
    expect(store.speed).toBe(4)

    store.leaveReplay()
    expect(socket.sent.at(-1)).toEqual({ command: 'follow', kind: 'checkpoint', world_id: 'w0' })
    socket.receive(source(CHECKPOINT))
    expect(store.replay).toBeNull()
  })

  it('says so when a recording has no earlier source to return to', () => {
    const { store, socket } = open(recording(3))
    store.leaveReplay()
    expect(socket.sent).toEqual([])
    expect(store.lastError.message).toContain('no earlier source')
  })

  it('shows recorded progress instead of the checkpoint until the checkpoint returns', async () => {
    const { store, socket } = open()
    socket.receive(message('episode_start', { source_id: 'live', episode: 54, checkpoint_episode: 60, total_episodes: 100 }))
    const app = mount(App)
    try {
      const progress = () => app.get('.learning-section')
      const percent = () => progress().get('.bar-fill').element.style.width
      expect(progress().text()).toContain('TRAINING CHECKPOINT')
      expect(progress().text()).toContain('60 / 100 episodes')
      expect(progress().text()).not.toContain('Converged')
      expect(percent()).toBe('60%')
      expect(app.get('.checkpoint-ref').text()).toContain('60')

      socket.receive(recording(4))
      socket.receive(recordingFrame(1, 4))
      await nextTick()
      expect(progress().text()).toContain('REPLAY')
      expect(progress().text()).not.toContain('Training')
      expect(app.find('.checkpoint-ref').exists()).toBe(false)
      expect(app.get('[data-replay-identity]').text()).toContain('batch 9')
      expect(percent()).toBe('50%')
      expect(app.get('[data-replay-progress]').text()).toContain('Decision tick 1 · frame 2 / 4')

      socket.receive(recording(1, { source_id: 'short' }))
      socket.receive(recordingFrame(0, 1, { source_id: 'short' }))
      await nextTick()
      expect(progress().text()).toContain('Frame 1 of 1')
      expect(percent()).toBe('100%')

      socket.receive(source(CHECKPOINT))
      socket.receive(frame(0, { checkpoint_episode: 80 }))
      await nextTick()
      expect(progress().text()).toContain('80 / 100 episodes')
      expect(percent()).toBe('80%')
      expect(app.get('.checkpoint-ref').text()).toContain('80')
      expect(app.find('[data-replay-progress]').exists()).toBe(false)

      socket.receive(message('model_loaded', { episode: 100, total_episodes: 100 }))
      await nextTick()
      expect(percent()).toBe('100%')
      expect(progress().text()).toContain('100 / 100 episodes')
      expect(progress().text()).not.toContain('Converged')
    } finally {
      app.unmount()
    }
  })

  it('keeps a refusal on screen until it is dismissed or superseded', () => {
    const { store, socket } = open()
    socket.receive(message('refused', { command: 'follow', reason: 'Run recorded no episodes on lane 1' }))
    expect(store.lastError).toEqual({ command: 'follow', message: 'Run recorded no episodes on lane 1' })
    expect(store.sourceKind).toBe('checkpoint')
    store.dismissError()
    expect(store.lastError).toBeNull()
    socket.receive(message('refused', { command: 'list_recordings', reason: 'No recordings are available' }))
    socket.receive(message('recordings_list', { recordings: [] }))
    expect(store.lastError).toBeNull()
    socket.receive(message('refused', { command: 'pause', reason: 'Nothing to pause' }))
    socket.receive(source({ ...CHECKPOINT, retained_range: { first: 0, last: 8 } }))
    expect(store.lastError.message).toBe('Nothing to pause') // A growing range answers no command.
    expect(store.paused).toBe(false)
    store.step()
    expect(store.lastError).toBeNull()
  })

  it('shows a save that cannot be served until a newer one loads, whatever else happens', async () => {
    const app = mount(App)
    try {
      const { store, socket } = open()
      expect(app.find('[data-refused-save]').exists()).toBe(false)
      socket.receive(message('save_refused', { model: 'checkpoint_save00002_next00005', episode: 5, reason: 'digest mismatch' }))
      store.refreshCheckpoint()
      socket.receive(message('refused', { command: 'pause', reason: 'Nothing to pause' }))
      store.dismissError()
      socket.receive(source({ ...CHECKPOINT, source_id: 'other' }))
      await nextTick()
      const note = app.get('[data-refused-save]')
      expect(note.text()).toContain('checkpoint_save00002_next00005')
      expect(note.text()).toContain('digest mismatch')
      expect(note.attributes('role')).toBe('status')

      socket.receive(message('model_loaded', { model: 'checkpoint_save00003_next00006', episode: 6 }))
      await nextTick()
      expect(app.find('[data-refused-save]').exists()).toBe(false)

      // A new connection is told again if it still stands.
      socket.receive(message('save_refused', { model: null, episode: null, reason: 'unknown file' }))
      await nextTick()
      expect(app.get('[data-refused-save]').text()).toContain('The latest save cannot be served')
      socket.onopen()
      await nextTick()
      expect(app.find('[data-refused-save]').exists()).toBe(false)

      // A restricted view gets neither the file's name nor the reason.
      socket.receive(message('save_refused', { episode: 5, reason: null }))
      await nextTick()
      expect(app.get('[data-refused-save]').text()).toContain('The save after 5 episodes cannot be served')
      expect(app.get('[data-refused-save]').text()).toContain('withheld')
      expect(app.get('[data-refused-save]').text()).not.toMatch(/null|undefined/)
    } finally {
      app.unmount()
    }
  })

  it('sends no command the protocol does not name', () => {
    const { store } = open()
    for (const name of ['loadModel', 'startTraining', 'play', 'reset']) expect(store[name]).toBeUndefined()
  })
})
