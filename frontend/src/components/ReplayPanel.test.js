import { describe, it, expect } from 'vitest'
import { mount } from '@vue/test-utils'
import ReplayPanel from './ReplayPanel.vue'

const ROWS = [
  { run_id: 'run-a', world_id: 'w2', lane: 2, episode_id: 9, live_transitions: 40, total_reward: 3.5, recording_reason: 'periodic' },
  { run_id: 'run-a', world_id: 'w0', lane: 0, episode_id: 7, live_transitions: 12, total_reward: -1, recording_reason: 'periodic' },
]

function mountPanel(props = {}) {
  return mount(ReplayPanel, { props: { recordings: [], listed: false, replay: null, playing: false, error: null, ...props } })
}

describe('ReplayPanel', () => {
  it('lists recordings by lane and episode and loads the chosen row', async () => {
    const wrapper = mountPanel({ recordings: ROWS, listed: true })
    const rows = wrapper.findAll('[data-recording]')
    expect(rows.map(row => row.findAll('td').slice(0, 5).map(cell => cell.text()))).toEqual([
      ['w2', '2', '9', '40', '3.50'],
      ['w0', '0', '7', '12', '-1.00'],
    ])
    await rows[1].find('[data-action="load"]').trigger('click')
    expect(wrapper.emitted('load')).toEqual([[ROWS[1]]])
    await wrapper.find('[data-action="list"]').trigger('click')
    expect(wrapper.emitted('list')).toHaveLength(1)
  })

  it('shows a dash where the view leaves out why an episode was recorded', () => {
    const { recording_reason, ...row } = ROWS[0]
    const lines = mountPanel({ recordings: [row, ROWS[1]], listed: true }).findAll('[data-recording]')
    const reasons = lines.map(line => line.findAll('td')[6].text())
    expect(reasons).toEqual(['—', 'periodic'])
  })

  it('says when the run has no recordings', () => {
    expect(mountPanel({ listed: true }).text()).toContain('The server lists no recordings for this view.')
    expect(mountPanel().text()).not.toContain('no recordings')
  })

  it('drives a loaded replay and exits back to live', async () => {
    const replay = { runId: 'run-a', lane: 2, episodeId: 9, tick: 41, totalSteps: 3, currentStep: 1, finished: false }
    const wrapper = mountPanel({ replay })
    expect(wrapper.find('[data-replay-identity]').text()).toContain('lane 2 · episode 9')
    expect(wrapper.find('[data-replay-progress]').text()).toBe('Decision tick 41 · frame 2 / 3')
    expect(wrapper.find('[data-action="list"]').exists()).toBe(false)
    for (const action of ['play', 'step', 'restart', 'leave']) {
      await wrapper.find(`[data-action="${action}"]`).trigger('click')
      expect(wrapper.emitted(action)).toHaveLength(1)
    }

    await wrapper.setProps({ playing: true })
    expect(wrapper.find('[data-action="play"]').exists()).toBe(false)
    expect(wrapper.find('[data-action="step"]').attributes('disabled')).toBeDefined()
    await wrapper.find('[data-action="pause"]').trigger('click')
    expect(wrapper.emitted('pause')).toHaveLength(1)

    await wrapper.setProps({ playing: false, replay: { ...replay, currentStep: 2, finished: true } })
    expect(wrapper.find('[data-replay-progress]').text()).toContain('frame 3 / 3 · finished')
    expect(wrapper.find('[data-action="play"]').attributes('disabled')).toBeDefined()
    expect(wrapper.find('[data-action="restart"]').attributes('disabled')).toBeUndefined()
  })

  it('shows the server error and lets it be dismissed', async () => {
    const wrapper = mountPanel({ error: { command: 'follow', message: 'Run recorded no episodes on lane 1' } })
    expect(wrapper.find('[role="alert"]').text()).toContain('follow refused. Run recorded no episodes on lane 1')
    await wrapper.find('[aria-label="Dismiss error"]').trigger('click')
    expect(wrapper.emitted('dismiss-error')).toHaveLength(1)
  })
})
