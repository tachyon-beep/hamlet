import { it, expect } from 'vitest'
import { mount } from '@vue/test-utils'
import SourcePanel from './SourcePanel.vue'
import { frame, source } from '../stores/fixtures'

const panel = props => mount(SourcePanel, { props: {
  source: source(), connected: true, frame: null, standing: null, gaps: [], discards: [], unlistedDiscards: false,
  paused: false, totals: null, ...props,
} })

it('says something is withheld from the view without naming it', () => {
  const wrapper = panel({ source: source({ view: 'participant', withheld: true }) })
  expect(wrapper.get('[data-withheld]').text()).toBe('Some readings are withheld from this participant view.')
  expect(panel().find('[data-withheld]').exists()).toBe(false)
})

it('states the decision, how far behind it was and its standing', () => {
  const wrapper = panel({ frame: frame(3, { cursor: 40, latest_cursor: 52, decision: { stage: 'far' } }), standing: 'accepted' })
  expect(wrapper.get('[data-decision-identity]').text()).toContain('Episode 4 · actor 0 · tick 3')
  expect(wrapper.get('[data-decision-identity]').text()).toContain('practice stage far')
  expect(wrapper.get('[data-cursor]').text()).toBe('Decision 40 · 12 behind the latest when it was sent')
  expect(wrapper.get('[data-standing]').text()).toContain('Accepted')
})

it('says why a source has ended, never as withdrawn, and says nothing while it goes on', () => {
  const ending = (ended, props = {}) => panel({ source: source({ ended }), frame: frame(3), standing: 'observed', ...props })
  expect(ending(null).find('[data-ended]').exists()).toBe(false)
  expect(ending('complete').get('[data-ended]').text()).toBe('Complete. No further decision will come.')
  expect(ending('unknown').get('[data-ended]').text()).toBe(
    'The trainer stopped without saying how its work ended. The next launch settles whether that work is kept.'
  )
  expect(ending('unrecorded').get('[data-ended]').text()).toBe(
    'Training goes on, but its decisions are no longer recorded. None will be shown here.'
  )
  for (const ended of ['complete', 'unknown', 'unrecorded']) {
    expect(ending(ended).text()).not.toMatch(/withdrawn/i)
    expect(ending(ended).get('[data-standing]').text()).toContain('Observed')
  }
})

it('offers no command when no server is there to take it', () => {
  const wrapper = panel({ source: source({ ended: 'complete' }), connected: false })
  expect(wrapper.findAll('form, button')).toEqual([])
  expect(wrapper.get('[data-source-identity]').text()).toContain('world w0')
})

it('reports the three totals separately', () => {
  const wrapper = panel({ totals: { provisional: 1.35, accepted: 0, retained: -2 } })
  expect(wrapper.get('[data-totals]').text()).toMatch(/Provisional 1.35 · accepted 0 ·\s+retained -2/)
})

it('names consecutive discarded episodes with one fate in one line', () => {
  const lost = (episode, reason, replay) => ({ attempt: `a${episode}-${reason}`, episode, reason, replay })
  const wrapper = panel({ discards: [
    lost(4, 'crash', 'passed'), lost(5, 'crash', 'passed'), lost(6, 'crash', 'passed'),
    lost(7, 'crash', 'open'), lost(7, 'shutdown', 'open'), lost(9, 'shutdown', 'open'),
  ] })
  expect(wrapper.findAll('[data-discard]').map(row => row.text())).toEqual([
    'Episodes 4 to 6 were discarded when training crashed, and have been played again.',
    'Episode 7 was discarded when training crashed, and is being played again.',
    expect.stringMatching(/^Episode 7 was discarded .*, and is being played again\.$/),
    expect.stringMatching(/^Episode 9 was discarded /),
  ])
})

it('keeps the available range up to date between two descriptions of the source', async () => {
  const wrapper = panel({ source: source({ retained_range: { first: 0, last: 20 } }), frame: null })
  const shown = () => wrapper.get('[data-available]').text()
  expect(shown()).toBe('Available: decisions 0 to 20')
  await wrapper.setProps({ frame: frame(3, { cursor: 30, latest_cursor: 52 }) })
  expect(shown()).toBe('Available: decisions 0 to 52')
  await wrapper.setProps({ gaps: [{ first: 4, last: 9, reason: 'overwritten' }, { first: 31, last: 33, reason: 'not recorded' }] })
  expect(shown()).toBe('Available: decisions 10 to 52')
  await wrapper.setProps({ source: source({ retained_range: null }), frame: null, gaps: [] })
  expect(wrapper.find('[data-available]').exists()).toBe(false)
})

it('sends the choices of this connection only', async () => {
  const wrapper = panel({ source: source({ retained_range: { first: 10, last: 20 } }) })
  expect(wrapper.get('[data-action="step"]').attributes('disabled')).toBeDefined()
  await wrapper.get('[data-action="pause"]').trigger('click')
  await wrapper.setProps({ paused: true })
  await wrapper.get('[data-action="step"]').trigger('click')
  await wrapper.get('[data-action="resume"]').trigger('click')
  await wrapper.get('[data-input="cursor"]').setValue(15)
  await wrapper.findAll('form')[0].trigger('submit')
  await wrapper.get('[data-input="kind"]').setValue('fresh_policy')
  await wrapper.get('[data-input="world"]').setValue('w3')
  await wrapper.findAll('form')[1].trigger('submit')
  expect(['pause', 'step', 'resume'].map(name => wrapper.emitted(name).length)).toEqual([1, 1, 1])
  expect(wrapper.emitted('seek')).toEqual([[15]])
  expect(wrapper.emitted('follow')).toEqual([[{ kind: 'fresh_policy', world_id: 'w3' }]])
})

it('offers the worlds the server lists and keeps a choice while the same source is described again', async () => {
  const wrapper = panel({ source: source({ worlds: ['w0', 'east'] }) })
  const world = wrapper.get('[data-input="world"]')
  expect(world.findAll('option').map(option => option.element.value)).toEqual(['w0', 'east'])
  expect(world.element.value).toBe('w0')
  await world.setValue('east')
  await wrapper.get('[data-input="cursor"]').setValue(7)
  await wrapper.setProps({ source: source({ worlds: ['w0', 'east'], retained_range: { first: 3, last: 9 } }) })
  expect([world.element.value, wrapper.get('[data-input="cursor"]').element.value]).toEqual(['east', '7'])
  await wrapper.setProps({ source: source({ source_id: 'other', world_id: 'w0', worlds: ['w0', 'east'], retained_range: { first: 3, last: 9 } }) })
  expect([world.element.value, wrapper.get('[data-input="cursor"]').element.value]).toEqual(['w0', '3'])
})
