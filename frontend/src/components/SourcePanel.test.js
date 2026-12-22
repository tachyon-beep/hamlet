import { it, expect } from 'vitest'
import { mount } from '@vue/test-utils'
import SourcePanel from './SourcePanel.vue'
import { frame, source } from '../stores/fixtures'

const panel = props => mount(SourcePanel, { props: {
  source: source(), frame: null, standing: null, gaps: [], paused: false, totals: null, ...props,
} })

it('says something is withheld from the view without naming it', () => {
  const wrapper = panel({ source: source({ view: 'participant', withheld: true }) })
  expect(wrapper.get('[data-withheld]').text()).toBe('Some readings are withheld from this participant view.')
  expect(panel().find('[data-withheld]').exists()).toBe(false)
})

it('states the decision, how far behind it was and its standing', () => {
  const wrapper = panel({ frame: frame(3, { cursor: 40, latest_cursor: 52, decision: { stage: 1 } }), standing: 'accepted' })
  expect(wrapper.get('[data-decision-identity]').text()).toContain('Episode 4 · actor 0 · tick 3')
  expect(wrapper.get('[data-decision-identity]').text()).toContain('practice stage 1')
  expect(wrapper.get('[data-cursor]').text()).toBe('Decision 40 · 12 behind the latest when it was sent')
  expect(wrapper.get('[data-standing]').text()).toContain('Accepted')
})

it('reports the three totals separately', () => {
  const wrapper = panel({ totals: { provisional: 1.35, accepted: 0, retained: -2 } })
  expect(wrapper.get('[data-totals]').text()).toMatch(/Provisional 1.35 · accepted 0 ·\s+retained -2/)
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
