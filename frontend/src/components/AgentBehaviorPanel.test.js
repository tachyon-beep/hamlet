import { it, expect } from 'vitest'
import { mount } from '@vue/test-utils'
import AgentBehaviorPanel from './AgentBehaviorPanel.vue'

const labels = { 0: 'LEFT', 1: 'RIGHT', 2: 'USE' }
const entry = (action_masks, q_values = [1.5, -0.25, 9]) => ({
  observation: [{ name: 'energy', value: 0.5 }, { name: 'Forge.offset', value: -1 }],
  action_masks, q_values, epsilon: 0.05, position: [1, 0.5, 3],
})
const panel = props => mount(AgentBehaviorPanel, { props: {
  action: 0, actionLabels: labels, entry: entry([true, true, true]), successor: null,
  resolution: { attempted: null, resolved: null, fell_through: [] }, presentation: null, mapped: false, progress: null, ...props,
} })
const row = (wrapper, index) => wrapper.get(`[data-action="${index}"]`)

it('shows a policy that alternates between two legal actions as legal each time', async () => {
  const wrapper = panel()
  // Each choice closes the action just taken, so the successor mask must not judge the choice.
  for (const action of [0, 1, 0, 1]) {
    await wrapper.setProps({
      action, entry: entry([action === 0, action === 1, false]),
      successor: { observation: null, action_masks: [action === 1, action === 0, false], position: null },
    })
    expect(row(wrapper, action).text()).toContain('chosen')
    expect(row(wrapper, action).get('[data-column="legal"]').text()).toBe('legal')
    expect(row(wrapper, action).get('[data-column="next"]').text()).toBe('not legal')
  }
})

it('shows signed scores, legality and exploration without a confidence or a favourite', () => {
  const text = panel({ entry: entry([true, true, false]) }).text()
  const wrapper = panel({ entry: entry([true, true, false]) })
  expect([0, 1, 2].map(index => row(wrapper, index).findAll('td')[0].text())).toEqual(['1.5', '-0.25', '9'])
  expect(row(wrapper, 2).get('[data-column="legal"]').text()).toBe('not legal')
  expect(wrapper.get('[data-section="exploration"]').text()).toContain('ε = 0.05')
  expect(text).not.toMatch(/confiden|confident|favou?rite|%/i)
})

it('names the second offer when the first refused', () => {
  const wrapper = panel({ action: 2, resolution: {
    attempted: 'INTERACT', resolved: 'Bell', fell_through: [{ offer: 'Gate', reason: 'item.key > 0' }],
  } })
  expect(wrapper.get('[data-resolved]').text()).toBe('Target used: Bell')
  expect(wrapper.get('[data-fell-through]').text()).toContain('Gate was open and refused. Reason: item.key > 0')
})

it('says a reason is withheld instead of leaving it out', () => {
  const wrapper = panel({ resolution: { attempted: 'INTERACT', resolved: null, fell_through: [{ offer: 'Gate', reason: null }] } })
  expect(wrapper.get('[data-fell-through]').text()).toContain('The reason is withheld from this view.')
  expect(wrapper.get('[data-resolved]').text()).toBe('No offer was used.')
})

it('says refusals were not recorded, which differs from none', async () => {
  const wrapper = panel({ resolution: { attempted: 'INTERACT', resolved: 'Bell', fell_through: null } })
  expect(wrapper.get('[data-unrecorded]').text()).toBe('It is not reported which offers refused.')
  await wrapper.setProps({ resolution: { attempted: 'INTERACT', resolved: 'Bell', fell_through: [] } })
  expect(wrapper.find('[data-unrecorded]').exists()).toBe(false)
})

it('shows a dash without a tooltip for a score that is not a number', () => {
  const cell = row(panel({ entry: entry([true, true, true], [null, 2, 3]) }), 0).findAll('td')[0]
  expect([cell.text(), cell.attributes('title')]).toEqual(['—', undefined])
})

it('says a reading was not supplied instead of assuming one', () => {
  const wrapper = panel({ entry: { observation: null, action_masks: null, q_values: [1, 2], epsilon: null, position: null }, resolution: null })
  expect(row(wrapper, 0).get('[data-column="legal"]').text()).toBe('—')
  expect(wrapper.get('[data-section="exploration"]').text()).toContain('ε = —')
  expect(wrapper.get('[data-section="choice"]').text()).toContain('does not supply how the choice resolved')
})

it('keeps what was not supplied apart from what did not happen', async () => {
  const bare = { observation: null, action_masks: null, q_values: null, epsilon: null, position: null }
  const wrapper = panel({ action: null, entry: bare, resolution: {} })
  expect(wrapper.get('.chosen').text()).toBe('Not supplied')
  expect(wrapper.get('[data-resolved]').text()).toBe('It is not reported whether an offer was used.')
  expect(wrapper.find('[data-unrecorded]').exists()).toBe(true)
  expect(wrapper.get('[data-section="scores"]').text()).toContain('Scores and legal actions are not supplied.')
  await wrapper.setProps({ entry: null, resolution: null })
  expect(wrapper.get('.chosen').text()).toBe('Waiting for a decision')
  expect(wrapper.get('[data-section="scores"]').text()).toContain('No decision received.')
})

it('says the limit of a run is not supplied, which differs from having no checkpoint yet', async () => {
  const wrapper = panel({ progress: { kind: 'checkpoint', current: 7, total: null } })
  expect(wrapper.get('.learning-section').text()).toContain("Episode 7. The run's limit is not supplied.")
  await wrapper.setProps({ progress: { kind: 'checkpoint', current: null, total: null } })
  expect(wrapper.get('.learning-section').text()).toContain('Waiting for checkpoint')
})

it('names each observed value and keeps the choice apart from what it led to', () => {
  const wrapper = panel({ successor: { observation: [{ name: 'energy', value: 0.75 }], action_masks: [], position: [9, 9, 9] } })
  const readings = which => wrapper.get(`[data-observation="${which}"]`).findAll('div').map(row => [row.get('dt').text(), row.get('dd').text()])
  expect(readings('entry')).toEqual([['energy', '0.5'], ['Forge.offset', '-1']])
  expect(readings('successor')).toEqual([['energy', '0.75']])
})

it('gives the position of the choice as numbers of any rank where no map shows it', async () => {
  const wrapper = panel({ successor: { observation: null, action_masks: [], position: [9, 9, 9] } })
  expect(wrapper.get('[data-position]').text()).toBe('Chosen at: (1, 0.5, 3)')
  await wrapper.setProps({ entry: { ...entry([true]), position: null } })
  expect(wrapper.get('[data-position]').text()).toBe('Chosen at: no position reported')
  await wrapper.setProps({ mapped: true })
  expect(wrapper.find('[data-position]').exists()).toBe(false)
})
