import { it, expect } from 'vitest'
import { mount } from '@vue/test-utils'
import MinimalControls from './MinimalControls.vue'

it('shows the speed the server reports, not the one just asked for', async () => {
  const controls = mount(MinimalControls, { props: { speed: 1, sourceKind: 'training' } })
  await controls.get('#speed').setValue(4)
  expect(controls.emitted('set-speed')).toEqual([[4]])
  expect([controls.get('.speed-label').text(), controls.get('#speed').element.value]).toEqual(['1x', '1'])
  await controls.setProps({ speed: 4 })
  expect([controls.get('.speed-label').text(), controls.get('#speed').element.value]).toEqual(['4x', '4'])
  await controls.setProps({ speed: null })
  expect(controls.find('#speed').exists()).toBe(false)
})

it.each([
  ['checkpoint', true],
  ['fresh_policy', true],
  ['training', false],
  ['recording', false],
  [null, false],
])('offers to load a save while following %s: %s', (sourceKind, offered) => {
  const controls = mount(MinimalControls, { props: { speed: 1, sourceKind } })
  expect(controls.find('.refresh-button').exists()).toBe(offered)
  expect(controls.find('.auto-button').exists()).toBe(offered)
})
