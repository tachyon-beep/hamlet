import { it, expect } from 'vitest'
import { mount } from '@vue/test-utils'
import MinimalControls from './MinimalControls.vue'

it('shows the speed the server reports, not the one just asked for', async () => {
  const controls = mount(MinimalControls, { props: { speed: 1, checkpointPlay: false } })
  await controls.get('#speed').setValue(4)
  expect(controls.emitted('set-speed')).toEqual([[4]])
  expect([controls.get('.speed-label').text(), controls.get('#speed').element.value]).toEqual(['1x', '1'])
  await controls.setProps({ speed: 4 })
  expect([controls.get('.speed-label').text(), controls.get('#speed').element.value]).toEqual(['4x', '4'])
  await controls.setProps({ speed: null })
  expect(controls.find('#speed').exists()).toBe(false)
})
