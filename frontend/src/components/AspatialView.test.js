import { it, expect } from 'vitest'
import { mount } from '@vue/test-utils'
import AspatialView from './AspatialView.vue'

it('shows declared meters and invents no position, target or availability', () => {
  const wrapper = mount(AspatialView, { props: {
    meters: { agent_0: { meters: { vigor: 0.1 } } }, presentation: null,
    meterMetadata: [{ name: 'vigor', index: 0, bounds: { min: 0, max: 1 } }],
  } })
  expect(wrapper.get('[data-meter="vigor"]').text()).toContain('0.10')
  expect(wrapper.text()).not.toMatch(/ready|available|\(\d/i)
})

it('says that no meter is supplied, once a decision has arrived', async () => {
  const wrapper = mount(AspatialView, { props: { meters: {}, presentation: null, meterMetadata: [] } })
  expect(wrapper.find('[data-unsupplied]').exists()).toBe(false)
  await wrapper.setProps({ meters: { agent_0: { meters: {} } } })
  expect(wrapper.get('[data-unsupplied]').text()).toBe('No meter is supplied.')
})
