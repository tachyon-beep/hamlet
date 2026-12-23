import { it, expect } from 'vitest'
import { mount } from '@vue/test-utils'
import AspatialView from './AspatialView.vue'
import MeterPanel from './MeterPanel.vue'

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

it.each([
  [0.2, null, 'var(--color-error)'],
  [0.55, null, 'var(--color-warning)'],
  [0.2, { color: 'teal' }, 'teal'],
  [0.55, { critical_below: 0.6 }, 'var(--color-warning)'],
])('colours a meter at %s as the side panel does', (value, declared, expected) => {
  const plain = { label: 'Vigor', format: { kind: 'plain', decimals: 2 }, color: null, critical_below: null, critical_above: null }
  const presentation = declared && { meters: { vigor: { ...plain, ...declared } } }
  const readings = { agent_0: { meters: { vigor: value } } }
  const meterMetadata = [{ name: 'vigor', index: 0, bounds: { min: 0, max: 1 } }]
  const dashboard = mount(AspatialView, { props: { meters: readings, presentation, meterMetadata } })
  const panel = mount(MeterPanel, {
    props: { agentMeters: readings, presentation, meterMetadata, dependencies: [], capProgress: null, agentAge: 1 },
  })
  const colour = wrapper => wrapper.get('[data-meter="vigor"] [role="progressbar"]').element.style.background
  expect(colour(dashboard)).toBe(expected)
  expect(colour(panel)).toBe(expected)
  // Past a declared threshold, both mark the meter without changing its colour.
  const critical = declared?.critical_below === 0.6
  expect(dashboard.get('[data-meter="vigor"]').text().includes('⚠')).toBe(critical)
  expect(panel.get('[data-meter="vigor"]').text().includes('⚠')).toBe(critical)
})
