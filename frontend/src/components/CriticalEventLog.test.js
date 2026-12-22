import { mount } from '@vue/test-utils'
import { it, expect } from 'vitest'
import CriticalEventLog from './CriticalEventLog.vue'

it('counts log entries without inferring a health verdict from history or a cleared log', async () => {
  const event = { meterName: 'alert', label: 'Alert', display: '4', note: 'Above 3' }
  const events = Array.from({ length: 11 }, (_, id) => ({ ...event, id, cursor: id, episode: 4, tick: id, withdrawn: false }))
  const log = mount(CriticalEventLog, { props: { events } })
  expect(log.get('[role="status"]').text()).toContain('11 logged alerts')
  expect(log.findAll('.event-item')).toHaveLength(10)
  expect(log.get('.event-item').text()).toContain('Episode 4 · tick 10')
  await log.get('.clear-button').trigger('click')
  expect(log.emitted('clear')).toHaveLength(1)
  await log.setProps({ events: [] })
  expect(log.get('[role="status"]').text()).toContain('No logged alerts')
  expect(log.get('[role="status"]').text()).toContain('each supplied meter')
  expect(log.text()).not.toMatch(/healthy|inside its declared/)
})
