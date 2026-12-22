import { it, expect } from 'vitest'
import { mount } from '@vue/test-utils'
import TimeOfDayBar from './TimeOfDayBar.vue'

it('labels the decision before the rollover and the first decision after it', async () => {
  const clock = mount(TimeOfDayBar, { props: { timeOfDay: 6, dayLength: 7, decisionTick: 6 } })
  expect(clock.text()).toContain('Phase 6 / 7')
  expect(clock.text()).toContain('Day 1')
  await clock.setProps({ timeOfDay: 0, decisionTick: 7 })
  expect(clock.text()).toContain('Phase 0 / 7')
  expect(clock.text()).toContain('Day 2')
})

it('respects phases above 23 and keeps the hour display for 24-tick days', async () => {
  const clock = mount(TimeOfDayBar, { props: { timeOfDay: 30, dayLength: 50, decisionTick: 80 } })
  expect(clock.text()).toContain('Phase 30 / 50')
  expect(clock.get('.time-progress').attributes('style')).toContain('width: 60%')
  await clock.setProps({ timeOfDay: 12, dayLength: 24, decisionTick: 12 })
  expect(clock.text()).toContain('12 PM')
})
