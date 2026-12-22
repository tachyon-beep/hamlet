import { it, expect } from 'vitest'
import { mount } from '@vue/test-utils'
import { createPinia, setActivePinia } from 'pinia'
import { useSimulationStore } from '../stores/simulation'
import { frame, source } from '../stores/fixtures'
import RewardPanel from './RewardPanel.vue'

it('shows an external payment of 0.35 inside a delivered total of 1.35', () => {
  setActivePinia(createPinia())
  const store = useSimulationStore()
  store.handleMessage(source())
  store.handleMessage(frame(0, {
    reward: 1.35, extrinsic_reward: 0.35, intrinsic_reward: 1, cumulative_total_reward: 1.35,
    reward_metric: 'extrinsic', step_reward: 0.35, cumulative_reward: 0.35,
  }))
  const panel = mount(RewardPanel, { props: { transition: store.transition } })
  expect(panel.get('strong').text()).toBe('1.35')
  expect(panel.get('.ledger').text()).toMatch(/Extrinsic\s*0.35.*Intrinsic\s*1/)
  expect(panel.get('.metric').text()).toBe('Selected extrinsic · 0.35 this step · 0.35 total')
})
