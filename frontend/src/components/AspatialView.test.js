import { describe, it, expect } from 'vitest'
import { mount } from '@vue/test-utils'
import AspatialView from './AspatialView.vue'

// An aspatial pack has no movement: INTERACT is index 0 here, not 4, and the custom
// action has an arbitrary name. Labels come from the server, never from a fixed table.
const actionLabels = { 0: 'INTERACT', 1: 'BARTER' }

function mountView() {
  return mount(AspatialView, {
    props: {
      meters: {}, meterMetadata: [], presentation: null, affordances: [],
      currentStep: 0, lastAction: null, lastAffordance: 'MARKET', actionLabels
    }
  })
}

describe('AspatialView', () => {
  it('names logged actions from the server labels and shows the affordance only on INTERACT', async () => {
    const wrapper = mountView()
    await wrapper.setProps({ currentStep: 1, lastAction: 1 })
    await wrapper.setProps({ currentStep: 2, lastAction: 0 })
    const log = wrapper.vm.recentActions
    expect(log.map(a => a.actionName)).toEqual(['INTERACT', 'BARTER'])
    expect(log.map(a => a.affordance)).toEqual(['MARKET', null])
  })
})
