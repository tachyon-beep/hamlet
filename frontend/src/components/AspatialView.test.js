import { describe, it, expect } from 'vitest'
import { mount } from '@vue/test-utils'
import AspatialView from './AspatialView.vue'

// An aspatial pack has no movement: INTERACT is index 0 here, not 4, and the custom
// action has an arbitrary name. Labels come from the server, never from a fixed table.
const actionLabels = { 0: 'INTERACT', 1: 'BARTER' }
const actionNames = { 0: 'INTERACT', 1: 'BARTER' }

function mountView(labels = actionLabels) {
  return mount(AspatialView, {
    props: {
      meters: {}, meterMetadata: [], presentation: null, affordances: [],
      currentStep: 0, lastAction: null, lastAffordance: 'MARKET', actionLabels: labels, actionNames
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

  it('keys the affordance column on the canonical name when a pack relabels INTERACT', async () => {
    const wrapper = mountView({ 0: 'USE', 1: 'TRADE' })
    await wrapper.setProps({ currentStep: 1, lastAction: 0 })
    await wrapper.setProps({ currentStep: 2, lastAction: 1 })
    const log = wrapper.vm.recentActions
    expect(log.map(a => a.actionName)).toEqual(['TRADE', 'USE'])
    expect(log.map(a => a.affordance)).toEqual([null, 'MARKET'])
  })
})
