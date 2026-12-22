import { describe, it, expect } from 'vitest'
import { mount } from '@vue/test-utils'
import Grid from './Grid.vue'
import { CELL_SIZE } from '../utils/constants'

function mountGrid(grid, substrate = { kind: 'grid', rank: 2 }, props = {}) {
  return mount(Grid, { props: { grid, substrate, presentation: null, trail: [], progress: null, ...props } })
}

describe('Grid', () => {
  it('draws walls at the payload coordinates on a rectangular grid', () => {
    const wrapper = mountGrid({ width: 7, height: 3, blocked: [[3, 0], [3, 2]], agents: [], affordances: [] })
    expect(wrapper.get('svg').attributes('viewBox')).toBe(`0 0 ${7 * CELL_SIZE} ${3 * CELL_SIZE}`)
    expect(wrapper.findAll('.grid-wall').map(wall =>
      [Number(wall.attributes('x')) / CELL_SIZE, Number(wall.attributes('y')) / CELL_SIZE]
    )).toEqual([[3, 0], [3, 2]])
    wrapper.unmount()
  })

  it('renders a grid without walls when blocked is empty', () => {
    const wrapper = mountGrid({ width: 2, height: 3, blocked: [], agents: [], affordances: [] })
    expect(wrapper.findAll('.grid-cell')).toHaveLength(6)
    expect(wrapper.findAll('.grid-wall')).toHaveLength(0)
    wrapper.unmount()
  })

  it('shows an unrendered state when a spatial payload has no grid', () => {
    const wrapper = mountGrid(null, { kind: 'grid', rank: 3 })
    expect(wrapper.find('svg').exists()).toBe(false)
    expect(wrapper.text()).toContain('No grid view')
    wrapper.unmount()
  })

  it('colours a marker from its declaration and never from its name', () => {
    const affordances = [{ type: 'Bed', x: 0, y: 0 }, { type: 'Job', x: 1, y: 0 }]
    const presentation = { meters: {}, affordances: { Job: { label: 'Work', icon: null, color: '#336699' } } }
    const wrapper = mountGrid({ width: 2, height: 1, blocked: [], agents: [], affordances }, undefined, { presentation })
    const fill = name => wrapper.get(`[data-affordance-type="${name}"]`).element.style.fill
    expect(fill('Bed')).toBe('')
    expect(fill('Job')).toMatch(/#336699|rgb\(51, 102, 153\)/)
  })

  it('draws the recorded trail and interaction progress at the agent it is given', () => {
    const agents = [{ id: 'agent_0', x: 2, y: 0, color: 'blue' }]
    const wrapper = mountGrid({ width: 3, height: 1, blocked: [], agents, affordances: [] }, undefined,
      { trail: [{ x: 0, y: 0 }, { x: 1, y: 0 }], progress: 0.25 })
    expect(wrapper.findAll('.trail-dot').map(dot => Number(dot.attributes('cx')))).toEqual([50, 150])
    const progress = wrapper.get('.interaction-progress')
    expect([progress.attributes('cx'), progress.attributes('stroke-dasharray')]).toEqual(['250', '25 100'])
  })
})
