import { describe, it, expect } from 'vitest'
import { mount } from '@vue/test-utils'
import { createPinia } from 'pinia'
import Grid from './Grid.vue'
import { CELL_SIZE } from '../utils/constants'

function mountGrid(grid, substrate = { kind: 'grid', rank: 2 }) {
  return mount(Grid, { props: { grid, substrate }, global: { plugins: [createPinia()] } })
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
})
