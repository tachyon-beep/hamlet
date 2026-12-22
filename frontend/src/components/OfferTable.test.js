import { it, expect } from 'vitest'
import { mount } from '@vue/test-utils'
import OfferTable from './OfferTable.vue'
import { offer } from '../stores/fixtures'

const deployed = (name, coordinates = null) => ({ name, label: name, coordinates })
const table = props => mount(OfferTable, { props: { offers: [], readings: [], resolved: null, presentation: null, ...props } })
const cells = (wrapper, name) => Object.fromEntries(
  wrapper.get(`[data-offer="${name}"]`).findAll('td').map(cell => [cell.attributes('data-column'), cell.text()])
)

it('shows four interaction ticks, two interruptions and no completion as three separate facts', () => {
  const wrapper = table({
    offers: [deployed('Forge')],
    readings: [offer('Forge', { occupied_ticks: 6, arrivals: 3, interaction_ticks: 4, interruptions: 2, completions: 0 })],
  })
  expect(wrapper.findAll('thead th').map(cell => cell.text()).slice(3)).toEqual(
    ['Ticks occupied', 'Arrivals', 'Interaction ticks', 'Interruptions', 'Completions']
  )
  expect(cells(wrapper, 'Forge')).toMatchObject({
    occupied_ticks: '6', arrivals: '3', interaction_ticks: '4', interruptions: '2', completions: '0',
  })
  expect(wrapper.text()).not.toMatch(/favou?rite|visits/i)
})

it('says why a count is missing, for the offers it concerns', async () => {
  const reason = 'Nothing tells where the episode began.'
  const readings = [offer('Forge', { occupied_ticks: 4, arrivals: null, uncounted: reason }), offer('Bell', { arrivals: 2 })]
  const wrapper = table({ offers: [deployed('Forge'), deployed('Bell')], readings })
  expect(cells(wrapper, 'Forge')).toMatchObject({ occupied_ticks: '4', arrivals: '—' })
  expect(wrapper.findAll('[data-uncounted]').map(note => note.text())).toEqual([`Forge · ${reason}`])
  await wrapper.setProps({ readings: readings.map(reading => ({ ...reading, uncounted: 'This world has no places.' })) })
  expect(wrapper.findAll('[data-uncounted]').map(note => note.text())).toEqual(['This world has no places.'])
  await wrapper.setProps({ readings: [offer('Forge'), offer('Bell')] })
  expect(wrapper.find('[data-uncounted]').exists()).toBe(false)
})

it('lists all six deployed offers, including those never visited and one with no reading', () => {
  const names = ['A', 'B', 'C', 'D', 'E', 'F']
  const wrapper = table({
    offers: names.map(name => deployed(name)),
    readings: names.slice(0, 5).map((name, index) => offer(name, { available: index !== 1, arrivals: index === 0 ? 2 : 0 })),
  })
  expect(wrapper.findAll('[data-offer]').map(row => row.attributes('data-offer'))).toEqual(names)
  expect(cells(wrapper, 'A')).toMatchObject({ available: 'Open', arrivals: '2' })
  expect(cells(wrapper, 'B')).toMatchObject({ available: 'Closed', arrivals: '0', completions: '0' })
  expect(cells(wrapper, 'F')).toMatchObject({ available: 'Not supplied', arrivals: '—' })
})

it('keeps the readings of an offer that the source does not list, without guessing its position', () => {
  const readings = [offer('Bell'), offer('Gate', { available: null, completions: 3 })]
  const wrapper = table({ offers: [deployed('Bell', [2, 1])], readings })
  expect(wrapper.findAll('[data-offer]').map(row => row.attributes('data-offer'))).toEqual(['Bell', 'Gate'])
  expect(cells(wrapper, 'Gate')).toMatchObject({ position: 'no position reported', available: 'Not supplied', completions: '3' })
})

it('keeps a withheld list of offers apart from a level without any', async () => {
  const wrapper = table({ offers: null })
  expect(wrapper.text()).toBe('OffersThe full list of offers is not supplied.')
  await wrapper.setProps({ readings: [offer('Gate')] })
  expect(wrapper.text()).toContain('The full list of offers is not supplied.')
  expect(cells(wrapper, 'Gate').completions).toBe('0')
  await wrapper.setProps({ offers: [], readings: [] })
  expect(wrapper.text()).toBe('OffersThis level has no offers.')
})

it('prints positions of any rank as numbers and invents none', () => {
  const wrapper = table({ offers: [deployed('Deep', [1, 2, 3, 4]), deployed('Line', [0.5]), deployed('Nowhere')] })
  expect(['Deep', 'Line', 'Nowhere'].map(name => cells(wrapper, name).position)).toEqual(['(1, 2, 3, 4)', '(0.5)', 'no position reported'])
})

it('marks the recorded target even where another offer shares its position', () => {
  const wrapper = table({ offers: [deployed('Front', [1, 1]), deployed('Back', [1, 1])], resolved: 'Back' })
  expect(wrapper.get('[data-offer="Back"]').text()).toContain('target')
  expect(wrapper.get('[data-offer="Front"]').text()).not.toContain('target')
})

it('colours an offer from its declaration or not at all', () => {
  const presentation = { meters: {}, affordances: { Job: { label: 'Work', icon: null, color: '#336699' } } }
  const wrapper = table({ offers: [deployed('Bed'), deployed('Job')], presentation })
  const swatch = name => wrapper.get(`[data-offer="${name}"] .swatch`).element.style.background
  expect(swatch('Bed')).toBe('')
  expect(swatch('Job')).toMatch(/#336699|rgb\(51, 102, 153\)/)
})
