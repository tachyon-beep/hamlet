import { describe, it, expect } from 'vitest'
import { mount } from '@vue/test-utils'
import MeterPanel from './MeterPanel.vue'

// Two declared meters, in compiled index order: a wide-range one first, then a unit-range
// one. Names are deliberately arbitrary — nothing may key on them.
const meterMetadata = [
  { name: 'coins', index: 0, bounds: { min: 0, max: 999999 } },
  { name: 'vigor', index: 1, bounds: { min: 0, max: 1 } }
]

const agentMeters = { agent_0: { meters: { vigor: 0.1, coins: 22.5 } } }

function mountPanel(presentation = null, meters = agentMeters) {
  return mount(MeterPanel, {
    props: { agentMeters: meters, meterMetadata, presentation, dependencies: [], capProgress: 0.25, agentAge: 48 }
  })
}

describe('MeterPanel', () => {
  it('reports elapsed ticks without inventing a calendar or replay cap', async () => {
    const wrapper = mountPanel()
    const row = wrapper.get('[data-meter="age"]')
    expect(row.text()).toContain('48 ticks')
    expect(row.get('[role="progressbar"]').attributes('aria-valuenow')).toBe('25')
    await wrapper.setProps({ agentAge: 1, capProgress: null })
    expect(row.get('.meter-value').text()).toBe('1 tick')
    expect(row.find('[role="progressbar"]').exists()).toBe(false)
    expect(row.text()).not.toContain('cap')
  })

  it('says that elapsed ticks or meters are not supplied instead of showing none', async () => {
    const wrapper = mountPanel(null, { agent_0: { meters: {} } })
    expect(wrapper.get('[data-unsupplied]').text()).toBe('No meter is supplied.')
    await wrapper.setProps({ agentAge: null, agentMeters })
    expect(wrapper.get('[data-meter="age"] .meter-value').text()).toBe('— ticks')
    expect(wrapper.find('[data-unsupplied]').exists()).toBe(false)
    await wrapper.setProps({ agentMeters: {} })
    expect(wrapper.text()).toContain('Agent meters appear with the first decision.')
  })

  it('labels steps against the cap as progress to the cap', () => {
    const row = mountPanel().get('[data-meter="age"]')
    expect(row.text()).toContain('Progress to the step cap')
    expect(row.get('[role="progressbar"]').attributes('aria-label')).toBe('Progress to the step cap')
    expect(row.text()).not.toMatch(/life|age/i)
  })

  it('shows declared writers as possible causes of their own variable, never as observed ones', async () => {
    const wrapper = mountPanel()
    expect(wrapper.find('.meter-writers').exists()).toBe(false)
    await wrapper.setProps({ dependencies: [
      { variable: 'coins', writer: 'Bank', kind: 'affordance', reads: ['vigor', 'rate'] },
      { variable: 'coins', writer: 'BARTER', kind: 'action', reads: [] },
      { variable: 'elsewhere', writer: 'Mill', kind: 'rule', reads: ['coins'] },
    ] })
    const hints = wrapper.get('[data-meter="coins"] .meter-writers')
    expect(hints.get('summary').text()).toBe('Possible causes')
    expect(hints.text()).toContain('Not observed on this tick')
    expect(hints.findAll('[data-writer]').map(writer => writer.text())).toEqual([
      'Bank (affordance) · reads vigor, rate', 'BARTER (action)',
    ])
    expect(wrapper.find('[data-meter="vigor"] .meter-writers').exists()).toBe(false)
    expect(wrapper.text()).not.toContain('Mill')
  })

  it('renders meters as one flat list in compiled order, not object-key order', () => {
    const wrapper = mountPanel()
    const rows = wrapper.findAll('[data-meter]')
    const names = rows.map(r => r.attributes('data-meter'))
    // agentMeters lists vigor before coins; compiled order says coins first.
    expect(names.slice(0, 2)).toEqual(['coins', 'vigor'])
    // Age bar is still present, after the declared meters.
    expect(names[2]).toBe('age')
  })

  it('with presentation null shows honest raw values — no $ or % anywhere', () => {
    const wrapper = mountPanel(null)
    const text = wrapper.text()
    expect(text).not.toContain('$')
    expect(text).not.toContain('%')
    expect(wrapper.find('[data-meter="coins"] .meter-value').text()).toBe('23')
    expect(wrapper.find('[data-meter="vigor"] .meter-value').text()).toBe('0.10')
  })

  it('bar width and aria-valuenow are the percentage of the declared range', () => {
    const wrapper = mountPanel()
    const coinsBar = wrapper.find('[data-meter="coins"] [role="progressbar"]')
    const coinsPct = Number(coinsBar.attributes('aria-valuenow'))
    expect(coinsPct).toBeLessThan(1)          // 22.5 / 999999 — not pegged
    expect(coinsPct).toBeGreaterThan(0)
    const vigorBar = wrapper.find('[data-meter="vigor"] [role="progressbar"]')
    expect(Number(vigorBar.attributes('aria-valuenow'))).toBeCloseTo(10)
    expect(vigorBar.attributes('style')).toContain('width: 10%')
  })

  it('shows $ only when a currency presentation is declared for the meter', () => {
    const presentation = {
      meters: { coins: { label: 'Cash', format: { kind: 'currency', symbol: '$', decimals: 0 }, color: '#fbbf24' } },
      affordances: {}
    }
    const wrapper = mountPanel(presentation)
    const coins = wrapper.find('[data-meter="coins"]')
    expect(coins.find('.meter-value').text()).toBe('$23')
    expect(coins.find('.meter-name').text()).toBe('Cash')
    // jsdom normalises hex colours to rgb(); #fbbf24 === rgb(251, 191, 36)
    expect(coins.find('[role="progressbar"]').attributes('style')).toMatch(/#fbbf24|rgb\(251, 191, 36\)/)
    // The undeclared meter stays honest.
    expect(wrapper.find('[data-meter="vigor"] .meter-value').text()).toBe('0.10')
  })

  it('marks critical state and its note from declared thresholds only', () => {
    const plain = { kind: 'plain', decimals: 2 }
    const presentation = {
      meters: {
        vigor: { label: 'Vigor', format: plain, color: null, critical_below: 0.2, critical_above: null },
        coins: { label: 'Coins', format: { kind: 'plain', decimals: 0 }, color: null, critical_below: null, critical_above: null }
      },
      affordances: {}
    }
    const wrapper = mountPanel(presentation)
    const vigor = wrapper.find('[data-meter="vigor"]')
    expect(vigor.classes()).toContain('critical')
    expect(vigor.find('.meter-critical-note').text()).toBe('⚠ critical below 0.20')
    const coins = wrapper.find('[data-meter="coins"]')
    expect(coins.classes()).not.toContain('critical')
    expect(coins.find('.meter-critical-note').exists()).toBe(false)
    // A healthy value keeps the declared threshold and loses the warning sign.
    const healthy = mountPanel({ ...presentation, meters: { ...presentation.meters, vigor: { ...presentation.meters.vigor, critical_below: 0.05 } } })
    expect(healthy.find('[data-meter="vigor"] .meter-critical-note').text()).toBe('critical below 0.05')
    // Without a declaration nothing is critical, however low.
    const bare = mountPanel(null).find('[data-meter="vigor"]')
    expect(bare.classes()).not.toContain('critical')
    expect(bare.find('.meter-critical-note').exists()).toBe(false)
  })

  it('color null ramps by fraction of the declared range', () => {
    const entry = { label: 'Vigor', format: { kind: 'plain', decimals: 2 }, color: null, critical_below: null, critical_above: null }
    const wrapper = mountPanel({ meters: { vigor: entry }, affordances: {} })
    // 0.1 of [0, 1] is below the 0.3 ramp step.
    expect(wrapper.find('[data-meter="vigor"] [role="progressbar"]').attributes('style')).toContain('var(--color-error)')
  })

  it('skips declared meters absent from the agent payload', () => {
    const wrapper = mountPanel(null, { agent_0: { meters: { vigor: 0.5 } } })
    const names = wrapper.findAll('[data-meter]').map(r => r.attributes('data-meter'))
    expect(names).toEqual(['vigor', 'age'])
  })

  it('renders no meter rows when the server sent no metadata', () => {
    const wrapper = mount(MeterPanel, {
      props: { agentMeters, meterMetadata: [], presentation: null, dependencies: [], capProgress: 0, agentAge: 0 }
    })
    const names = wrapper.findAll('[data-meter]').map(r => r.attributes('data-meter'))
    expect(names).not.toContain('coins')
    expect(names).not.toContain('vigor')
  })

  it('does not special-case any meter name in the rendered markup', () => {
    // Render with a completely different vocabulary and assert output shape is identical.
    const alt = [
      { name: 'zeta', index: 0, bounds: { min: 0, max: 999999 } },
      { name: 'omega', index: 1, bounds: { min: 0, max: 1 } }
    ]
    const a = mountPanel().html().replace(/coins/g, 'N1').replace(/Coins/g, 'N1c').replace(/vigor/g, 'N2').replace(/Vigor/g, 'N2c')
    const b = mount(MeterPanel, {
      props: { agentMeters: { agent_0: { meters: { omega: 0.1, zeta: 22.5 } } }, meterMetadata: alt, presentation: null, dependencies: [], capProgress: 0.25, agentAge: 48 }
    }).html().replace(/zeta/g, 'N1').replace(/Zeta/g, 'N1c').replace(/omega/g, 'N2').replace(/Omega/g, 'N2c')
    expect(b).toBe(a)
  })
})
