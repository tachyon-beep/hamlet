import { describe, it, expect } from 'vitest'
import {
  getMeterFraction,
  getMeterPercentage,
  formatMeterValue,
  criticalMargin,
  criticalNote,
  isMeterCritical,
  meterColor,
  meterLabel,
  affordanceIcon,
  affordanceColor,
  affordanceGlyph,
  affordanceLabel,
  formatCoordinates,
  formatNumber,
  nameGlyph,
  capitalize
} from './formatting'

const UNIT = { min: 0, max: 1 }
const MONEY_BOUNDS = { min: 0, max: 999999 }

describe('getMeterFraction / getMeterPercentage', () => {
  it('maps a value onto its declared range', () => {
    expect(getMeterFraction(0.85, UNIT)).toBeCloseTo(0.85)
    expect(getMeterPercentage(0.85, UNIT)).toBeCloseTo(85)
    expect(getMeterFraction(50, { min: 0, max: 200 })).toBeCloseTo(0.25)
    expect(getMeterFraction(0, { min: -1, max: 1 })).toBeCloseTo(0.5)
  })

  it('does not peg a wide-range meter — money 22.5 in [0, 999999] is ~0.00225%', () => {
    const pct = getMeterPercentage(22.5, MONEY_BOUNDS)
    expect(pct).toBeCloseTo(0.00225, 5)
    expect(pct).toBeLessThan(1)
    expect(pct).not.toBe(100)
  })

  it('clamps to [0, 1] / [0, 100]', () => {
    expect(getMeterFraction(1.5, UNIT)).toBe(1)
    expect(getMeterFraction(-0.5, UNIT)).toBe(0)
    expect(getMeterPercentage(7, UNIT)).toBe(100)
  })

  it('handles a degenerate range without dividing by zero', () => {
    expect(getMeterFraction(3, { min: 3, max: 3 })).toBe(0)
  })
})

describe('formatMeterValue — honest default (no presentation entry)', () => {
  it('renders energy 0.85 in [0, 1] as "0.85" — no percent sign', () => {
    expect(formatMeterValue(0.85, UNIT, null)).toBe('0.85')
  })

  it('renders money 22.5 in [0, 999999] as the raw value, never "$2250"', () => {
    const shown = formatMeterValue(22.5, MONEY_BOUNDS, null)
    expect(shown).toBe('23')
    expect(shown).not.toContain('$')
    expect(shown).not.toContain('%')
    expect(shown).not.toBe('$2250')
  })

  it('derives precision from the declared range', () => {
    expect(formatMeterValue(0.5, { min: 0, max: 1 }, null)).toBe('0.50')
    expect(formatMeterValue(42.25, { min: 0, max: 100 }, null)).toBe('42.3')
    expect(formatMeterValue(1234.5, { min: 0, max: 5000 }, null)).toBe('1235')
  })

  it('never emits $ or % by default, whatever the range', () => {
    for (const bounds of [UNIT, { min: 0, max: 100 }, MONEY_BOUNDS]) {
      const s = formatMeterValue(0.5, bounds, null)
      expect(s).not.toMatch(/[$%]/)
    }
    expect(formatMeterValue(0.5, UNIT, undefined)).not.toMatch(/[$%]/)
  })
})

describe('formatMeterValue — declared presentation formats', () => {
  it('currency: symbol + raw value at declared decimals', () => {
    const entry = { label: 'Money', format: { kind: 'currency', symbol: '$', decimals: 0 }, color: '#fbbf24' }
    expect(formatMeterValue(22.5, MONEY_BOUNDS, entry)).toBe('$23')
    const twoDp = { ...entry, format: { kind: 'currency', symbol: '€', decimals: 2 } }
    expect(formatMeterValue(22.5, MONEY_BOUNDS, twoDp)).toBe('€22.50')
  })

  it('percent: percentage of the declared range', () => {
    const entry = { label: 'Energy', format: { kind: 'percent', decimals: 0 }, color: '#10b981' }
    expect(formatMeterValue(0.85, UNIT, entry)).toBe('85%')
    expect(formatMeterValue(50, { min: 0, max: 200 }, entry)).toBe('25%')
    const oneDp = { ...entry, format: { kind: 'percent', decimals: 1 } }
    expect(formatMeterValue(0.856, UNIT, oneDp)).toBe('85.6%')
  })

  it('plain: raw value at declared decimals', () => {
    const entry = { label: 'X', format: { kind: 'plain', decimals: 3 }, color: '#fff' }
    expect(formatMeterValue(0.85, UNIT, entry)).toBe('0.850')
    expect(formatMeterValue(22.5, MONEY_BOUNDS, { ...entry, format: { kind: 'plain', decimals: 1 } })).toBe('22.5')
  })

  it('rejects an unknown format kind loudly rather than guessing', () => {
    const entry = { label: 'X', format: { kind: 'hex', decimals: 0 }, color: '#fff' }
    expect(() => formatMeterValue(1, UNIT, entry)).toThrow()
  })
})

describe('isMeterCritical / criticalMargin', () => {
  const below = { label: 'A', format: { kind: 'plain', decimals: 2 }, color: null, critical_below: 0.2, critical_above: null }
  const above = { label: 'B', format: { kind: 'plain', decimals: 2 }, color: null, critical_below: null, critical_above: 0.8 }
  const both = { label: 'C', format: { kind: 'plain', decimals: 2 }, color: null, critical_below: 0.2, critical_above: 0.8 }
  const neither = { label: 'D', format: { kind: 'plain', decimals: 0 }, color: null, critical_below: null, critical_above: null }

  it('critical_below: critical strictly below the declared threshold', () => {
    expect(isMeterCritical(0.1, UNIT, below)).toBe(true)
    expect(isMeterCritical(0.19, UNIT, below)).toBe(true)
    expect(isMeterCritical(0.2, UNIT, below)).toBe(false)
    expect(isMeterCritical(0.9, UNIT, below)).toBe(false)
  })

  it('critical_above: critical strictly above the declared threshold', () => {
    expect(isMeterCritical(0.9, UNIT, above)).toBe(true)
    expect(isMeterCritical(0.81, UNIT, above)).toBe(true)
    expect(isMeterCritical(0.8, UNIT, above)).toBe(false)
    expect(isMeterCritical(0.1, UNIT, above)).toBe(false)
  })

  it('both thresholds: critical outside either one', () => {
    expect(isMeterCritical(0.1, UNIT, both)).toBe(true)
    expect(isMeterCritical(0.5, UNIT, both)).toBe(false)
    expect(isMeterCritical(0.9, UNIT, both)).toBe(true)
  })

  it('no declared threshold: never critical, however low', () => {
    expect(isMeterCritical(0, MONEY_BOUNDS, neither)).toBe(false)
    expect(isMeterCritical(999999, MONEY_BOUNDS, neither)).toBe(false)
    expect(criticalMargin(0, MONEY_BOUNDS, neither)).toBeNull()
  })

  it('margin is a fraction of the declared range, not a [0,1] assumption', () => {
    const wide = { ...below, critical_below: 40 }
    expect(criticalMargin(30, { min: 0, max: 200 }, wide)).toBeCloseTo(-0.05)
    expect(criticalMargin(60, { min: 0, max: 200 }, wide)).toBeCloseTo(0.1)
    expect(isMeterCritical(30, { min: 0, max: 200 }, wide)).toBe(true)
    expect(criticalMargin(0.5, UNIT, both)).toBeCloseTo(0.3)
  })

  it('no presentation entry is never critical', () => {
    expect(isMeterCritical(0, UNIT, null)).toBe(false)
    expect(isMeterCritical(0, UNIT, undefined)).toBe(false)
    expect(criticalMargin(0, UNIT, null)).toBeNull()
  })
})

describe('criticalNote', () => {
  const entry = (b, a) => ({ label: 'X', format: { kind: 'plain', decimals: 2 }, color: null, critical_below: b, critical_above: a })

  it('states the declared thresholds in the declared format', () => {
    expect(criticalNote(UNIT, entry(0.2, null))).toBe('critical below 0.20')
    expect(criticalNote(UNIT, entry(null, 0.8))).toBe('critical above 0.80')
    expect(criticalNote(UNIT, entry(0.2, 0.8))).toBe('critical below 0.20 or above 0.80')
  })

  it('is empty without a threshold or an entry', () => {
    expect(criticalNote(UNIT, entry(null, null))).toBe('')
    expect(criticalNote(UNIT, null)).toBe('')
  })
})

describe('meterColor', () => {
  const entry = color => ({ label: 'X', format: { kind: 'plain', decimals: 2 }, color, critical_below: null, critical_above: null })

  it('uses a declared colour', () => {
    expect(meterColor(0.05, UNIT, entry('#4caf50'))).toBe('#4caf50')
  })

  it('color null ramps by the fraction of the declared range (0.6 and 0.3)', () => {
    expect(meterColor(0.61, UNIT, entry(null))).toBe('var(--color-success)')
    expect(meterColor(0.6, UNIT, entry(null))).toBe('var(--color-warning)')
    expect(meterColor(0.31, UNIT, entry(null))).toBe('var(--color-warning)')
    expect(meterColor(0.3, UNIT, entry(null))).toBe('var(--color-error)')
    expect(meterColor(150, { min: 0, max: 200 }, entry(null))).toBe('var(--color-success)')
  })

  it('no entry ramps the same way', () => {
    expect(meterColor(0.1, UNIT, null)).toBe('var(--color-error)')
  })
})

describe('meterLabel', () => {
  it('uses the declared label when present, else a capitalised name', () => {
    expect(meterLabel('money', { label: 'Cash', format: { kind: 'plain', decimals: 0 }, color: '#fff' })).toBe('Cash')
    expect(meterLabel('money', null)).toBe('Money')
    expect(meterLabel('drink_water', undefined)).toBe('Drink_water')
  })
})

describe('nameGlyph / affordanceGlyph / affordanceIcon', () => {
  const presentation = {
    meters: {},
    affordances: { EAT: { label: 'Eat', icon: '🍽️' } }
  }

  it('nameGlyph is deterministic and derived only from the name', () => {
    expect(nameGlyph('DRINK_WATER')).toBe('DW')
    expect(nameGlyph('EAT')).toBe('EA')
    expect(nameGlyph('CLEAN_HOUSE')).toBe('CH')
    expect(nameGlyph('brush teeth')).toBe('BT')
    expect(nameGlyph('a_b_c_d')).toBe('ABC')
    expect(nameGlyph('X')).toBe('X')
    expect(nameGlyph('')).toBe('')
    expect(nameGlyph('DRINK_WATER')).toBe(nameGlyph('DRINK_WATER'))
  })

  it('affordanceIcon prefers the payload icon, then the declared one, else null', () => {
    expect(affordanceIcon('EAT', presentation, '🥣')).toBe('🥣')
    expect(affordanceIcon('EAT', presentation, null)).toBe('🍽️')
    expect(affordanceIcon('EAT', presentation, undefined)).toBe('🍽️')
    expect(affordanceIcon('SLEEP', presentation, null)).toBeNull()
    expect(affordanceIcon('EAT', null, null)).toBeNull()
    expect(affordanceIcon('EAT', undefined)).toBeNull()
  })

  it('affordanceGlyph is the declared icon, else the name-derived abbreviation — never a table', () => {
    expect(affordanceGlyph('EAT', presentation, null)).toBe('🍽️')
    expect(affordanceGlyph('SLEEP', presentation, null)).toBe('SL')
    expect(affordanceGlyph('DRINK_WATER', null, null)).toBe('DW')
    expect(affordanceGlyph('WORK', null, '💼')).toBe('💼')
  })
})

describe('capitalize (unchanged)', () => {
  it('capitalises the first letter', () => {
    expect(capitalize('energy')).toBe('Energy')
    expect(capitalize('')).toBe('')
  })
})

it('prints readings with their sign and says when there is none', () => {
  expect([0.35, -2, 0, null, undefined, NaN].map(value => formatNumber(value))).toEqual(['0.35', '-2', '0', '—', '—', '—'])
})

it('prints coordinates of any rank and invents none', () => {
  expect(formatCoordinates([3])).toBe('(3)')
  expect(formatCoordinates([1, 2, 3, 4.5])).toBe('(1, 2, 3, 4.5)')
  expect(formatCoordinates(null)).toBe('no position reported')
  expect(formatCoordinates([])).toBe('no position reported')
})

it('takes an offer label and colour from the declaration only', () => {
  const presentation = { meters: {}, affordances: { Bed: { label: 'Cot', icon: null, color: '#123456' } } }
  expect([affordanceLabel('Bed', presentation), affordanceColor('Bed', presentation)]).toEqual(['Cot', '#123456'])
  expect([affordanceLabel('Job', presentation), affordanceColor('Job', presentation)]).toEqual(['Job', null])
  expect([affordanceLabel('Bed', null), affordanceColor('Bed', null)]).toEqual(['Bed', null])
})
