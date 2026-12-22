/**
 * Formatting Utilities
 *
 * Reusable, pure formatting functions for consistent display.
 *
 * Presentation is DECLARED, honest by default, and never inferred from a variable's name.
 * Nothing in this module takes a meter or affordance name to decide how a value
 * looks: every meter function is driven by the meter's declared bounds (sent on the
 * `connected` message) plus an optional presentation entry from the pack's `presentation`
 * declaration. Absent a declaration, the honest default renders the raw value against its
 * declared range — no `%`, no `$` — and no meter is ever critical.
 */

/**
 * Capitalize the first letter of a string
 * @param {string} str - String to capitalize
 * @returns {string} Capitalized string
 */
export function capitalize(str) {
  if (!str) return ''
  return str.charAt(0).toUpperCase() + str.slice(1)
}

/**
 * Fraction of the declared range a value sits at.
 * @param {number} value - Raw meter value
 * @param {{min: number, max: number}} bounds - Declared bounds
 * @returns {number} clamp((value - min) / (max - min), 0, 1); 0 for a degenerate range
 */
export function getMeterFraction(value, bounds) {
  const range = bounds.max - bounds.min
  if (!(range > 0)) return 0
  const fraction = (value - bounds.min) / range
  return Math.max(0, Math.min(1, fraction))
}

/**
 * Percentage of the declared range a value sits at (for progress bars / aria-valuenow).
 * @param {number} value - Raw meter value
 * @param {{min: number, max: number}} bounds - Declared bounds
 * @returns {number} 0..100
 */
export function getMeterPercentage(value, bounds) {
  return getMeterFraction(value, bounds) * 100
}

/**
 * Decimal places for the honest default rendering, derived from the declared range:
 *   range <= 1   → 2 decimals  (e.g. 0.85)
 *   range <= 100 → 1 decimal   (e.g. 42.3)
 *   otherwise    → 0 decimals  (e.g. 23)
 * @param {{min: number, max: number}} bounds
 * @returns {number}
 */
function defaultDecimals(bounds) {
  const range = bounds.max - bounds.min
  if (range <= 1) return 2
  if (range <= 100) return 1
  return 0
}

/**
 * Format a meter value for display.
 *
 * With a declared presentation entry, its `format` is applied:
 *   - `plain`    → `value.toFixed(decimals)`
 *   - `percent`  → percentage of the declared range, `${pct.toFixed(decimals)}%`
 *   - `currency` → `${symbol}${value.toFixed(decimals)}`
 * Any other kind throws — the server validates the vocabulary, so a stray kind is a defect.
 *
 * Without one, the honest default: the raw value with precision from `defaultDecimals` (see
 * above). NEVER a `%` or a `$` — units are declared or they are absent.
 *
 * @param {number} value - Raw meter value
 * @param {{min: number, max: number}} bounds - Declared bounds
 * @param {{label: string, format: object, color: string}|null|undefined} entry - Declared presentation for this meter, if any
 * @returns {string}
 */
export function formatMeterValue(value, bounds, entry) {
  if (!entry) {
    return value.toFixed(defaultDecimals(bounds))
  }
  const format = entry.format
  switch (format.kind) {
    case 'plain':
      return value.toFixed(format.decimals)
    case 'percent':
      return `${getMeterPercentage(value, bounds).toFixed(format.decimals)}%`
    case 'currency':
      return `${format.symbol}${value.toFixed(format.decimals)}`
    default:
      throw new Error(`Unknown meter format kind: ${String(format.kind)}`)
  }
}

/**
 * How far a meter sits inside its declared critical thresholds, as a fraction of its declared
 * range: negative once it is past one. `critical_below` / `critical_above` come from the
 * pack's presentation entry; null on a side declares no cue there. Null when the meter has no
 * entry or no threshold (it can never be critical).
 * @param {number} value - Raw meter value
 * @param {{min: number, max: number}} bounds - Declared bounds
 * @param {{critical_below: number|null, critical_above: number|null}|null|undefined} entry
 * @returns {number|null}
 */
export function criticalMargin(value, bounds, entry) {
  if (!entry) return null
  const range = bounds.max - bounds.min
  if (!(range > 0)) return null
  const margins = []
  if (entry.critical_below !== null && entry.critical_below !== undefined) {
    margins.push((value - entry.critical_below) / range)
  }
  if (entry.critical_above !== null && entry.critical_above !== undefined) {
    margins.push((entry.critical_above - value) / range)
  }
  return margins.length ? Math.min(...margins) : null
}

/**
 * Whether a meter is critical: its value is past a declared threshold (below `critical_below`
 * or above `critical_above`). A meter without a threshold is never critical.
 * @param {number} value - Raw meter value
 * @param {{min: number, max: number}} bounds - Declared bounds
 * @param {{critical_below: number|null, critical_above: number|null}|null|undefined} entry
 * @returns {boolean}
 */
export function isMeterCritical(value, bounds, entry) {
  const margin = criticalMargin(value, bounds, entry)
  return margin !== null && margin < 0
}

/**
 * The threshold note for a meter, e.g. "critical below 0.20", formatted like its value.
 * Empty string when the meter declares no threshold.
 * @param {{min: number, max: number}} bounds - Declared bounds
 * @param {object|null|undefined} entry - Declared presentation for this meter
 * @returns {string}
 */
export function criticalNote(bounds, entry) {
  if (!entry) return ''
  const sides = []
  if (entry.critical_below !== null && entry.critical_below !== undefined) {
    sides.push(`below ${formatMeterValue(entry.critical_below, bounds, entry)}`)
  }
  if (entry.critical_above !== null && entry.critical_above !== undefined) {
    sides.push(`above ${formatMeterValue(entry.critical_above, bounds, entry)}`)
  }
  return sides.length ? `critical ${sides.join(' or ')}` : ''
}

/**
 * Bar colour: the declared colour, or, when the entry declares `color: null` or there is no
 * entry, a colour by value: green above 60% of the declared range, amber above 30%, red at or
 * below 30%.
 * @param {number} value - Raw meter value
 * @param {{min: number, max: number}} bounds - Declared bounds
 * @param {{color: string|null}|null|undefined} entry
 * @returns {string}
 */
export function meterColor(value, bounds, entry) {
  if (entry && entry.color) return entry.color
  const fraction = getMeterFraction(value, bounds)
  if (fraction > 0.6) return 'var(--color-success)'
  if (fraction > 0.3) return 'var(--color-warning)'
  return 'var(--color-error)'
}

/**
 * Display label for a meter: the declared label, else the capitalised name.
 * @param {string} name
 * @param {{label: string}|null|undefined} entry
 * @returns {string}
 */
export function meterLabel(name, entry) {
  return entry ? entry.label : capitalize(name)
}

/**
 * Deterministic abbreviation derived only from a name — the honest fallback glyph when no
 * icon is declared. Rule: split on non-alphanumerics; two or more words → the first letter of
 * each of the first three words; one word → its first two characters. Upper-cased.
 *   DRINK_WATER → DW, CLEAN_HOUSE → CH, EAT → EA, a_b_c_d → ABC, X → X
 * @param {string} name
 * @returns {string}
 */
export function nameGlyph(name) {
  if (!name) return ''
  const words = String(name).split(/[^A-Za-z0-9]+/).filter(Boolean)
  if (words.length === 0) return ''
  if (words.length >= 2) {
    return words.slice(0, 3).map(w => w.charAt(0)).join('').toUpperCase()
  }
  return words[0].slice(0, 2).toUpperCase()
}

/**
 * The declared icon for an affordance, or null. The per-affordance icon in the state payload
 * wins (the server already resolved it); otherwise the presentation's affordance entry.
 * @param {string} type - Affordance name
 * @param {{affordances: Object}|null|undefined} presentation
 * @param {string|null|undefined} iconFromPayload
 * @returns {string|null}
 */
export function affordanceIcon(type, presentation, iconFromPayload) {
  if (iconFromPayload) return iconFromPayload
  const entry = presentation && presentation.affordances ? presentation.affordances[type] : undefined
  return entry && entry.icon ? entry.icon : null
}

/**
 * Glyph rendered for an affordance: the declared icon if any, else `nameGlyph(type)`.
 * Never a lookup table.
 * @param {string} type - Affordance name
 * @param {{affordances: Object}|null|undefined} presentation
 * @param {string|null|undefined} iconFromPayload
 * @returns {string}
 */
export function affordanceGlyph(type, presentation, iconFromPayload) {
  return affordanceIcon(type, presentation, iconFromPayload) ?? nameGlyph(type)
}

/**
 * A reading in plain signed digits, or a dash when the source supplied none.
 * @param {number|null|undefined} value
 * @param {number} digits - Significant digits
 * @returns {string}
 */
export function formatNumber(value, digits = 6) {
  return Number.isFinite(value) ? String(Number(value.toPrecision(digits))) : '—'
}

/**
 * Coordinates of any rank as numbers, or a statement that none were reported.
 * @param {number[]|null|undefined} coordinates
 * @returns {string}
 */
export function formatCoordinates(coordinates) {
  if (!coordinates || coordinates.length === 0) return 'no position reported'
  return `(${coordinates.map(value => formatNumber(value)).join(', ')})`
}

/**
 * Display label for an offer: the pack's declared label, else the name itself.
 * @param {string} name
 * @param {{affordances: Object}|null|undefined} presentation
 * @returns {string}
 */
export function affordanceLabel(name, presentation) {
  return presentation?.affordances?.[name]?.label ?? name
}

/**
 * The declared colour for an offer's marker, or null: the neutral marker.
 * @param {string} name
 * @param {{affordances: Object}|null|undefined} presentation
 * @returns {string|null}
 */
export function affordanceColor(name, presentation) {
  return presentation?.affordances?.[name]?.color ?? null
}
