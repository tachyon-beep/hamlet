<template>
  <!-- Every deployed offer, visited or not. Each count is its own column. -->
  <section class="offers" aria-labelledby="offers-heading">
    <h3 id="offers-heading">Offers</h3>
    <p v-if="offers === null" class="note" data-unlisted>The full list of offers is not supplied.</p>
    <p v-else-if="!rows.length" class="note">This level has no offers.</p>
    <div v-if="rows.length" class="scroll">
      <table>
        <thead>
          <tr>
            <th>Offer</th><th>Position</th><th>At the decision</th><th>Ticks occupied</th><th>Arrivals</th>
            <th>Interaction ticks</th><th>Interruptions</th><th>Completions</th>
          </tr>
        </thead>
        <tbody>
          <tr v-for="row in rows" :key="row.name" :data-offer="row.name" :class="{ target: row.target }">
            <th scope="row">
              <span class="swatch" :style="row.color ? { background: row.color } : {}" aria-hidden="true"></span>
              {{ row.glyph }} {{ row.label }}<span v-if="row.target"> · target</span>
            </th>
            <td data-column="position">{{ row.position }}</td>
            <td data-column="available">{{ row.available }}</td>
            <td v-for="column in COUNTS" :key="column" :data-column="column">{{ row.counts[column] ?? '—' }}</td>
          </tr>
        </tbody>
      </table>
    </div>
    <p v-for="[reason, names] in uncounted" :key="reason" class="note" data-uncounted>{{ names }}{{ reason }}</p>
    <p v-if="rows.length" class="note">An open offer can still refuse. Its own requirement is checked when the choice resolves.</p>
  </section>
</template>

<script setup>
import { computed } from 'vue'
import { affordanceColor, affordanceGlyph, affordanceLabel, formatCoordinates } from '../utils/formatting'

const COUNTS = ['occupied_ticks', 'arrivals', 'interaction_ticks', 'interruptions', 'completions']

const props = defineProps({
  // The deployed offers, from `source`. Null when they are not supplied. Some can still have readings.
  offers: { type: [Array, null], required: true },
  // Their readings at the displayed decision, from `state_update`.
  readings: { type: Array, required: true },
  // The offer the displayed decision resolved to, as recorded. Null when none did.
  resolved: { type: [String, null], required: true },
  presentation: { type: [Object, null], required: true },
})

const AVAILABLE = new Map([[true, 'Open'], [false, 'Closed']])

const rows = computed(() => {
  const byName = new Map(props.readings.map(reading => [reading.name, reading]))
  const offers = props.offers ?? []
  const listed = new Set(offers.map(offer => offer.name))
  const unlisted = props.readings.filter(reading => !listed.has(reading.name)).map(({ name }) => ({ name }))
  return [...offers, ...unlisted].map(offer => {
    const reading = byName.get(offer.name)
    return {
      name: offer.name,
      label: offer.label ?? affordanceLabel(offer.name, props.presentation),
      glyph: affordanceGlyph(offer.name, props.presentation, null),
      color: affordanceColor(offer.name, props.presentation),
      position: formatCoordinates(offer.coordinates),
      available: AVAILABLE.get(reading?.available) ?? 'Not supplied',
      counts: reading ?? {},
      target: offer.name === props.resolved,
    }
  })
})

// Why the source holds no count of ticks occupied or of arrivals, with the offers it concerns unless that is all of them.
const uncounted = computed(() => {
  const labels = new Map()
  for (const { label, counts: { uncounted: reason } } of rows.value) {
    if (reason) labels.set(reason, [...labels.get(reason) ?? [], label])
  }
  return [...labels].map(([reason, names]) => [reason, names.length < rows.value.length ? `${names.join(', ')} · ` : ''])
})
</script>

<style scoped>
.offers {
  background: var(--color-bg-secondary);
  border-radius: var(--border-radius-md);
  padding: var(--spacing-md);
  font-size: var(--font-size-sm);
}
h3 { margin: 0 0 var(--spacing-sm); font-size: var(--font-size-base); }
.scroll { overflow-x: auto; }
table { width: 100%; border-collapse: collapse; font-variant-numeric: tabular-nums; }
th, td { text-align: left; padding: 2px var(--spacing-xs); }
thead th { color: var(--color-text-secondary); font-size: var(--font-size-xs); }
.target { background: var(--color-bg-tertiary); }
.swatch { display: inline-block; width: 10px; height: 10px; border: 1px solid var(--color-border); background: var(--color-bg-tertiary); }
.note { margin: var(--spacing-xs) 0 0; color: var(--color-text-secondary); font-size: var(--font-size-xs); }
</style>
