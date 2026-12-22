<template>
  <!-- Every deployed offer, visited or not. Each count is its own column. -->
  <section class="offers" aria-labelledby="offers-heading">
    <h3 id="offers-heading">Offers</h3>
    <p v-if="!offers.length" class="note">This source reports no deployed offer.</p>
    <div v-else class="scroll">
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
    <p v-if="offers.length" class="note">An open offer can still refuse. Its own requirement is checked when the choice resolves.</p>
  </section>
</template>

<script setup>
import { computed } from 'vue'
import { affordanceColor, affordanceGlyph, affordanceLabel, formatCoordinates } from '../utils/formatting'

const COUNTS = ['occupied_ticks', 'arrivals', 'interaction_ticks', 'interruptions', 'completions']

const props = defineProps({
  // The deployed offers, from `source`.
  offers: { type: Array, required: true },
  // Their readings at the displayed decision, from `state_update`.
  readings: { type: Array, required: true },
  // The offer the displayed decision resolved to, as recorded. Null when none did.
  resolved: { type: [String, null], required: true },
  presentation: { type: [Object, null], required: true },
})

const AVAILABLE = new Map([[true, 'Open'], [false, 'Closed']])

const rows = computed(() => {
  const byName = new Map(props.readings.map(reading => [reading.name, reading]))
  return props.offers.map(offer => {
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
