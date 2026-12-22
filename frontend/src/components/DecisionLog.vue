<template>
  <!-- One entry for each decision received, newest first, up to the one on display. -->
  <section class="decisions" aria-labelledby="decisions-heading">
    <h3 id="decisions-heading">Decisions</h3>
    <p class="note" role="status">
      {{ decisions.length }} received<span v-if="decisions.length > SHOWN">. Showing the latest {{ SHOWN }}.</span>
    </p>
    <ol v-if="decisions.length">
      <li
        v-for="row in decisions.slice(0, SHOWN)"
        :key="row.key"
        :data-decision="row.tick"
        :class="{ withdrawn: row.status === 'withdrawn' }"
      >
        <span class="tick">Episode {{ row.episode }} · tick {{ row.tick }}<template v-if="row.stage !== null">
          · practice stage {{ row.stage }}</template></span>
        <b>{{ row.action === null ? 'Action not supplied' : actionLabels[row.action] ?? `Action ${row.action}` }}</b>
        <span v-if="row.resolution?.resolved">→ {{ affordanceLabel(row.resolution.resolved, presentation) }}</span>
        <span class="paid">{{ formatNumber(row.delivered) }}</span>
        <span v-if="row.status === 'withdrawn'">withdrawn</span>
      </li>
    </ol>
  </section>
</template>

<script setup>
import { affordanceLabel, formatNumber } from '../utils/formatting'

const SHOWN = 20

defineProps({
  decisions: { type: Array, required: true },
  actionLabels: { type: Object, required: true },
  presentation: { type: [Object, null], required: true },
})
</script>

<style scoped>
.decisions {
  background: var(--color-bg-secondary);
  border-radius: var(--border-radius-md);
  padding: var(--spacing-md);
  font-size: var(--font-size-sm);
}
h3 { margin: 0; font-size: var(--font-size-base); }
ol { list-style: none; margin: var(--spacing-xs) 0 0; padding: 0; max-height: 240px; overflow-y: auto; }
li { display: flex; flex-wrap: wrap; gap: var(--spacing-sm); padding: 2px var(--spacing-xs); }
li:nth-child(odd) { background: var(--color-bg-tertiary); }
.tick, .note { color: var(--color-text-secondary); }
.paid { margin-left: auto; font-variant-numeric: tabular-nums; }
.withdrawn b, .withdrawn .paid { text-decoration: line-through; }
</style>
