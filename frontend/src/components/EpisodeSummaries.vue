<template>
  <section class="summaries" aria-labelledby="summaries-heading">
    <h3 id="summaries-heading">{{ replay ? 'Recorded result' : 'Recent episodes' }}</h3>
    <p v-if="!summaries.length" class="empty">
      {{ replay ? 'The result appears on the final frame.' : 'Waiting for the first episode to end.' }}
    </p>
    <article v-for="row in summaries" :key="row.id" data-episode>
      <div class="heading"><b>Episode {{ row.episode }}</b><span>{{ row.steps }} steps</span></div>
      <div class="heading">
        <span class="reason">{{ row.terminalId ?? row.reason }}</span>
        <span :title="row.ledger.delivered">Delivered {{ formatNumber(row.ledger.delivered) }}</span>
      </div>
      <template v-if="row.measurements">
        <div v-for="(reading, name) in row.measurements.aggregates" :key="name" class="reading">
          <div class="heading">
            <b>{{ name }}</b>
            <span :title="reading.value">{{ reading.value == null ? 'No sample' : formatNumber(reading.value) }}</span>
          </div>
          <span class="context">
            {{ row.measurements.measure_declarations[name].perspective }} ·
            {{ row.measurements.measure_declarations[name].better ?? 'unranked' }} ·
            {{ reading.samples }} included · {{ reading.excluded }} excluded
          </span>
          <p v-if="reading.samples + reading.excluded > 1">
            This world · {{ row.measurements.measures[name] == null ? 'excluded' : formatNumber(row.measurements.measures[name]) }}
          </p>
        </div>
      </template>
      <details>
        <summary>Ledger and events</summary>
        <RewardLedger :ledger="row.ledger" />
        <p v-if="!row.events">Events are not supplied.</p>
        <p v-for="event in row.events ?? []" :key="event.tick">
          {{ event.world_id }} · actor {{ event.actor }} · tick {{ event.tick }} · {{ event.matched?.join(', ') ?? 'not supplied' }}
        </p>
      </details>
      <div v-if="row.criticalMeters.length" class="chips" aria-label="Meters near declared thresholds">
        <span v-for="meter in row.criticalMeters" :key="meter.name" :class="meter.severity">
          {{ meter.label }} {{ meter.display }}
        </span>
      </div>
      <p v-if="row.interactionTicks.length" class="context">
        Interaction ticks · {{ row.interactionTicks.map(item => item.name + ' ×' + (item.count ?? '—')).join(' · ') }}
      </p>
    </article>
  </section>
</template>

<script setup>
import RewardLedger from './RewardLedger.vue'
import { formatNumber } from '../utils/formatting'
defineProps({
  summaries: { type: Array, required: true },
  replay: { type: Boolean, required: true },
})
</script>

<style scoped>
.summaries {
  flex: none;
  max-height: 24rem;
  overflow-y: auto;
  padding: var(--spacing-md);
  background: var(--color-bg-secondary);
  border-radius: var(--border-radius-md);
  font-size: var(--font-size-sm);
  overflow-wrap: anywhere;
}
h3 { margin: 0; font-size: var(--font-size-lg); }
article, .empty { padding-top: var(--spacing-sm); }
article + article { margin-top: var(--spacing-md); border-top: 1px solid var(--color-border); }
.heading { display: flex; justify-content: space-between; gap: var(--spacing-sm); font-variant-numeric: tabular-nums; }
.heading + .heading { margin-top: var(--spacing-xs); }
.reason, summary { color: #a5ceff; }
.reading { background: var(--color-bg-primary); padding: var(--spacing-sm); border-radius: var(--border-radius-sm); }
.context, .empty { color: var(--color-text-secondary); }
.reading, p, details, .chips { margin: var(--spacing-sm) 0 0; }
.chips { display: flex; flex-wrap: wrap; gap: var(--spacing-xs); }
.chips span { padding: 2px 6px; border-radius: var(--border-radius-sm); background: var(--color-bg-tertiary); }
.critical { color: #ffc1af; }
.low { color: #f8da99; }
summary { cursor: pointer; }
</style>
