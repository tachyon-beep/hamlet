<template>
  <!-- A world without positions has no map. Its offers and decisions are listed in their own panels. -->
  <div class="aspatial-container">
    <!-- Large meters display -->
    <div class="large-meters-panel">
      <h2>Agent Status</h2>
      <p v-if="meters.agent_0 && !meterRows.length" data-unsupplied>No meter is supplied.</p>
      <div
        v-for="row in meterRows"
        :key="row.name"
        class="large-meter"
        :class="row.stateClass"
        :data-meter="row.name"
      >
        <div class="meter-header">
          <span class="meter-name">{{ row.label }}</span>
          <span class="meter-value">{{ row.display }}</span>
        </div>
        <div class="meter-bar-container">
          <div
            class="meter-bar-fill"
            role="progressbar"
            :aria-valuenow="row.percentage"
            aria-valuemin="0"
            aria-valuemax="100"
            :style="row.color ? { width: `${row.percentage}%`, background: row.color } : { width: `${row.percentage}%` }"
          ></div>
        </div>
      </div>
    </div>
  </div>
</template>

<script setup>
import { computed } from 'vue'
import { formatMeterValue, getMeterPercentage, isMeterCritical, meterLabel } from '../utils/formatting'

const props = defineProps({
  meters: {
    type: Object,
    default: () => ({})
  },
  // Declared per-meter facts in compiled index order (from `connected.meters`).
  meterMetadata: {
    type: Array,
    default: () => []
  },
  // The pack's opt-in presentation.yaml as JSON, or null — the honest default.
  presentation: {
    type: Object,
    default: null
  }
})

function presentationEntry(name) {
  const declared = props.presentation && props.presentation.meters
  return declared && declared[name] ? declared[name] : null
}

// One row per declared meter present in the payload, in compiled order. Everything shown is
// a declared fact: label, formatted value, percentage of declared range, and criticality
// from the presentation's declared thresholds. No metadata → no rows.
const meterRows = computed(() => {
  const values = props.meters && props.meters.agent_0 ? props.meters.agent_0.meters : null
  if (!values) return []
  const rows = []
  for (const meta of props.meterMetadata) {
    const value = values[meta.name]
    if (value === undefined) continue
    const entry = presentationEntry(meta.name)
    const percentage = getMeterPercentage(value, meta.bounds)
    rows.push({
      name: meta.name,
      label: meterLabel(meta.name, entry),
      display: formatMeterValue(value, meta.bounds, entry),
      percentage,
      color: entry ? entry.color : null,
      stateClass: isMeterCritical(value, meta.bounds, entry)
        ? 'meter-critical'
        : (percentage < 50 ? 'meter-warning' : 'meter-healthy')
    })
  }
  return rows
})
</script>

<style scoped>
.aspatial-container {
  display: grid;
  grid-template-columns: 1fr;
  gap: var(--spacing-lg);
  padding: var(--spacing-lg);
  width: 100%;
  height: 100%;
  overflow-y: auto;
}

/* Large meters panel */
.large-meters-panel {
  background: var(--color-bg-secondary);
  border-radius: var(--border-radius-md);
  padding: var(--spacing-lg);
}

.large-meters-panel h2 {
  margin: 0 0 var(--spacing-md) 0;
  font-size: var(--font-size-lg);
  font-weight: var(--font-weight-semibold);
  color: var(--color-text-primary);
}

.large-meter {
  margin-bottom: var(--spacing-md);
}

.meter-header {
  display: flex;
  justify-content: space-between;
  margin-bottom: var(--spacing-xs);
}

.meter-name {
  font-weight: var(--font-weight-medium);
  font-size: var(--font-size-base);
}

.meter-value {
  font-weight: var(--font-weight-semibold);
  font-size: var(--font-size-base);
}

.meter-bar-container {
  height: 24px;
  background: var(--color-bg-tertiary);
  border-radius: var(--border-radius-sm);
  overflow: hidden;
}

.meter-bar-fill {
  height: 100%;
  transition: width var(--transition-base), background-color var(--transition-base);
}

.meter-healthy .meter-bar-fill {
  background: var(--color-success);
}

.meter-warning .meter-bar-fill {
  background: var(--color-warning);
}

.meter-critical .meter-bar-fill {
  background: var(--color-error);
}

</style>
