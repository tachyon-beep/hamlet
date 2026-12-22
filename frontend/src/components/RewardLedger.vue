<template>
  <p v-if="!supplied" class="ledger">This view does not supply the parts of the payment.</p>
  <dl v-else class="ledger">
    <div v-for="row in contributions" :key="row.name">
      <dt>{{ row.name }}</dt>
      <dd :title="String(row.value)">
        <span v-if="scale" aria-hidden="true" class="axis">
          <span :class="{ negative: row.value < 0 }" :style="{ width: 50 * Math.abs(row.value) / scale + '%' }"></span>
        </span>
        {{ formatNumber(row.value) }}
      </dd>
    </div>
  </dl>
</template>

<script setup>
import { computed } from 'vue'
import { formatNumber } from '../utils/formatting'

const props = defineProps({ ledger: { type: Object, required: true } })
const contributions = computed(() => [
  { name: 'Extrinsic', value: props.ledger.extrinsic },
  { name: 'Intrinsic', value: props.ledger.intrinsic },
  { name: 'Shaping', value: props.ledger.shaping },
  { name: 'Adjustment', value: props.ledger.adjustment },
  { name: 'Rounding', value: props.ledger.rounding },
])
const supplied = computed(() => contributions.value.every(row => Number.isFinite(row.value)))
// The centre is zero. Bars compare signed magnitudes within this ledger.
const scale = computed(() => Math.max(...contributions.value.map(row => Math.abs(row.value))))
</script>

<style scoped>
.ledger { margin: var(--spacing-sm) 0; font-size: var(--font-size-sm); }
.ledger > div { display: flex; justify-content: space-between; gap: var(--spacing-sm); }
dt { color: var(--color-text-secondary); }
dd {
  display: flex;
  align-items: center;
  flex: 1;
  justify-content: flex-end;
  margin: 0;
  font-variant-numeric: tabular-nums;
  gap: var(--spacing-sm);
}
.axis { position: relative; height: 5px; flex: 1; background: var(--color-bg-primary); }
.axis::before { content: ''; position: absolute; top: -2px; left: 50%; height: 9px; border-left: 1px solid var(--color-text-secondary); }
.axis span { position: absolute; background: #87bdf9; left: 50%; height: 100%; }
.axis .negative { left: auto; right: 50%; background: #c4a6ff; }
</style>
