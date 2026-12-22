<template>
  <section class="payment" aria-label="Step reward">
    <div class="heading">
      <h3>Delivered</h3>
      <strong :title="transition?.ledger.delivered">{{ format(transition?.ledger.delivered) }}</strong>
    </div>
    <template v-if="transition">
      <div class="amount"><span>Episode to date</span><b>{{ format(transition.deliveredTotal) }}</b></div>
      <div v-if="transition.metric && transition.metric !== 'total'" class="metric">
        Selected {{ transition.metric }} · {{ format(transition.selected) }} this step · {{ format(transition.selectedTotal) }} total
      </div>
      <RewardLedger :ledger="transition.ledger" />
      <template v-if="transition.events">
        <p class="context">
          {{ transition.events.world_id }} · actor {{ transition.events.actor }} ·
          tick {{ transition.events.decision_tick }} → {{ transition.events.tick }}
        </p>
        <p v-if="!transition.events.matched">Events · not supplied</p>
        <p v-else-if="transition.events.matched.length">Events · {{ transition.events.matched.join(', ') }}</p>
        <p v-if="transition.events.terminal_id">Stop · {{ transition.events.terminal_id }}</p>
      </template>
      <p v-if="transition.interaction?.resolved">
        {{ transition.interaction.resolved }} · {{ transition.interaction.elapsed_ticks }} ticks
        <span v-if="transition.interaction.completed"> · completed</span>
      </p>
      <p v-if="transition.interaction?.interrupted">Interrupted · {{ transition.interaction.interrupted }}</p>
      <details v-if="transition.inputs">
        <summary>Reward inputs</summary>
        <div class="amount"><span>Combined</span><b>{{ format(transition.inputs.subtotal) }}</b></div>
        <p v-for="term in transition.inputs.terms" :key="term.id">
          {{ term.ledger }} · {{ term.id }} ·
          <span v-if="term.fired">{{ format(term.value) }} × {{ format(term.weight) }} = {{ format(term.contribution) }}</span>
          <span v-else>inactive</span>
        </p>
        <p v-if="transition.inputs.novelty.fired">
          Novelty {{ format(transition.inputs.novelty.raw) }} ·
          base weight {{ format(transition.inputs.novelty.base_weight) }} ·
          base weighted {{ format(transition.inputs.novelty.base_weighted) }} ·
          scale {{ format(transition.inputs.novelty.scale) }} · weight {{ format(transition.inputs.novelty.weight) }}
        </p>
      </details>
    </template>
  </section>
</template>

<script setup>
import RewardLedger from './RewardLedger.vue'
import { formatNumber } from '../utils/formatting'
defineProps({ transition: { type: [Object, null], required: true } })
const format = value => formatNumber(value, 7)
</script>

<style scoped>
.payment {
  background: var(--color-bg-secondary);
  padding: var(--spacing-md);
  border-radius: var(--border-radius-md);
  font-size: var(--font-size-sm);
  overflow: auto;
  max-height: 48%;
  overflow-wrap: anywhere;
}
.heading, .amount { display: flex; justify-content: space-between; align-items: baseline; gap: var(--spacing-sm); }
h3, p { margin: 0; }
.heading { font-size: var(--font-size-base); }
strong { font-size: var(--font-size-xl); font-variant-numeric: tabular-nums; }
p, .metric, details { margin-top: var(--spacing-sm); }
.context, .amount { color: var(--color-text-secondary); }
details { border-top: 1px solid var(--color-border); padding-top: var(--spacing-sm); }
summary { cursor: pointer; color: #a5ceff; }
</style>
