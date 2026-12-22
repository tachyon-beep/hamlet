<template>
  <div class="agent-behavior-panel">
    <h3>Decision</h3>

    <section class="section" data-section="choice">
      <h4>Chosen action</h4>
      <p class="chosen">{{ actionName }}</p>
      <!-- A map already shows where the agent is. -->
      <p v-if="entry && !mapped" data-position>
        Chosen at: {{ formatCoordinates(entry.position) }}
      </p>
      <template v-if="resolution">
        <p v-for="(failure, index) in resolution.fell_through" :key="index" data-fell-through>
          {{ label(failure.offer) }} was open and refused.
          <span v-if="failure.reason !== null">Reason: {{ failure.reason }}</span>
          <span v-else>The reason is withheld from this view.</span>
        </p>
        <p v-if="!resolution.fell_through" class="note" data-unrecorded>
          It is not reported which offers refused.
        </p>
        <p data-resolved>
          <template v-if="resolution.resolved">Target used: {{ label(resolution.resolved) }}</template>
          <template v-else-if="resolution.resolved === null">No offer was used.</template>
          <template v-else>It is not reported whether an offer was used.</template>
        </p>
      </template>
      <p v-else-if="action !== null" class="note">This view does not supply how the choice resolved.</p>
    </section>

    <section class="section" data-section="exploration">
      <h4>Exploration rate</h4>
      <p>ε = {{ formatNumber(entry?.epsilon) }}</p>
      <p class="note">The chance that this choice was drawn at random from the legal actions. It measures no certainty.</p>
    </section>

    <section class="section" data-section="scores">
      <h4>Actions at the decision</h4>
      <p v-if="!rows.length" class="note">{{ entry ? 'Scores and legal actions are not supplied.' : 'No decision received.' }}</p>
      <table v-else>
        <thead><tr><th>Action</th><th>Q-value</th><th>Legal then</th><th>Legal next</th></tr></thead>
        <tbody>
          <tr v-for="row in rows" :key="row.index" :data-action="row.index" :class="{ chosen: row.index === action, illegal: row.legal === false }">
            <th scope="row">{{ row.name }}<span v-if="row.index === action"> · chosen</span></th>
            <td :title="row.score == null ? undefined : String(row.score)">{{ formatNumber(row.score) }}</td>
            <td data-column="legal">{{ LEGAL.get(row.legal) ?? '—' }}</td>
            <td data-column="next">{{ LEGAL.get(row.next) ?? '—' }}</td>
          </tr>
        </tbody>
      </table>
      <p v-if="rows.length" class="note">Q-values are signed score estimates, not probabilities.</p>
    </section>

    <!-- Keep the checkpoint's training progress and the recording's frame count distinct. -->
    <section v-if="progress" :key="progress.kind" class="section learning-section">
      <h4>{{ progress.kind === 'recording' ? 'REPLAY' : 'TRAINING CHECKPOINT' }}</h4>
      <div class="bar-track"><div class="bar-fill" :style="{ width: `${progressPercent}%` }"></div></div>
      <p v-if="progress.kind === 'recording'">Frame {{ progress.current ?? '…' }} of {{ progress.total ?? '…' }}</p>
      <p v-else-if="progress.current === null">Waiting for checkpoint</p>
      <p v-else-if="progress.total">
        {{ progress.current }} / {{ progress.total }} {{ progress.total === 1 ? 'episode' : 'episodes' }}
      </p>
      <p v-else>Episode {{ progress.current }}. The run's limit is not supplied.</p>
    </section>

    <details v-if="entry?.observation || successor?.observation" class="section">
      <summary>Observations</summary>
      <h4>What the agent observed when it chose</h4>
      <dl v-if="entry?.observation" class="readings" data-observation="entry">
        <div v-for="(reading, index) in entry.observation" :key="index">
          <dt>{{ reading.name }}</dt><dd>{{ formatNumber(reading.value) }}</dd>
        </div>
      </dl>
      <p v-else class="note" data-observation="entry">Not supplied</p>
      <h4>What the choice led to</h4>
      <dl v-if="successor?.observation" class="readings" data-observation="successor">
        <div v-for="(reading, index) in successor.observation" :key="index">
          <dt>{{ reading.name }}</dt><dd>{{ formatNumber(reading.value) }}</dd>
        </div>
      </dl>
      <p v-else class="note" data-observation="successor">Not supplied</p>
    </details>
  </div>
</template>

<script setup>
import { computed } from 'vue'
import { affordanceLabel, formatCoordinates, formatNumber } from '../utils/formatting'

const props = defineProps({
  // The chosen action's index, or null when no decision is on display.
  action: { type: [Number, null], required: true },
  actionLabels: { type: Object, required: true },
  // `entry`, `successor` and `resolution` of the displayed state_update, unchanged.
  entry: { type: [Object, null], required: true },
  successor: { type: [Object, null], required: true },
  resolution: { type: [Object, null], required: true },
  presentation: { type: [Object, null], required: true },
  // Whether a map on this page shows the agent's position.
  mapped: { type: Boolean, required: true },
  // Checkpoint or recording progress. Null for a source that has neither.
  progress: { type: [Object, null], required: true },
})

const LEGAL = new Map([[true, 'legal'], [false, 'not legal']])

const label = name => affordanceLabel(name, props.presentation)

const actionName = computed(() => {
  if (props.action === null) return props.entry ? 'Not supplied' : 'Waiting for a decision'
  return props.actionLabels[props.action] ?? `Action ${props.action}`
})

const rows = computed(() => {
  const scores = props.entry?.q_values ?? []
  const legal = props.entry?.action_masks ?? []
  const next = props.successor?.action_masks ?? []
  return Array.from({ length: Math.max(scores.length, legal.length) }, (_, index) => ({
    index,
    name: props.actionLabels[index] ?? `Action ${index}`,
    score: scores[index],
    legal: legal[index],
    next: next[index],
  }))
})

const progressPercent = computed(() => {
  const { current, total } = props.progress
  if (current == null || !total) return 0
  return Math.min((current / total) * 100, 100)
})
</script>

<style scoped>
.agent-behavior-panel {
  background: var(--color-bg-secondary);
  border-radius: var(--border-radius-md);
  padding: var(--spacing-md);
  font-size: var(--font-size-sm);
  overflow-y: auto;
}
h3 { margin: 0; font-size: var(--font-size-lg); }
h4 { margin: 0 0 var(--spacing-xs); font-size: var(--font-size-xs); color: var(--color-text-secondary); }
p { margin: 0; }
.section { margin-top: var(--spacing-md); }
p.chosen { font-size: var(--font-size-lg); font-weight: var(--font-weight-semibold); }
table { width: 100%; border-collapse: collapse; font-variant-numeric: tabular-nums; }
th, td { text-align: left; padding: 2px var(--spacing-xs); font-weight: normal; }
thead th { color: var(--color-text-secondary); font-size: var(--font-size-xs); }
tr.chosen { background: var(--color-bg-tertiary); }
tr.illegal { color: var(--color-text-muted); }
.note { color: var(--color-text-secondary); font-size: var(--font-size-xs); }
.readings { margin: 0; font-variant-numeric: tabular-nums; }
.readings div { display: flex; justify-content: space-between; gap: var(--spacing-sm); overflow-wrap: anywhere; }
.readings dd { margin: 0; }
.bar-track { height: 8px; background: var(--color-bg-tertiary); }
.bar-fill { height: 100%; background: var(--color-info); }
summary { cursor: pointer; }
</style>
