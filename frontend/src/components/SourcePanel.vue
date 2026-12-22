<template>
  <!-- Which evidence is on screen, how far it reaches and this connection's own controls. -->
  <section class="source" aria-labelledby="source-heading">
    <h3 id="source-heading">{{ source ? SOURCE_KINDS[source.kind] ?? source.kind : 'Waiting for a source' }}</h3>
    <template v-if="source">
      <p data-source-identity>
        {{ source.level }} · world {{ source.world_id }}<span v-if="source.lane !== null"> · lane {{ source.lane }}</span>
        <span class="run" :title="source.run_id">run {{ source.run_id }}</span>
      </p>
      <p v-if="source.ended !== null" data-ended>{{ SOURCE_ENDINGS[source.ended] ?? source.ended }}</p>
      <div v-if="discards.length || unlistedDiscards" role="status" data-discards>
        <p v-for="run in discardRuns" :key="run.attempt" class="gap" data-discard>{{ discardText(run) }}</p>
        <p v-if="unlistedDiscards" class="gap" data-unlisted>Training discarded more work that is not listed here.</p>
      </div>
      <p v-if="source.withheld" data-withheld>Some readings are withheld from this {{ source.view }} view.</p>
      <template v-if="frame">
        <p data-decision-identity>
          Episode {{ frame.decision.world_episode }} · actor {{ frame.decision.actor }} · tick {{ frame.decision.tick }}
          <span v-if="frame.decision.stage != null"> · practice stage {{ frame.decision.stage }}</span>
          <span v-if="frame.decision.optimizer_updates != null"> · model after {{ frame.decision.optimizer_updates }} updates</span>
        </p>
        <p data-cursor>
          Decision {{ frame.cursor }}<span v-if="behind > 0"> · {{ behind }} behind the latest when it was sent</span>
        </p>
        <p v-if="source.kind === 'training'" data-standing>{{ STANDINGS[standing] ?? standing }}</p>
      </template>
      <p v-if="available" data-available>Available: decisions {{ available.first }} to {{ available.last }}</p>
      <p v-for="(gap, index) in gaps" :key="index" class="gap" data-gap>
        Missing decisions {{ gap.first }} to {{ gap.last }}: {{ gap.reason }}
      </p>

      <!-- A recording has its own controls in the replay panel. -->
      <div v-if="connected && source.kind !== 'recording'" class="controls" role="group" aria-label="View controls">
        <button v-if="!paused" data-action="pause" @click="emit('pause')">Pause view</button>
        <button v-else data-action="resume" @click="emit('resume')">Resume</button>
        <button data-action="step" :disabled="!paused" @click="emit('step')">Step one decision</button>
      </div>
      <form v-if="connected" class="controls" @submit.prevent="emit('seek', cursor)">
        <label>Decision <input v-model.number="cursor" type="number" required data-input="cursor" /></label>
        <button data-action="seek">Go</button>
      </form>
    </template>

    <form v-if="source && connected" class="controls" @submit.prevent="emit('follow', { kind, world_id: world })">
      <label>
        Follow
        <select v-model="kind" data-input="kind">
          <option v-for="option in LIVE_KINDS" :key="option" :value="option">{{ SOURCE_KINDS[option] }}</option>
        </select>
      </label>
      <label>
        world
        <select v-model="world" required data-input="world">
          <option v-for="option in source.worlds" :key="option" :value="option">{{ option }}</option>
        </select>
      </label>
      <button data-action="follow">Follow</button>
    </form>

    <template v-if="source?.kind === 'training'">
      <h4>Delivered payment this episode, by standing</h4>
      <p v-if="totals" data-totals>
        Provisional {{ formatNumber(totals.provisional) }} · accepted {{ formatNumber(totals.accepted) }} ·
        retained {{ formatNumber(totals.retained) }}
      </p>
      <p v-else data-totals>Not supplied.</p>
    </template>
  </section>
</template>

<script setup>
import { computed, ref, watch } from 'vue'
import { DISCARD_REASONS, SOURCE_ENDINGS, SOURCE_KINDS, STANDINGS } from '../stores/protocol'
import { formatNumber } from '../utils/formatting'

const LIVE_KINDS = ['training', 'checkpoint', 'fresh_policy']

const props = defineProps({
  source: { type: [Object, null], required: true },
  // Whether a server is there to take a command.
  connected: { type: Boolean, required: true },
  frame: { type: [Object, null], required: true },
  // The displayed attempt's present standing, which a later status message can change.
  standing: { type: [String, null], required: true },
  gaps: { type: Array, required: true },
  // Discarded attempts: { attempt, episode, reason, replay }.
  discards: { type: Array, required: true },
  // Whether there are more of them than the server lists.
  unlistedDiscards: { type: Boolean, required: true },
  // As the server reports it. Null before the first source.
  paused: { type: [Boolean, null], required: true },
  totals: { type: [Object, null], required: true },
})

const emit = defineEmits(['follow', 'pause', 'resume', 'step', 'seek'])

const kind = ref('training')
const world = ref('')
const cursor = ref(0)
const behind = computed(() => props.frame.latest_cursor - props.frame.cursor)
// The source states its range only when it is described. Later decisions and gaps show how far that has moved.
const available = computed(() => {
  const range = props.source.retained_range
  if (!range && !props.frame) return null
  const overwritten = props.gaps.filter(gap => gap.reason === 'overwritten').map(gap => gap.last + 1)
  return {
    first: Math.max(range?.first ?? 0, ...overwritten),
    last: Math.max(range?.last ?? 0, props.frame?.latest_cursor ?? 0),
  }
})

// One crash can discard every episode since the last save. Consecutive ones with the same fate share a line.
const discardRuns = computed(() => props.discards.reduce((runs, row) => {
  const run = runs.at(-1)
  if (run && row.episode === run.last + 1 && row.reason === run.reason && row.replay === run.replay) run.last = row.episode
  else runs.push({ ...row, last: row.episode })
  return runs
}, []))

function discardText({ episode, last, reason, replay }) {
  const why = DISCARD_REASONS[reason]
  const many = last > episode
  let then = ''
  if (replay === 'passed') then = `, and ${many ? 'have' : 'has'} been played again`
  // Nobody can say what became of the new attempt once the source has ended.
  if (replay === 'open') then = props.source.ended === null ? ', and is being played again' : ', and was being played again'
  const what = many ? `Episodes ${episode} to ${last} were` : `Episode ${episode} was`
  return `${what} discarded${why ? ` ${why}` : ''}${then}.`
}

// A source is described again whenever its range or playback changes. Only a new one resets the forms.
watch(() => props.source?.source_id, () => {
  const next = props.source
  if (!next) return
  if (LIVE_KINDS.includes(next.kind)) kind.value = next.kind
  world.value = next.world_id
  if (next.retained_range) cursor.value = next.retained_range.first
}, { immediate: true })
</script>

<style scoped>
.source {
  background: var(--color-bg-secondary);
  border-radius: var(--border-radius-md);
  padding: var(--spacing-md);
  font-size: var(--font-size-sm);
}
h3, h4, p { margin: 0; }
h3 { font-size: var(--font-size-lg); }
h4 { margin-top: var(--spacing-sm); font-size: var(--font-size-xs); color: var(--color-text-secondary); }
.run { display: block; color: var(--color-text-muted); font-size: var(--font-size-xs); overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
.gap { color: var(--color-warning); }
.controls { display: flex; flex-wrap: wrap; gap: var(--spacing-xs); margin-top: var(--spacing-sm); align-items: center; }
input { width: 6em; }
button, input, select {
  background: var(--color-bg-tertiary);
  color: var(--color-text-primary);
  border: 1px solid var(--color-border);
  border-radius: var(--border-radius-sm);
  padding: var(--spacing-xs) var(--spacing-sm);
}
button:disabled { opacity: 0.5; cursor: not-allowed; }
</style>
