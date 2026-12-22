<template>
  <!-- Minimal replay screen: list the served run's recordings, load one, step or play it, leave. -->
  <section class="replay-panel" aria-labelledby="replay-heading">
    <h3 id="replay-heading">{{ replay ? 'Replay' : 'Recordings' }}</h3>

    <p v-if="error" class="replay-error" role="alert">
      <span><b v-if="error.command">{{ error.command }} refused. </b>{{ error.message }}</span>
      <button class="link-button" @click="emit('dismiss-error')" aria-label="Dismiss error">dismiss</button>
    </p>

    <!-- Replaying -->
    <template v-if="replay">
      <p class="replay-identity" data-replay-identity>
        <span v-if="replay.lane !== null">lane {{ replay.lane }} · </span>episode {{ replay.episodeId ?? '…' }}
        <span v-if="replay.runId" class="run-id" :title="replay.runId">{{ replay.runId }}</span>
      </p>
      <p class="replay-progress" data-replay-progress>
        Decision tick {{ replay.tick ?? '…' }} · frame {{ frame }} / {{ replay.totalSteps ?? '…' }}
        <span v-if="replay.finished">· finished</span>
      </p>
      <div class="replay-buttons" role="group" aria-label="Replay controls">
        <button v-if="!playing" data-action="play" :disabled="replay.finished" @click="emit('play')">Play</button>
        <button v-else data-action="pause" @click="emit('pause')">Pause</button>
        <button data-action="step" :disabled="playing || replay.finished" @click="emit('step')">Step</button>
        <button data-action="restart" @click="emit('restart')">Restart</button>
        <button data-action="leave" class="leave-button" @click="emit('leave')">Exit replay</button>
      </div>
    </template>

    <!-- Live: the recordings list -->
    <template v-else>
      <button data-action="list" @click="emit('list')">{{ listed ? 'Refresh list' : 'List recordings' }}</button>
      <p v-if="listed && recordings.length === 0" class="empty">The server lists no recordings for this view.</p>
      <div v-if="recordings.length > 0" class="recordings-scroll">
      <table class="recordings">
        <thead>
          <tr><th>World</th><th>Lane</th><th>Episode</th><th>Steps</th><th>Reward</th><th>Ending</th><th>Recorded for</th><th></th></tr>
        </thead>
        <tbody>
          <tr v-for="row in recordings" :key="`${row.run_id}/${row.lane}/${row.episode_id}`" data-recording>
            <td>{{ row.world_id }}</td>
            <td>{{ row.lane }}</td>
            <td>{{ row.episode_id }}</td>
            <td>{{ row.live_transitions }}</td>
            <td>{{ row.total_reward.toFixed(2) }}</td>
            <td>{{ row.terminal_id ?? row.completion_reason }}</td>
            <td>{{ row.recording_reason ?? '—' }}</td>
            <td><button data-action="load" @click="emit('load', row)">Load</button></td>
          </tr>
        </tbody>
      </table>
      </div>
      <p v-if="recordings.length > 0" class="run-id" :title="recordings[0].run_id">run {{ recordings[0].run_id }}</p>
    </template>
  </section>
</template>

<script setup>
import { computed } from 'vue'

const props = defineProps({
  recordings: { type: Array, required: true },
  listed: { type: Boolean, required: true },
  replay: { type: Object, default: null },
  playing: { type: Boolean, required: true },
  error: { type: Object, default: null },
})

const emit = defineEmits(['list', 'load', 'play', 'pause', 'step', 'restart', 'leave', 'dismiss-error'])

// Ticks start at zero. The frame count includes the selected frame.
const frame = computed(() => (props.replay?.currentStep == null ? '…' : props.replay.currentStep + 1))
</script>

<style scoped>
.replay-panel {
  background: var(--color-bg-secondary);
  border-radius: var(--border-radius-md);
  padding: var(--spacing-md);
  display: flex;
  flex-direction: column;
  gap: var(--spacing-sm);
  font-size: var(--font-size-sm);
  color: var(--color-text-primary);
}

.replay-panel h3 {
  margin: 0;
  font-size: var(--font-size-lg);
  font-weight: var(--font-weight-semibold);
}

.replay-panel p {
  margin: 0;
}

.replay-panel button {
  background: var(--color-bg-tertiary);
  color: var(--color-text-primary);
  border: 1px solid var(--color-border);
  border-radius: var(--border-radius-sm);
  padding: var(--spacing-xs) var(--spacing-sm);
  cursor: pointer;
}

.replay-panel button:hover:not(:disabled) {
  background: var(--color-interactive-hover);
}

.replay-panel button:disabled {
  opacity: 0.5;
  cursor: not-allowed;
}

.replay-buttons {
  display: flex;
  flex-wrap: wrap;
  gap: var(--spacing-xs);
}

.leave-button {
  margin-left: auto;
}

.replay-error {
  color: var(--color-error);
  display: flex;
  justify-content: space-between;
  gap: var(--spacing-sm);
}

.link-button {
  background: none !important;
  border: none !important;
  color: var(--color-text-secondary) !important;
  text-decoration: underline;
}

.run-id {
  display: block;
  color: var(--color-text-muted);
  font-size: var(--font-size-xs);
  overflow: hidden;
  text-overflow: ellipsis;
  white-space: nowrap;
}

.empty {
  color: var(--color-text-secondary);
}

.recordings-scroll {
  max-height: 240px;
  overflow-y: auto;
}

.recordings {
  width: 100%;
  border-collapse: collapse;
  font-variant-numeric: tabular-nums;
}

.recordings th,
.recordings td {
  text-align: left;
  padding: 2px var(--spacing-xs);
}

.recordings th {
  color: var(--color-text-secondary);
  font-weight: var(--font-weight-medium);
  font-size: var(--font-size-xs);
}

.recordings tbody tr:nth-child(odd) {
  background: var(--color-bg-tertiary);
}
</style>
