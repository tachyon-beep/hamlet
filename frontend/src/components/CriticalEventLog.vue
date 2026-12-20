<template>
  <div class="critical-event-log">
    <div class="log-header">
      <h4>Critical Events</h4>
    </div>

    <div class="log-status" role="status">
      <strong>
        {{ events.length ? `${events.length} logged alert${events.length === 1 ? '' : 's'}` : 'No logged alerts' }}
      </strong>
      <span v-if="events.length > 10">Showing the latest 10.</span>
      <span>See Agent Meters for current readings.</span>
    </div>

    <!-- Event log (below status indicator) -->
    <div v-if="sortedEvents.length > 0" class="event-list">
      <TransitionGroup name="event-slide">
        <div
          v-for="event in sortedEvents"
          :key="event.id"
          class="event-item"
        >
          <div class="event-icon">
            <span>🔴</span>
          </div>
          <div class="event-content">
            <div class="event-header-row">
              <span class="event-meter">{{ event.label }}</span>
              <span class="event-value">{{ event.display }}</span>
            </div>
            <div class="event-timestamp">{{ formatTimestamp(event.timestamp) }}</div>
            <div v-if="event.note" class="event-note">{{ event.note }}</div>
          </div>
        </div>
      </TransitionGroup>
    </div>

    <!-- Clear button when there are events -->
    <button
      v-if="sortedEvents.length > 0"
      @click="$emit('clear')"
      class="clear-button"
      aria-label="Clear event log"
    >
      Clear Log
    </button>
  </div>
</template>

<script setup>
import { computed } from 'vue'

const props = defineProps({
  events: {
    type: Array,
    default: () => []
  }
})

defineEmits(['clear'])

// Repeated readings of one meter may produce multiple alerts.
const sortedEvents = computed(() => [...props.events].sort((a, b) => b.timestamp - a.timestamp).slice(0, 10))

function formatTimestamp(timestamp) {
  const date = new Date(timestamp)
  return date.toLocaleTimeString('en-US', {
    hour: '2-digit',
    minute: '2-digit',
    second: '2-digit',
    hour12: false
  })
}
</script>

<style scoped>
.critical-event-log {
  background: var(--color-bg-secondary);
  border-radius: var(--border-radius-md);
  padding: var(--spacing-md);
  display: flex;
  flex-direction: column;
  gap: var(--spacing-md);
  flex: 1;
  min-height: 200px;
  overflow: hidden;
}

.log-header {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: var(--spacing-sm);
}

.log-header h4 {
  margin: 0;
  font-size: var(--font-size-base);
  font-weight: var(--font-weight-semibold);
  color: var(--color-text-primary);
}

.log-status {
  display: flex;
  flex-direction: column;
  gap: var(--spacing-xs);
  padding: var(--spacing-md);
  background: var(--color-bg-tertiary);
  border-radius: var(--border-radius-md);
  margin-bottom: var(--spacing-md);
  color: var(--color-text-secondary);
  font-size: var(--font-size-sm);
}

.log-status strong {
  color: var(--color-text-primary);
}

.event-list {
  flex: 1;
  overflow-y: auto;
  display: flex;
  flex-direction: column;
  gap: var(--spacing-xs);
  padding-right: var(--spacing-xs);
}

/* Custom scrollbar */
.event-list::-webkit-scrollbar {
  width: 6px;
}

.event-list::-webkit-scrollbar-track {
  background: var(--color-bg-tertiary);
  border-radius: var(--border-radius-sm);
}

.event-list::-webkit-scrollbar-thumb {
  background: var(--color-interactive-disabled);
  border-radius: var(--border-radius-sm);
}

.event-list::-webkit-scrollbar-thumb:hover {
  background: var(--color-text-tertiary);
}

.event-item {
  display: flex;
  gap: var(--spacing-sm);
  padding: var(--spacing-sm);
  background: rgba(239, 68, 68, 0.05);
  border-radius: var(--border-radius-sm);
  border-left: 3px solid var(--color-error);
  transition: all var(--transition-base);

  /* GPU acceleration for smooth list updates */
  will-change: transform, opacity;
  transform: translateZ(0);
  backface-visibility: hidden;
}

.event-icon {
  font-size: 1.25rem;
  flex-shrink: 0;
  line-height: 1;
}

.event-content {
  flex: 1;
  display: flex;
  flex-direction: column;
  gap: 2px;
}

.event-header-row {
  display: flex;
  justify-content: space-between;
  align-items: center;
}

.event-meter {
  font-size: var(--font-size-sm);
  font-weight: var(--font-weight-semibold);
  color: var(--color-text-primary);
}

.event-value {
  font-size: var(--font-size-sm);
  font-weight: var(--font-weight-semibold);
  font-family: 'Monaco', 'Courier New', monospace;
  color: var(--color-error);
}

.event-timestamp {
  font-size: var(--font-size-xs);
  color: var(--color-text-tertiary);
  font-family: 'Monaco', 'Courier New', monospace;
}

.event-note {
  font-size: var(--font-size-xs);
  color: var(--color-text-secondary);
  margin-top: 2px;
  padding-top: 4px;
  border-top: 1px solid var(--color-border);
}

.clear-button {
  width: 100%;
  padding: var(--spacing-xs) var(--spacing-sm);
  background: var(--color-bg-tertiary);
  border: 1px solid var(--color-border);
  border-radius: var(--border-radius-sm);
  color: var(--color-text-secondary);
  font-size: var(--font-size-xs);
  font-weight: var(--font-weight-medium);
  cursor: pointer;
  transition: all var(--transition-base);
}

.clear-button:hover {
  background: var(--color-bg-hover);
  color: var(--color-text-primary);
  border-color: var(--color-text-tertiary);
}

/* Transition animations - GPU-accelerated with transform only */
.event-slide-enter-active {
  transition: transform 0.3s ease, opacity 0.3s ease;
}

.event-slide-leave-active {
  transition: transform 0.2s ease, opacity 0.2s ease;
}

.event-slide-enter-from {
  opacity: 0;
  transform: translate3d(-20px, 0, 0);
}

.event-slide-leave-to {
  opacity: 0;
  transform: translate3d(20px, 0, 0);
}

.event-slide-move {
  transition: transform 0.3s ease;
}
</style>
