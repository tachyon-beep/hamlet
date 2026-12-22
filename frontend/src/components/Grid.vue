<template>
  <div v-if="props.grid" class="grid-container">
    <!-- ✅ SVG with role and comprehensive aria-label -->
    <svg
      :viewBox="`0 0 ${props.grid.width * cellSize} ${props.grid.height * cellSize}`"
      class="grid-svg"
      role="img"
      :aria-label="gridAriaLabel"
    >
      <!-- Grid cells -->
      <g v-for="y in props.grid.height" :key="`row-${y}`">
        <rect
          v-for="x in props.grid.width"
          :key="`cell-${x}-${y}`"
          :x="(x - 1) * cellSize"
          :y="(y - 1) * cellSize"
          :width="cellSize"
          :height="cellSize"
          class="grid-cell"
        />
      </g>

      <!-- Walls -->
      <rect
        v-for="[x, y] in props.grid.blocked"
        :key="`wall-${x}-${y}`"
        :x="x * cellSize"
        :y="y * cellSize"
        :width="cellSize"
        :height="cellSize"
        class="grid-wall"
      />

      <!-- Affordances -->
    <g v-for="affordance in props.grid.affordances" :key="`affordance-${affordance.type}`">
      <rect
        :x="affordance.x * cellSize + cellSize * 0.1"
        :y="affordance.y * cellSize + cellSize * 0.1"
        :width="cellSize * 0.8"
        :height="cellSize * 0.8"
        class="affordance"
        :data-affordance-type="affordance.type"
        :style="markerStyle(affordance.type)"
        rx="8"
      />
      <text
        :x="affordance.x * cellSize + cellSize / 2"
        :y="affordance.y * cellSize + cellSize / 2"
        class="affordance-label"
        text-anchor="middle"
        dominant-baseline="middle"
      >
        {{ getAffordanceGlyph(affordance) }}
      </text>
    </g>

    <!-- Where the displayed episode's agent was before (up to two earlier positions, fading) -->
    <g v-for="agent in validAgents.slice(0, 1)" :key="`trail-${agent.id}`" class="agent-trail-group">
      <circle
        v-for="(pos, index) in trail"
        :key="`trail-${agent.id}-${index}`"
        :cx="pos.x * cellSize + cellSize / 2"
        :cy="pos.y * cellSize + cellSize / 2"
        :r="cellSize * 0.2"
        :fill="agent.color"
        :opacity="(index + 1) * 0.2"
        class="trail-dot"
      />
    </g>

    <!-- Progress through the interaction the first agent is in -->
    <circle
      v-for="agent in progress > 0 ? validAgents.slice(0, 1) : []"
      :key="`progress-${agent.id}`"
      :cx="agent.x * cellSize + cellSize / 2"
      :cy="agent.y * cellSize + cellSize / 2"
      :r="cellSize * 0.42"
      :transform="`rotate(-90 ${agent.x * cellSize + cellSize / 2} ${agent.y * cellSize + cellSize / 2})`"
      pathLength="100"
      :stroke-dasharray="`${progress * 100} 100`"
      class="interaction-progress"
    >
      <title>Interaction progress</title>
    </circle>

    <!-- Agents -->
    <g v-for="agent in validAgents" :key="agent.id" class="agent-group">
      <!-- Outer glow with pulse animation -->
      <circle
        :cx="agent.x * cellSize + cellSize / 2"
        :cy="agent.y * cellSize + cellSize / 2"
        :r="cellSize * 0.45"
        :fill="agent.color"
        class="agent-glow"
        opacity="0.3"
      />
      <!-- Main agent circle (increased from 0.3 to 0.35) -->
      <circle
        :cx="agent.x * cellSize + cellSize / 2"
        :cy="agent.y * cellSize + cellSize / 2"
        :r="cellSize * 0.35"
        :fill="agent.color"
        class="agent-circle"
      />
      <text
        :x="agent.x * cellSize + cellSize / 2"
        :y="agent.y * cellSize + cellSize / 2"
        class="agent-label"
        text-anchor="middle"
        dominant-baseline="middle"
      >
        {{ agent.id ? agent.id.replace('agent_', '') : '?' }}
      </text>
    </g>
  </svg>
  <p v-if="!props.grid.blocked" class="grid-unrendered" data-walls>Walls are not supplied.</p>
  <p v-if="!props.grid.affordances" class="grid-unrendered" data-unmapped-offers>Offers are not supplied on this map.</p>
  </div>
  <p v-else-if="props.substrate && (props.substrate.kind !== 'grid' || props.substrate.rank !== 2)" class="grid-unrendered">
    No grid view for this substrate. The decision and offers panels give positions as numbers.
  </p>
</template>

<script setup>
import { computed } from 'vue'
import { CELL_SIZE } from '../utils/constants'
import { affordanceColor, affordanceGlyph } from '../utils/formatting'

// ✅ Props First: Receive data from parent instead of importing store
const props = defineProps({
  grid: {
    type: [Object, null],
    required: true
  },
  substrate: {
    type: [Object, null],
    required: true
  },
  presentation: {
    type: [Object, null],
    required: true
  },
  // Earlier positions in the displayed episode, oldest first, from the recorded decisions.
  trail: {
    type: Array,
    required: true
  },
  // Interaction progress of the displayed agent, 0 to 1. Null when the source has none.
  progress: {
    type: [Number, null],
    required: true
  }
})

// Filter valid agents
const validAgents = computed(() => (props.grid?.agents ?? []).filter(a => a && a.id))

// ✅ Use imported constant
const cellSize = CELL_SIZE

// ✅ Computed aria-label for screen readers
const gridAriaLabel = computed(() => {
  const agentCount = validAgents.value.length
  const { width, height, affordances, blocked } = props.grid
  const walls = blocked ? `${blocked.length} blocked cells` : 'Blocked cells are not supplied'
  const agents = `${agentCount} agent${agentCount === 1 ? '' : 's'} visible`
  // The map can hold fewer offers than the level has.
  const names = affordances?.length ? `: ${affordances.map(a => a.type).join(', ')}` : ''
  const offers = affordances ? `${affordances.length} offer${affordances.length === 1 ? '' : 's'} shown${names}` : 'Offers are not supplied'
  return `${width} by ${height} simulation grid. ${walls}. ${agents}. ${offers}.`
})

// Declared icon (payload, else presentation.yaml) or the name-derived abbreviation —
// never a lookup table.
function getAffordanceGlyph(affordance) {
  return affordanceGlyph(affordance.type, props.presentation, affordance.icon)
}

// The declared colour, or the one neutral marker of the stylesheet.
function markerStyle(type) {
  const color = affordanceColor(type, props.presentation)
  return color ? { fill: color } : {}
}
</script>

<style scoped>
/* ✅ Refactored to use design tokens */
.grid-container {
  position: relative;
  width: 100%;
  height: 100%;
  display: flex;
  flex-direction: column;
  align-items: center;
  justify-content: center;
}

/* ✅ Mobile-first: responsive grid sizing */
.grid-svg {
  width: 100%;
  height: auto;
  max-width: 100%;
  max-height: 400px;
}

@media (min-width: 768px) {
  .grid-svg {
    max-height: 500px;
  }
}

@media (min-width: 1024px) {
  .grid-svg {
    max-width: var(--layout-max-grid-size);
    max-height: var(--layout-max-grid-size);
  }
}

.grid-cell {
  fill: var(--color-bg-secondary);
  stroke: var(--color-bg-tertiary);
  stroke-width: 1;
}

.grid-wall {
  fill: #505966;
  stroke: #9aa5b1;
  stroke-width: 2;
}

.grid-unrendered {
  color: var(--color-text-secondary);
}

.affordance {
  /* One generic look for every affordance: colour is not inferred from the name. */
  fill: var(--color-bg-tertiary);
  stroke: var(--color-info);
  stroke-width: 2;
  transition: all var(--transition-base);
}

.affordance-label {
  font-size: 32px;
  pointer-events: none;
  user-select: none;
}

.agent-trail-group {
  pointer-events: none;
}

.trail-dot {
  transition: opacity var(--transition-base);
}

.interaction-progress {
  fill: none;
  stroke: var(--color-warning);
  stroke-width: 8;
}

.agent-group {
  transition: all var(--transition-base);
}

.agent-glow {
  animation: agent-pulse 2s ease-in-out infinite;
  transform-box: fill-box;
  transform-origin: center;
}

@keyframes agent-pulse {
  0%, 100% {
    opacity: 0.3;
    transform: scale(1);
  }
  50% {
    opacity: 0.5;
    transform: scale(1.1);
  }
}

.agent-circle {
  filter: drop-shadow(0 2px 4px rgba(0, 0, 0, 0.3));
}

.agent-label {
  fill: white;
  font-size: var(--font-size-sm);
  font-weight: var(--font-weight-semibold);
  pointer-events: none;
  user-select: none;
}
</style>
