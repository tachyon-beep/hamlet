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
    <g v-for="affordance in props.grid.affordances" :key="`affordance-${affordance.x}-${affordance.y}`">
      <rect
        :x="affordance.x * cellSize + cellSize * 0.1"
        :y="affordance.y * cellSize + cellSize * 0.1"
        :width="cellSize * 0.8"
        :height="cellSize * 0.8"
        class="affordance"
        :data-affordance-type="affordance.type"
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

    <!-- Agent trails (last 3 positions with fading opacity) -->
    <g v-for="agent in validAgents" :key="`trail-${agent.id}`" class="agent-trail-group">
      <circle
        v-for="(pos, index) in getAgentTrail(agent.id)"
        :key="`trail-${agent.id}-${index}`"
        :cx="pos.x * cellSize + cellSize / 2"
        :cy="pos.y * cellSize + cellSize / 2"
        :r="cellSize * 0.2"
        :fill="agent.color"
        :opacity="(index + 1) * 0.2"
        class="trail-dot"
      />
    </g>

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
  </div>
  <p v-else-if="props.substrate && (props.substrate.kind !== 'grid' || props.substrate.rank !== 2)" class="grid-unrendered">
    No grid view for this substrate.
  </p>
</template>

<script setup>
import { ref, computed, watch } from 'vue'
import { CELL_SIZE } from '../utils/constants'
import { affordanceGlyph } from '../utils/formatting'
import { useSimulationStore } from '../stores/simulation'

// ✅ Props First: Receive data from parent instead of importing store
const props = defineProps({
  grid: {
    type: [Object, null],
    required: true
  },
  substrate: {
    type: [Object, null],
    required: true
  }
})

// Filter valid agents
const validAgents = computed(() => (props.grid?.agents ?? []).filter(a => a && a.id))

// Agent trail tracking (last 3 positions for each agent)
const agentTrails = ref({})

// Watch for agent position changes and update trail
watch(() => props.grid?.agents, (newAgents) => {
  if (!newAgents || newAgents.length === 0) return

  newAgents.forEach(agent => {
    if (!agent || !agent.id) return

    const currentPos = { x: agent.x, y: agent.y }

    // Initialize trail for new agents
    if (!agentTrails.value[agent.id]) {
      agentTrails.value[agent.id] = []
    }

    const trail = agentTrails.value[agent.id]

    // Check if position changed
    const lastPos = trail.length > 0 ? trail[trail.length - 1] : null
    const positionChanged = !lastPos || lastPos.x !== currentPos.x || lastPos.y !== currentPos.y

    if (positionChanged) {
      // Add current position to trail
      trail.push(currentPos)

      // Keep only last 3 positions
      if (trail.length > 3) {
        trail.shift()
      }
    }
  })
}, { deep: true })

// ✅ Use imported constant
const cellSize = CELL_SIZE

// Get trail positions for an agent (excluding current position)
function getAgentTrail(agentId) {
  const trail = agentTrails.value[agentId]
  if (!trail || trail.length <= 1) return []
  // Return all but the last position (last position is current agent position)
  return trail.slice(0, -1)
}

// ✅ Computed aria-label for screen readers
const gridAriaLabel = computed(() => {
  const agentCount = validAgents.value.length
  const affordanceCount = props.grid.affordances.length
  const wallCount = props.grid.blocked.length

  return `${props.grid.width} by ${props.grid.height} simulation grid. ${wallCount} blocked cells. ${agentCount} agent${agentCount !== 1 ? 's' : ''} visible. ${affordanceCount} affordance${affordanceCount !== 1 ? 's' : ''} available: ${props.grid.affordances.map(a => a.type).join(', ')}.`
})

// Declared icon (payload, else presentation.yaml) or the name-derived abbreviation —
// never a lookup table.
const store = useSimulationStore()
function getAffordanceGlyph(affordance) {
  return affordanceGlyph(affordance.type, store.presentation, affordance.icon)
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
