<template>
  <div class="app">
    <!-- ✅ Semantic HTML: header with role="banner" -->
    <header class="header" role="banner">
      <h1>Townlet - Live Viewer</h1>
      <MinimalControls
        v-if="isConnected"
        :speed="store.speed"
        :source-kind="store.sourceKind"
        :auto-mode="store.autoCheckpointMode"
        @disconnect="store.disconnect"
        @set-speed="store.setSpeed"
        @refresh-checkpoint="store.refreshCheckpoint"
        @toggle-auto-checkpoint="store.toggleAutoCheckpoint"
      />
    </header>

    <!-- ✅ Semantic HTML: main with role="main" -->
    <main class="main-container" role="main">
      <!-- ✅ Top row: three-column layout (meters, grid, stats) -->
      <div class="top-row">
        <!-- ✅ Semantic HTML: aside for meters panel (left) -->
        <aside class="meters-panel" aria-label="Agent status panels">
          <MeterPanel
            :agent-meters="store.agentMeters"
            :meter-metadata="store.meterMetadata"
            :presentation="store.presentation"
            :dependencies="store.source?.dependencies ?? []"
            :cap-progress="store.capProgress"
            :agent-age="store.agentAge"
          />

          <RewardPanel v-if="showing" :transition="store.transition" />
        </aside>

        <!-- Agent Behaviour (consolidated panel - centre left) -->
        <aside class="behavior-panel" aria-label="Agent behaviour">
          <AgentBehaviorPanel
            v-if="showing"
            :action="store.lastAction"
            :action-labels="store.actionLabels"
            :entry="store.frame?.entry ?? null"
            :successor="store.frame?.successor ?? null"
            :resolution="store.frame?.resolution ?? null"
            :presentation="store.presentation"
            :mapped="store.grid !== null"
            :progress="store.viewerProgress"
          />
          <OfferTable
            v-if="showing"
            :offers="store.source?.offers ?? null"
            :readings="store.frame?.offers ?? []"
            :resolved="store.frame?.resolution?.resolved ?? null"
            :presentation="store.presentation"
          />
        </aside>

      <!-- ✅ Semantic HTML: region for grid visualization -->
      <div class="grid-container" role="region" aria-label="Simulation grid">
        <!-- Time of day is shown only when the frame contains a clock reading. -->
        <TimeOfDayBar
          v-if="showing && store.temporalEnabled"
          :time-of-day="store.timeOfDay"
          :day-length="store.dayLength"
          :decision-tick="store.transition.events.decision_tick"
        />

        <!-- ✅ Zoom control in bottom right (only when connected) -->
        <ZoomControl
          v-if="showing"
          :zoom="store.gridZoom"
          @update:zoom="store.setZoom"
          class="zoom-control-position"
        />

        <p v-if="store.serverStopped && !isConnecting && !connectionError" class="stopped" role="status" data-stopped>
          The viewer's server has stopped.
          {{ store.source.ended === 'complete' ? 'This is the last it sent.' : 'There may be decisions that it never showed.' }}
          <button @click="store.connect">Connect again</button>
        </p>

        <!-- ✅ Show loading state while connecting -->
        <LoadingState
          v-if="isConnecting"
          message="Connecting to simulation server..."
        />

        <!-- ✅ Show error state if connection failed -->
        <ErrorState
          v-else-if="connectionError"
          :title="connectionError.title"
          :message="connectionError.message"
          @retry="store.connect"
        />

        <!-- ✅ Show grid when connected, and the last one after the server stopped -->
        <div
          v-else-if="showing"
          class="grid-wrapper"
          :style="{ transform: `scale(${store.gridZoom})` }"
        >
          <AspatialView
            v-if="store.substrateMetadata?.kind === 'aspatial'"
            :meters="store.agentMeters"
            :meter-metadata="store.meterMetadata"
            :presentation="store.presentation"
          />
          <Grid
            v-else
            :grid="store.grid"
            :substrate="store.substrateMetadata"
            :presentation="store.presentation"
            :trail="store.agentTrail"
            :progress="store.interactionProgress"
          />
        </div>

        <!-- ✅ Show empty state when not connected -->
        <div v-else class="not-connected-message">
          <p>Not connected to simulation server.</p>
          <p class="hint">Click here to connect and start the simulation.</p>
          <button @click="store.connect" class="connect-button">
            Connect
          </button>
        </div>
      </div>

        <!-- ✅ Semantic HTML: aside for right panel (stats and visualizations) -->
        <aside class="right-panel" aria-label="Episode statistics and visualizations">
          <RefusalNote v-if="store.lastError" :error="store.lastError" @dismiss="store.dismissError" />
          <RefusedSaveNote v-if="showing && store.refusedSave" :save="store.refusedSave" />
          <SourcePanel
            v-if="showing"
            :source="store.source"
            :connected="store.isConnected"
            :frame="store.frame"
            :standing="store.displayed?.status ?? store.decision?.status ?? null"
            :gaps="store.gaps"
            :discards="store.discards"
            :unlisted-discards="store.unlistedDiscards"
            :paused="store.paused"
            :totals="store.totals"
            @follow="store.follow"
            @pause="store.pause"
            @resume="store.resume"
            @step="store.step"
            @seek="store.seek"
          />
          <ReplayPanel
            v-if="store.isConnected"
            :recordings="store.recordings"
            :listed="store.recordingsListed"
            :replay="store.replay"
            :playing="store.replay !== null && !store.paused && !store.replay.finished"
            @list="store.listRecordings"
            @load="store.loadReplay"
            @play="store.resume"
            @pause="store.pause"
            @step="store.step"
            @restart="store.restartReplay"
            @leave="store.leaveReplay"
          />
          <EpisodeSummaries
            v-if="showing && store.sourceKind !== 'training'"
            :summaries="store.visibleSummaries"
            :replay="store.sourceKind === 'recording'"
          />
          <DecisionLog
            v-if="showing"
            :decisions="store.recentDecisions"
            :action-labels="store.actionLabels"
            :presentation="store.presentation"
          />
          <StatsPanel
            v-if="showing && store.sourceKind !== 'recording'"
            :current-episode="store.currentEpisode"
            :current-step="store.currentStep"
            :episode-history="store.episodeHistory"
            :checkpoint-episode="store.sourceKind === 'checkpoint' ? store.checkpointEpisode : null"
          />
          <!-- Critical Event Log -->
          <CriticalEventLog
            v-if="showing"
            :events="store.alerts"
            @clear="store.clearAlertLog"
          />
        </aside>
      </div>
    </main>
  </div>
</template>

<script setup>
import { computed } from 'vue'
import { useSimulationStore } from './stores/simulation'
import Grid from './components/Grid.vue'
import AspatialView from './components/AspatialView.vue'
import MeterPanel from './components/MeterPanel.vue'
import MinimalControls from './components/MinimalControls.vue'
import EpisodeSummaries from './components/EpisodeSummaries.vue'
import TimeOfDayBar from './components/TimeOfDayBar.vue'
import RewardPanel from './components/RewardPanel.vue'
import StatsPanel from './components/StatsPanel.vue'
import LoadingState from './components/LoadingState.vue'
import ErrorState from './components/ErrorState.vue'
import AgentBehaviorPanel from './components/AgentBehaviorPanel.vue'
import DecisionLog from './components/DecisionLog.vue'
import OfferTable from './components/OfferTable.vue'
import SourcePanel from './components/SourcePanel.vue'
import CriticalEventLog from './components/CriticalEventLog.vue'
import ZoomControl from './components/ZoomControl.vue'
import RefusalNote from './components/RefusalNote.vue'
import RefusedSaveNote from './components/RefusedSaveNote.vue'
import ReplayPanel from './components/ReplayPanel.vue'

const store = useSimulationStore()
const isConnected = computed(() => store.isConnected)
// What there is to look at: a live connection, or what a stopped server sent last.
const showing = computed(() => store.isConnected || store.serverStopped)
const isConnecting = computed(() => store.isConnecting)
const connectionError = computed(() => store.connectionError)
</script>

<style scoped>
/* Over the map's lower edge, so that the last decision keeps its place. The width leaves room for the zoom control. */
.stopped {
  position: absolute;
  bottom: var(--spacing-md);
  left: var(--spacing-md);
  max-width: 60%;
  margin: 0;
  z-index: 1;
}

/* ✅ Refactored to use design tokens from variables.css */
.app {
  width: 100%;
  height: 100vh;
  display: flex;
  flex-direction: column;
  background: var(--color-bg-primary);
  color: var(--color-text-primary);
  overflow: hidden;
}

/* ✅ Mobile-first header */
.header {
  display: flex;
  justify-content: space-between;
  align-items: center;
  padding: var(--spacing-sm) var(--spacing-md);
  border-bottom: 1px solid var(--color-bg-tertiary);
  flex-wrap: wrap;
  gap: var(--spacing-sm);
}

.header h1 {
  margin: 0;
  font-size: var(--font-size-lg);
  font-weight: var(--font-weight-semibold);
}

/* ✅ Larger header on tablet+ */
@media (min-width: 768px) {
  .header {
    padding: var(--spacing-md) var(--spacing-lg);
    flex-wrap: nowrap;
  }

  .header h1 {
    font-size: var(--font-size-xl);
  }
}

/* ✅ Full size header on desktop */
@media (min-width: 1024px) {
  .header {
    padding: var(--spacing-md) var(--spacing-xl);
  }

  .header h1 {
    font-size: var(--font-size-2xl);
  }
}

/* ✅ Mobile-first responsive layout - now with top row + bottom panel */
.main-container {
  flex: 1;
  display: flex;
  flex-direction: column;
  gap: 0; /* No gap - bottom panel handles its own spacing */
  padding: 0;
  overflow: hidden;
}

/* Top row contains the three-column layout (meters, grid, stats) */
.top-row {
  flex: 1;
  display: flex;
  flex-direction: column;
  gap: var(--spacing-md);
  padding: var(--spacing-md);
  overflow-y: auto;
  overflow-x: hidden;
}

/* Meters panel (left) */
.meters-panel {
  width: 100%;
  display: flex;
  flex-direction: column;
  gap: 2px;
  height: 100%;
  min-height: 0; /* Allow flex children to shrink */
}

/* Behaviour panel (centre-left) */
.behavior-panel {
  width: 100%;
  display: flex;
  flex-direction: column;
  gap: var(--spacing-md);
  height: 100%;
  min-height: 0; /* Allow flex children to shrink */
  overflow-y: auto;
}

.grid-container {
  flex: 1;
  display: flex;
  align-items: center;
  justify-content: center;
  background: var(--color-bg-secondary);
  border-radius: var(--border-radius-md);
  padding: var(--spacing-md);
  min-width: 0;
  height: 100%;
  min-height: 0; /* Allow flex children to shrink */
  position: relative; /* Anchor the decision clock and zoom control. */
}

.grid-wrapper {
  position: relative;
  transition: transform var(--transition-base);
  transform-origin: center;
}

/* ✅ Position zoom control in bottom right corner of grid container */
.zoom-control-position {
  position: absolute;
  bottom: var(--spacing-md);
  right: var(--spacing-md);
  z-index: var(--z-index-dropdown);
}

.right-panel {
  overflow-y: auto;
  width: 100%;
  display: flex;
  flex-direction: column;
  gap: var(--spacing-md);
  height: 100%;
  min-height: 0; /* Allow flex children to shrink */
}

/* ✅ Tablet breakpoint: side-by-side panels */
@media (min-width: 768px) {
  .top-row {
    flex-direction: row;
    gap: var(--spacing-lg);
    padding: var(--spacing-lg);
  }

  .meters-panel {
    width: 300px;
    flex-shrink: 0;
    gap: 2px;
  }

  .behavior-panel {
    width: 300px;
    flex-shrink: 0;
    gap: var(--spacing-lg);
  }

  .grid-container {
    padding: var(--spacing-lg);
  }

  .right-panel {
    width: 300px;
    flex-shrink: 0;
    gap: var(--spacing-lg);
  }
}

/* ✅ Desktop breakpoint: full layout */
@media (min-width: 1024px) {
  .top-row {
    padding: var(--spacing-xl);
  }

  .meters-panel {
    width: 300px;
  }

  .behavior-panel {
    width: 300px;
  }

  .grid-container {
    padding: var(--spacing-xl);
  }

  .right-panel {
    width: 300px;
  }
}

/* ✅ Not connected message styling */
.not-connected-message {
  text-align: center;
  color: var(--color-text-secondary);
  padding: var(--spacing-2xl);
  display: flex;
  flex-direction: column;
  align-items: center;
  gap: var(--spacing-md);
}

.not-connected-message p {
  margin: 0;
  font-size: var(--font-size-base);
}

.not-connected-message .hint {
  font-size: var(--font-size-sm);
  color: var(--color-text-tertiary);
  max-width: 400px;
}

.connect-button {
  padding: var(--spacing-md) var(--spacing-xl);
  background: var(--color-success);
  border: none;
  border-radius: var(--border-radius-md);
  color: var(--color-text-on-dark);
  font-size: var(--font-size-base);
  font-weight: var(--font-weight-semibold);
  cursor: pointer;
  transition: all var(--transition-base);
  margin-top: var(--spacing-md);
}

.connect-button:hover {
  background: var(--color-interactive-hover);
  transform: translateY(-2px);
  box-shadow: 0 4px 12px rgba(34, 197, 94, 0.3);
}

.connect-button:active {
  transform: translateY(0);
}
</style>
