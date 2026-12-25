<template>
  <!-- A save the server could not serve. It stays until a newer save loads, so nobody takes the old policy for the new one. -->
  <p class="refused-save" role="status" data-refused-save>
    {{ name }} cannot be served, so the earlier policy stays in use.
    <span v-if="save.reason === null">The reason is withheld from this view.</span>
    <span v-else>{{ save.reason }}</span>
  </p>
</template>

<script setup>
import { computed } from 'vue'

const props = defineProps({
  // { model, episode, reason }. Null marks what the server did not say.
  save: { type: Object, required: true },
})

const name = computed(() => {
  const { model, episode } = props.save
  if (model !== null) return `Save ${model}`
  if (episode !== null) return `The save after ${episode} ${episode === 1 ? 'episode' : 'episodes'}`
  return 'The latest save'
})
</script>

<style scoped>
.refused-save {
  margin: 0;
  padding: var(--spacing-md);
  background: var(--color-bg-secondary);
  border-radius: var(--border-radius-md);
  color: var(--color-warning);
  font-size: var(--font-size-sm);
  overflow-wrap: anywhere;
}
</style>
