<template>
  <!-- What the server refused, above the panels whose buttons can ask for it. -->
  <p class="refusal" role="alert">
    <span><b v-if="error.command">{{ error.command }} refused. </b>{{ error.message }}</span>
    <button @click="emit('dismiss')" aria-label="Dismiss error">dismiss</button>
  </p>
</template>

<script setup>
defineProps({ error: { type: Object, required: true } })

const emit = defineEmits(['dismiss'])
</script>

<style scoped>
.refusal {
  margin: 0;
  padding: var(--spacing-md);
  display: flex;
  justify-content: space-between;
  gap: var(--spacing-sm);
  background: var(--color-bg-secondary);
  border-radius: var(--border-radius-md);
  color: var(--color-error);
  font-size: var(--font-size-sm);
}

.refusal button {
  background: none;
  border: none;
  color: var(--color-text-secondary);
  cursor: pointer;
  text-decoration: underline;
}
</style>
