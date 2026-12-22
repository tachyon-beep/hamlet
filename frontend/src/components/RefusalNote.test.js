import { mount } from '@vue/test-utils'
import { describe, expect, it } from 'vitest'
import RefusalNote from './RefusalNote.vue'

describe('RefusalNote', () => {
  it('names the refused command and lets the note be dismissed', async () => {
    const wrapper = mount(RefusalNote, { props: { error: { command: 'seek', message: 'Decision 9 is not available.' } } })
    expect(wrapper.find('[role="alert"]').text()).toContain('seek refused. Decision 9 is not available.')
    await wrapper.find('[aria-label="Dismiss error"]').trigger('click')
    expect(wrapper.emitted('dismiss')).toHaveLength(1)
  })
})
