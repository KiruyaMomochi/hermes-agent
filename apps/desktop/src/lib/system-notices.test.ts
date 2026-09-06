import { describe, expect, it } from 'vitest'

import { chatMessageText, toChatMessages } from './chat-messages'
import { isSystemNoticeText, withoutMergedNotices } from './system-notices'

describe('system-notices', () => {
  it('recognizes both built-in [System: ...] and persisted // HUD runtime notices without matching user frames', () => {
    for (const notice of [
      '[System: The active model for this chat has changed to gpt-5.]',
      '[SYSTEM NOTICE — iteration budget checkpoint]',
      '[Continue // stream cut by network error]',
      '[Retry // missing tool call]',
      '[Skills // available skills updated]',
      '[Surface // active interface: desktop]',
      '[Model // active model changed to claude]',
      '[Personality // overlay cleared]',
      '[Budget // 4/5 tool iterations used (1 remaining)]',
      '[Verify // no fresh passing check recorded]',
      '[LSP // late diagnostics]',
      '[Kanban // board handoff pending]',
      '[Gateway // pending tool outputs]'
    ]) {
      expect(isSystemNoticeText(notice)).toBe(true)
    }

    for (const userText of [
      'ordinary question',
      '[Steer // mid-turn user message]\nhello\n[/Steer]',
      '[Redirect // follow-up]\nhello',
      'Why did I get [Retry // missing tool call]?'
    ]) {
      expect(isSystemNoticeText(userText)).toBe(false)
    }
  })

  it('strips single-line notices merged onto user prompts without stripping multiline notice bodies', () => {
    expect(withoutMergedNotices('[Model // active model changed to x]\n\nactual ask')).toBe('actual ask')
    expect(withoutMergedNotices('[System: model switched]\n\n[Retry // empty reply]\n\nactual ask')).toBe('actual ask')
    const verifyBody = '[Verify // no fresh passing check]\n\nChanged paths:\n- a.py'
    expect(withoutMergedNotices(verifyBody)).toBe(verifyBody)
  })

  it('hides untyped runtime notices in toChatMessages while keeping typed steers quoting notices', () => {
    const messages = toChatMessages([
      { role: 'user', content: 'first ask', timestamp: 1 },
      { role: 'user', content: '[Retry // missing tool call]', timestamp: 2 },
      { role: 'user', content: '[Retry // quoted inside steer]', display_kind: 'steer', timestamp: 3 }
    ])

    expect(messages[0].hidden).toBeUndefined()
    expect(messages[1].hidden).toBe(true)
    expect(messages[2].hidden).toBeUndefined()
    expect(chatMessageText(messages[2])).toBe('[Retry // quoted inside steer]')
  })
})
