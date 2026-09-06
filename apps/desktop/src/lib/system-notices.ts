// Reserved user-role notices, including older transcripts. Steer and Redirect
// carry user words: they are control frames, but never system notices.
const SYSTEM_NOTICE_PREFIXES = [
  '[System:',
  '[SYSTEM NOTICE',
  '[System note: the language server reported problems in files you edited this turn, after ',
  '[System note: Your previous turn was interrupted mid-run',
  '[System note: The previous turn was interrupted by a gateway ',
  '[System note: A new message has arrived. The conversation ',
  '[Continue // ',
  '[Retry // ',
  '[Skills // ',
  '[Surface // ',
  '[Model // ',
  '[Personality // ',
  '[Budget // ',
  '[Verify // ',
  '[LSP // ',
  '[Kanban // ',
  '[Gateway // '
] as const

// These two retry texts predate bracketed headers. Match the full row, never a quoted fragment.
const LEGACY_RETRIES = new Set([
  'Your previous turn indicated a tool call but none was included. Do not narrate a plan or restate intent — issue the actual tool call now to continue the task.',
  'You just executed tool calls but returned an empty response. Please process the tool results above and continue with the task.'
])

// Alternation repair may join a one-line notice to a human turn in older histories.
// Like session_rules.turns.without_merged_notices, leave multiline notice bodies alone.
const SINGLE_LINE_NOTICES = [
  '[Model // ',
  '[Personality // ',
  '[Continue // ',
  '[Retry // ',
  '[Budget // ',
  '[SYSTEM NOTICE'
]

export function withoutMergedNotices(text: string): string {
  let start = 0

  while (start < text.length) {
    const end = text.indexOf('\n\n', start)
    if (end < 0) {
      break
    }

    const marker = text.slice(start, end).trim()
    if (marker.includes('\n') || !text.slice(end + 2).trim()) {
      break
    }

    if (
      !SINGLE_LINE_NOTICES.some(prefix => marker.startsWith(prefix)) &&
      !LEGACY_RETRIES.has(marker) &&
      !(marker.startsWith('[System:') && marker.endsWith(']'))
    ) {
      break
    }

    start = end + 2
  }

  return text.slice(start)
}

/** Fallback for rows without display typing, and for distinguishing a hidden
 *  recovery nudge from a hidden prompt that starts its own turn. */
export function isSystemNoticeText(text: string): boolean {
  const start = text.trimStart()

  return start.startsWith('[')
    ? SYSTEM_NOTICE_PREFIXES.some(prefix => start.startsWith(prefix))
    : LEGACY_RETRIES.has(start.trimEnd())
}
