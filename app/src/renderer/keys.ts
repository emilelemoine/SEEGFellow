/** The single key table and its dispatcher. */

import {
  changeOverlayOpacity,
  getState,
  pickAndOpenCase,
  setState,
  showScan,
  toggleOverlay,
} from './store'

interface Key {
  show: string
  does: string
  /** Works with no case open. */
  always?: boolean
  match(event: KeyboardEvent): boolean
  run(event: KeyboardEvent): void
}

const hasCommand = (event: KeyboardEvent) => event.ctrlKey || event.metaKey

const isPlain = (event: KeyboardEvent) => !hasCommand(event) && !event.altKey

const letter = (name: string) => (event: KeyboardEvent) =>
  isPlain(event) && !event.shiftKey && event.key.toLowerCase() === name

const symbol =
  (...names: string[]) =>
  (event: KeyboardEvent) =>
    isPlain(event) && names.includes(event.key)

const command = (name: string) => (event: KeyboardEvent) =>
  hasCommand(event) && !event.shiftKey && event.key.toLowerCase() === name

/** `code`, because Shift changes the `key` of a digit. */
const digit = (event: KeyboardEvent) => /^Digit([1-9])$/.exec(event.code)?.[1]

const OVERLAY_STEP = 0.1

function pickScan(event: KeyboardEvent): void {
  const scan = getState().case?.scans[Number(digit(event)) - 1]
  if (!scan) return
  if (event.shiftKey) toggleOverlay(scan.id)
  else showScan(scan.id)
}

function leave(): void {
  setState({ sheet: null, createError: null })
}

export const KEYS: Key[] = [
  { show: 'A', does: 'Axial slice', match: letter('a'), run: () => setState({ view: 'axial' }) },
  {
    show: 'C',
    does: 'Coronal slice',
    match: letter('c'),
    run: () => setState({ view: 'coronal' }),
  },
  {
    show: 'S',
    does: 'Sagittal slice',
    match: letter('s'),
    run: () => setState({ view: 'sagittal' }),
  },
  {
    show: '1-9 / Shift+1-9',
    does: 'Show scan n / lay scan n over it',
    match: (event) => isPlain(event) && digit(event) !== undefined,
    run: pickScan,
  },
  {
    show: ',',
    does: 'Overlay weaker',
    match: symbol(','),
    run: () => changeOverlayOpacity(-OVERLAY_STEP),
  },
  {
    show: '.',
    does: 'Overlay stronger',
    match: symbol('.'),
    run: () => changeOverlayOpacity(OVERLAY_STEP),
  },
  {
    show: 'Ctrl/Cmd+N',
    does: 'New case',
    always: true,
    match: command('n'),
    run: () => setState({ sheet: 'new-case' }),
  },
  {
    show: 'Ctrl/Cmd+O',
    does: 'Open case',
    always: true,
    match: command('o'),
    run: () => void pickAndOpenCase(),
  },
  { show: 'Esc', does: 'Close a sheet', always: true, match: symbol('Escape'), run: leave },
  {
    show: '?',
    does: 'Show these keys',
    always: true,
    match: symbol('?'),
    run: () => setState({ sheet: 'keys' }),
  },
]

/** What the mouse does, for the same sheet. */
export const MOUSE = [
  { show: 'Wheel', does: 'Move through slices' },
  { show: 'Ctrl/Cmd+wheel', does: 'Zoom' },
  { show: 'Click', does: 'Move the crosshair' },
  { show: 'Right-drag', does: 'Change window and level' },
  { show: 'Middle-drag', does: 'Move the image' },
]

function isTyping(event: KeyboardEvent): boolean {
  return event.target instanceof HTMLInputElement
}

export function handleKey(event: KeyboardEvent): void {
  if (isTyping(event)) return
  const { case: opened, sheet } = getState()
  const key = KEYS.find((candidate) => candidate.match(event))
  if (!key) return
  if (!key.always && (!opened || sheet)) return
  event.preventDefault()
  key.run(event)
}
