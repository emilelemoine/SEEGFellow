/** The single key table and its dispatcher. */

import {
  changeOverlayOpacity,
  cycleLabels,
  deleteElectrode,
  getState,
  pickAndOpenCase,
  setState,
  showScan,
  startAdding,
  stepContact,
  stepElectrode,
  stopAdding,
  toggleMarks,
  toggleOverlay,
  undoOrRedo,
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

const command =
  (name: string, withShift = false) =>
  (event: KeyboardEvent) =>
    hasCommand(event) && event.shiftKey === withShift && event.key.toLowerCase() === name

/** `code`, because Shift changes the `key` of a digit. */
const digit = (event: KeyboardEvent) => /^Digit([1-9])$/.exec(event.code)?.[1]

const OVERLAY_STEP = 0.1

/** Enter still presses a focused button, apart from the electrode's own name. */
function isEnterToRename(event: KeyboardEvent): boolean {
  const { target } = event
  const isOtherButton =
    target instanceof HTMLButtonElement && !target.classList.contains('row-name')
  return isPlain(event) && event.key === 'Enter' && !isOtherButton
}

function pickScan(event: KeyboardEvent): void {
  const scan = getState().case?.scans[Number(digit(event)) - 1]
  if (!scan) return
  if (event.shiftKey) toggleOverlay(scan.id)
  else showScan(scan.id)
}

function deleteSelected(): void {
  const { electrodeId } = getState()
  if (electrodeId) void deleteElectrode(electrodeId)
}

function leave(): void {
  if (getState().sheet) setState({ sheet: null, createError: null })
  else stopAdding()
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
    show: 'Up',
    does: 'Previous electrode',
    match: symbol('ArrowUp'),
    run: () => stepElectrode(-1),
  },
  {
    show: 'Down',
    does: 'Next electrode',
    match: symbol('ArrowDown'),
    run: () => stepElectrode(1),
  },
  {
    show: 'Left',
    does: 'Previous contact, deeper',
    match: symbol('ArrowLeft'),
    run: () => stepContact(-1),
  },
  {
    show: 'Right',
    does: 'Next contact, further out',
    match: symbol('ArrowRight'),
    run: () => stepContact(1),
  },
  {
    show: 'N',
    does: 'Add an electrode: click its deepest contact, then its entry point',
    match: letter('n'),
    run: startAdding,
  },
  {
    show: 'L',
    does: 'Labels: none, electrode names, every contact',
    match: letter('l'),
    run: cycleLabels,
  },
  { show: 'M', does: 'Hide or show contact marks', match: letter('m'), run: toggleMarks },
  {
    show: 'Enter',
    does: 'Name the selected electrode',
    match: isEnterToRename,
    run: () => setState({ renaming: getState().electrodeId }),
  },
  {
    show: 'Delete, Backspace',
    does: 'Delete the selected electrode',
    match: symbol('Delete', 'Backspace'),
    run: deleteSelected,
  },
  {
    show: 'Ctrl/Cmd+Z',
    does: 'Undo',
    match: command('z'),
    run: () => void undoOrRedo('undo'),
  },
  {
    show: 'Shift+Ctrl/Cmd+Z',
    does: 'Redo',
    match: command('z', true),
    run: () => void undoOrRedo('redo'),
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
  { show: 'Esc', does: 'Stop adding, or close a sheet', always: true, match: symbol('Escape'), run: leave },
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
  { show: 'Click', does: 'Move the crosshair, and select a contact within 2 mm' },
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
