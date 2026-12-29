/** The single key table and its dispatcher. */

import {
  changeOverlayOpacity,
  cycleLabels,
  deleteElectrode,
  deleteSelectedContact,
  getState,
  pickAndOpenCase,
  refitElectrode,
  reviewAndGoOn,
  setState,
  shiftNumbers,
  showScan,
  showView,
  showWholeHead,
  startAdding,
  stepContact,
  stepElectrode,
  stopAdding,
  toggleMarks,
  toggleOverlay,
  toggleReview,
  undoOrRedo,
} from './store'

interface Key {
  show: string
  does: string
  /** Works with no case open. */
  always?: boolean
  reviewOnly?: boolean
  match(event: KeyboardEvent): boolean
  run(event: KeyboardEvent): void
}

const hasCommand = (event: KeyboardEvent) => event.ctrlKey || event.metaKey

const isPlain = (event: KeyboardEvent) => !hasCommand(event) && !event.altKey

const letter =
  (name: string, withShift = false) =>
  (event: KeyboardEvent) =>
    isPlain(event) && event.shiftKey === withShift && event.key.toLowerCase() === name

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
  const { electrodeId, mode } = getState()
  if (mode === 'review') void deleteSelectedContact()
  if (mode === 'browse' && electrodeId) void deleteElectrode(electrodeId)
}

function refit(): void {
  const { electrodeId } = getState()
  if (electrodeId) void refitElectrode(electrodeId, true)
}

function refitFromScratch(): void {
  const { electrodeId } = getState()
  if (electrodeId && window.confirm('Measure again and discard the changes you made by hand?')) {
    void refitElectrode(electrodeId, false)
  }
}

function leave(): void {
  if (getState().sheet) setState({ sheet: null, createError: null })
  else stopAdding()
}

export const KEYS: Key[] = [
  { show: 'A', does: 'Axial slice', match: letter('a'), run: () => showView('axial') },
  {
    show: 'C',
    does: 'Coronal slice',
    match: letter('c'),
    run: () => showView('coronal'),
  },
  {
    show: 'S',
    does: 'Sagittal slice',
    match: letter('s'),
    run: () => showView('sagittal'),
  },
  {
    show: 'D',
    does: 'Whole head with every electrode; in review, there and back',
    match: letter('d'),
    run: showWholeHead,
  },
  {
    show: 'E',
    does: 'Along the selected electrode',
    match: letter('e'),
    run: () => showView('along'),
  },
  { show: 'R', does: 'Review: correct contacts, on or off', match: letter('r'), run: toggleReview },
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
    does: 'Delete the selected electrode; in review, the selected contact',
    match: symbol('Delete', 'Backspace'),
    run: deleteSelected,
  },
  {
    show: '-',
    does: 'Review: every number of this electrode down by one',
    reviewOnly: true,
    match: symbol('-'),
    run: () => void shiftNumbers(-1),
  },
  {
    show: '=',
    does: 'Review: every number of this electrode up by one',
    reviewOnly: true,
    match: symbol('='),
    run: () => void shiftNumbers(1),
  },
  {
    show: 'F',
    does: 'Review: measure again, keeping contacts changed by hand',
    reviewOnly: true,
    match: letter('f'),
    run: refit,
  },
  {
    show: 'Shift+F',
    does: 'Review: measure again and discard changes by hand',
    reviewOnly: true,
    match: letter('f', true),
    run: refitFromScratch,
  },
  {
    show: 'Space',
    does: 'Review: mark as reviewed and go to the next electrode',
    reviewOnly: true,
    match: symbol(' '),
    run: reviewAndGoOn,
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
  { show: 'Wheel, along view', does: 'Zoom along the electrode' },
  { show: 'Drag the head', does: 'Turn it; the wheel zooms' },
  { show: 'Click in the head', does: 'Select the electrode and contact there' },
  { show: 'Drag a tick', does: 'Review: move that contact' },
  { show: 'Alt-drag a strip', does: 'Review: slide the whole electrode' },
  { show: 'Double-click a strip', does: 'Review: add a contact there' },
]

function isTyping(event: KeyboardEvent): boolean {
  return event.target instanceof HTMLInputElement
}

export function handleKey(event: KeyboardEvent): void {
  if (isTyping(event)) return
  const { case: opened, sheet, mode } = getState()
  const key = KEYS.find((candidate) => candidate.match(event))
  if (!key) return
  if (!key.always && (!opened || sheet)) return
  if (key.reviewOnly && mode !== 'review') return
  event.preventDefault()
  key.run(event)
}
