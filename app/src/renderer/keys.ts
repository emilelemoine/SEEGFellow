/** The single key table and its dispatcher. */

import type { HelpRow, HelpSection } from './KeyHelp'
import {
  acceptAlignment,
  changeOverlayOpacity,
  chooseOtherEnd,
  cycleLabels,
  deleteElectrode,
  deleteSelectedContact,
  finishPlacing,
  fitHead,
  flickMovingScan,
  getState,
  leaveAligning,
  type Mode,
  pickAndOpenCase,
  refitElectrode,
  reviewAndGoOn,
  setState,
  shiftNumbers,
  shiftScan,
  showScan,
  showView,
  showWholeHead,
  startAdding,
  startLocating,
  startRealigning,
  stepContact,
  stepElectrode,
  stopPlacing,
  toggleMarks,
  toggleCtOverlay,
  toggleOverlay,
  toggleReview,
  turnScan,
  undoOrRedo,
} from './store'

export interface Key {
  show: string
  does: string
  /** Works with no case open. */
  always?: boolean
  /** The only mode it works in; there it comes before the others. */
  only?: Mode
  match(event: KeyboardEvent): boolean
  run(event: KeyboardEvent): void
}

const hasCommand = (event: KeyboardEvent) => event.ctrlKey || event.metaKey

export const isPlain = (event: KeyboardEvent) => !hasCommand(event) && !event.altKey

export const letter =
  (name: string, withShift = false) =>
  (event: KeyboardEvent) =>
    isPlain(event) && event.shiftKey === withShift && event.key.toLowerCase() === name

/** With Shift or without. */
const anyLetter = (name: string) => (event: KeyboardEvent) =>
  isPlain(event) && event.key.toLowerCase() === name

export const symbol =
  (...names: string[]) =>
  (event: KeyboardEvent) =>
    isPlain(event) && names.includes(event.key)

const command =
  (name: string, withShift = false) =>
  (event: KeyboardEvent) =>
    hasCommand(event) && event.shiftKey === withShift && event.key.toLowerCase() === name

/** `code`, because Shift changes the `key` of a digit. */
export const digit = (event: KeyboardEvent) => /^Digit([1-9])$/.exec(event.code)?.[1]

export const OVERLAY_STEP = 0.1
const SHIFT_MM = { normal: 1, fine: 0.1 }
const TURN_DEG = { normal: 0.5, fine: 0.1 }

const ARROWS: Record<string, [right: number, up: number]> = {
  ArrowLeft: [-1, 0],
  ArrowRight: [1, 0],
  ArrowUp: [0, 1],
  ArrowDown: [0, -1],
}

function shiftByArrow({ key, shiftKey }: KeyboardEvent): void {
  const step = shiftKey ? SHIFT_MM.fine : SHIFT_MM.normal
  const [right, up] = ARROWS[key]
  shiftScan(right * step, up * step)
}

const turnBy = (direction: 1 | -1) => (event: KeyboardEvent) =>
  turnScan(direction * (event.shiftKey ? TURN_DEG.fine : TURN_DEG.normal))

/** Enter still presses a focused button, apart from the electrode's own name. */
function isEnterToRename(event: KeyboardEvent): boolean {
  const { target } = event
  const isOtherButton =
    target instanceof HTMLButtonElement && !target.classList.contains('row-name')
  return isPlain(event) && event.key === 'Enter' && !isOtherButton
}

export function pickScan(event: KeyboardEvent): void {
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
  else if (getState().mode === 'align') leaveAligning()
  else stopPlacing()
}

/** The keys and the mouse, by the steps of the work on a case. */
const SECTIONS: { title: string; note?: string; keys: Key[]; mouse: HelpRow[] }[] = [
  {
    title: '1. Open a case',
    keys: [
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
    ],
    mouse: [],
  },
  {
    title: '2. Look at the scans',
    keys: [
      {
        show: 'A',
        does: 'Axial slice; in review, of the slice under the strips',
        match: letter('a'),
        run: () => showView('axial'),
      },
      {
        show: 'C',
        does: 'Coronal slice; in review, of the slice under the strips',
        match: letter('c'),
        run: () => showView('coronal'),
      },
      {
        show: 'S',
        does: 'Sagittal slice; in review, of the slice under the strips',
        match: letter('s'),
        run: () => showView('sagittal'),
      },
      {
        show: 'G',
        does: 'All three slices, with the whole head at the upper right',
        match: letter('g'),
        run: () => showView('four'),
      },
      {
        show: 'D',
        does: 'Whole head with every electrode; in review, there and back',
        match: letter('d'),
        run: showWholeHead,
      },
      {
        show: 'H',
        does: 'Bring the head back to the middle, at its first size',
        match: letter('h'),
        run: fitHead,
      },
      {
        show: '1-9 / Shift+1-9',
        does: 'Show scan n / lay scan n over it',
        match: (event) => isPlain(event) && digit(event) !== undefined,
        run: pickScan,
      },
      {
        show: 'O',
        does: 'Lay the CT over the T1, on or off',
        match: letter('o'),
        run: toggleCtOverlay,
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
        show: 'L',
        does: 'Labels: none, electrode names, every contact',
        match: letter('l'),
        run: cycleLabels,
      },
      { show: 'M', does: 'Hide or show contact marks', match: letter('m'), run: toggleMarks },
    ],
    mouse: [
      { show: 'Wheel', does: 'Move through slices' },
      { show: 'Ctrl/Cmd+wheel', does: 'Zoom' },
      { show: 'Shift+drag, middle-drag', does: 'Move the image' },
      { show: 'Right-drag', does: 'Change window and level' },
      { show: 'Click', does: 'Move the crosshair, and select a contact within 2 mm' },
      { show: 'Drag the head', does: 'Turn it; the wheel zooms' },
      { show: 'Click in the head', does: 'Select the electrode and contact there' },
    ],
  },
  {
    title: '3. Align the T1 to the CT',
    note: 'These work once Align, at the upper right, is on.',
    keys: [
      {
        show: 'Arrows',
        does: 'Move the scan 1 mm; with Shift 0.1 mm',
        only: 'align',
        match: symbol(...Object.keys(ARROWS)),
        run: shiftByArrow,
      },
      {
        show: 'Q',
        does: 'Turn the scan 0.5 degree to the left; with Shift 0.1',
        only: 'align',
        match: anyLetter('q'),
        run: turnBy(1),
      },
      {
        show: 'W',
        does: 'Turn the scan 0.5 degree to the right; with Shift 0.1',
        only: 'align',
        match: anyLetter('w'),
        run: turnBy(-1),
      },
      {
        show: 'X',
        does: 'Hide the scan, and show it again',
        only: 'align',
        match: letter('x'),
        run: flickMovingScan,
      },
      {
        show: 'Enter',
        does: 'Accept',
        only: 'align',
        match: symbol('Enter'),
        run: () => void acceptAlignment(),
      },
    ],
    mouse: [],
  },
  {
    title: '4. Go through the electrodes and name them',
    keys: [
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
    ],
    mouse: [
      { show: 'Drag an electrode in the list', does: 'Change its order, or its side' },
      { show: 'Right-click it in the list', does: 'Its contact count and spacing, and Refit' },
      { show: 'Click an eye in the list', does: 'Hide or show that electrode, or that whole side' },
    ],
  },
  {
    title: '5. Add or realign an electrode',
    keys: [
      {
        show: 'N',
        does: 'Add an electrode: click its deepest contact, then its outermost',
        match: letter('n'),
        run: () => startAdding(),
      },
      {
        show: 'P',
        does: 'Realign the selected electrode: click its deepest or outermost contact',
        match: letter('p'),
        run: startRealigning,
      },
      {
        show: 'P',
        does: 'While adding or realigning: go to the other end',
        only: 'place',
        match: letter('p'),
        run: chooseOtherEnd,
      },
      {
        show: 'Enter',
        does: 'While realigning: measure again between the two ends',
        only: 'place',
        match: symbol('Enter'),
        run: () => void finishPlacing(),
      },
    ],
    mouse: [
      { show: 'Click', does: 'Put down that end of the electrode' },
    ],
  },
  {
    title: '6. Review the contacts',
    note: 'Turn it on with R first.',
    keys: [
      { show: 'R', does: 'Review on or off', match: letter('r'), run: toggleReview },
      {
        show: 'E',
        does: 'Along the selected electrode, also without Review',
        match: letter('e'),
        run: () => showView('along'),
      },
      {
        show: 'Space',
        does: 'Mark as reviewed and go to the next electrode',
        only: 'review',
        match: symbol(' '),
        run: reviewAndGoOn,
      },
      {
        show: 'F',
        does: 'Measure again, keeping contacts changed by hand',
        only: 'review',
        match: letter('f'),
        run: refit,
      },
      {
        show: 'Shift+F',
        does: 'Measure again and discard changes by hand',
        only: 'review',
        match: letter('f', true),
        run: refitFromScratch,
      },
      {
        show: '-',
        does: 'Every number of this electrode down by one',
        only: 'review',
        match: symbol('-'),
        run: () => void shiftNumbers(-1),
      },
      {
        show: '=',
        does: 'Every number of this electrode up by one',
        only: 'review',
        match: symbol('='),
        run: () => void shiftNumbers(1),
      },
    ],
    mouse: [
      { show: 'Drag a tick', does: 'Move that contact' },
      { show: 'Alt-drag a strip', does: 'Slide the whole electrode' },
      { show: 'Double-click a strip', does: 'Add a contact there' },
      { show: 'Wheel on a strip', does: 'Zoom along the electrode' },
    ],
  },
  {
    title: '7. Type where the contacts are',
    keys: [
      {
        show: 'T',
        does: 'Type where the selected contact is; Enter goes on to the next contact',
        match: letter('t'),
        run: startLocating,
      },
    ],
    mouse: [],
  },
  {
    title: '8. Share the case',
    keys: [],
    mouse: [
      { show: 'Click the name of the case', does: 'Export viewer... writes one HTML file for any browser' },
    ],
  },
  {
    title: 'At any time',
    keys: [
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
      { show: 'Esc', does: 'Stop adding, realigning or aligning, or close a sheet', always: true, match: symbol('Escape'), run: leave },
      {
        show: '?',
        does: 'Show these keys',
        always: true,
        match: symbol('?'),
        run: () => setState({ sheet: 'keys' }),
      },
    ],
    mouse: [],
  },
]

const KEYS = SECTIONS.flatMap(({ keys }) => keys)

export const HELP: HelpSection[] = SECTIONS.map(({ title, note, keys, mouse }) => ({
  title,
  note,
  rows: [...keys, ...mouse],
}))

function isTyping(event: KeyboardEvent): boolean {
  return event.target instanceof HTMLInputElement
}

/** The browser closes an open menu itself, unless the key is handled here. */
function isClosingMenu(event: KeyboardEvent): boolean {
  return event.key === 'Escape' && document.querySelector(':popover-open') !== null
}

export function handleKey(event: KeyboardEvent): void {
  runKey(KEYS, event)
}

export function runKey(keys: Key[], event: KeyboardEvent): void {
  if (isTyping(event) || isClosingMenu(event)) return
  const { case: opened, sheet, mode } = getState()
  const matching = keys.filter((key) => key.match(event) && (!key.only || key.only === mode))
  const key = matching.find((candidate) => candidate.only) ?? matching[0]
  if (!key) return
  if (!key.always && (!opened || sheet)) return
  event.preventDefault()
  key.run(event)
}
