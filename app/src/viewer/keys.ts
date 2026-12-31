/** The keys of the app that only look. */

import { digit, isPlain, type Key, letter, OVERLAY_STEP, pickScan, runKey, symbol } from '../renderer/keys'
import type { HelpSection } from '../renderer/KeyHelp'
import {
  changeOverlayOpacity,
  cycleLabels,
  fitHead,
  setState,
  showView,
  stepContact,
  stepElectrode,
  toggleMarks,
} from '../renderer/store'

const KEYS: Key[] = [
  { show: 'A', does: 'Axial slice', match: letter('a'), run: () => showView('axial') },
  { show: 'C', does: 'Coronal slice', match: letter('c'), run: () => showView('coronal') },
  { show: 'S', does: 'Sagittal slice', match: letter('s'), run: () => showView('sagittal') },
  { show: 'G', does: 'All three slices and 3D', match: letter('g'), run: () => showView('four') },
  { show: 'D', does: '3D', match: letter('d'), run: () => showView('3d') },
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
    show: 'Up, Down',
    does: 'Previous or next electrode',
    match: symbol('ArrowUp', 'ArrowDown'),
    run: ({ key }) => stepElectrode(key === 'ArrowUp' ? -1 : 1),
  },
  {
    show: 'Left, Right',
    does: 'Next contact, deeper or further out',
    match: symbol('ArrowLeft', 'ArrowRight'),
    run: ({ key }) => stepContact(key === 'ArrowLeft' ? -1 : 1),
  },
  {
    show: 'L',
    does: 'Labels: none, electrode names, every contact',
    match: letter('l'),
    run: cycleLabels,
  },
  { show: 'M', does: 'Hide or show contact marks', match: letter('m'), run: toggleMarks },
  {
    show: 'Esc',
    does: 'Close this list',
    always: true,
    match: symbol('Escape'),
    run: () => setState({ sheet: null }),
  },
  {
    show: '?',
    does: 'Show this list',
    match: symbol('?'),
    run: () => setState({ sheet: 'keys' }),
  },
]

const MOUSE = [
  { show: 'Wheel', does: 'Move through slices' },
  { show: 'Ctrl/Cmd+wheel', does: 'Zoom' },
  { show: 'Click', does: 'Move the crosshair, and select a contact within 2 mm' },
  { show: 'Right-drag', does: 'Change contrast' },
  { show: 'Shift+drag, middle-drag', does: 'Move the image' },
  { show: 'Drag in 3D', does: 'Turn the brain; the wheel zooms' },
  { show: 'Click in 3D', does: 'Select the contact there' },
]

export const HELP: HelpSection[] = [
  { title: 'Keys', rows: KEYS },
  { title: 'Mouse', rows: MOUSE },
]

export function handleKey(event: KeyboardEvent): void {
  runKey(KEYS, event)
}
