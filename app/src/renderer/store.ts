/** The one store: what is open, selected, shown and running, and every action on it. */

import { useSyncExternalStore } from 'react'
import type {
  AddedElectrode,
  Anatomy,
  Block,
  Case,
  Contact,
  Electrode,
  ElectrodeList,
  EngineError,
  EngineEvent,
  HeadSurface,
  JobEvent,
  JobStarted,
  Matrix,
  Placement,
  PlanAndElectrodes,
  Point,
  Scan,
  Side,
  WideBlock,
} from '../shared/protocol'
import { shifted, turned } from './align'
import { readCaseFile } from './caseFiles'
import { placeText } from './electrodes'
import { fileName } from './files'
import type { Plane } from './planes'
import { distance } from './vector'

export type Sheet = 'new-case' | 'keys' | 'diagnostics'
export type View = Plane | 'four' | 'along' | '3d'
export type Mode = 'browse' | 'place' | 'align' | 'review'
/** Of an electrode, by the engine's names: its deepest contact and its outermost. */
export type End = 'target' | 'entry'
export type Labels = 'none' | 'electrodes' | 'contacts'

export interface Job {
  id: string
  name: string
  running: boolean
  fraction: number
  message: string
}

export interface ShownError {
  message: string
  retry: (() => void) | null
  offersImport?: boolean
  offersModels?: boolean
}

export interface NewCaseParams {
  folder: string
  name: string
  t1: string
  ct: string
  ros: string | null
}

/** The ends of an electrode that are being clicked. */
export interface Placing {
  /** The electrode that is realigned, or null for a new one. */
  id: string | null
  /** For the new one; empty to name it by the plan, or not at all. */
  name: string
  ends: Record<End, Point | null>
  /** The end that the next click puts down. */
  active: End
  /** Where it goes back to. */
  before: { mode: Mode; view: View }
}

export interface Exported {
  /** The day, as YYYY-MM-DD. */
  on: string
  /** The file of the head's surface, for a case without a brain. */
  head: string | null
}

export interface State {
  case: Case | null
  /** Set only in the page of an exported case, where there is no engine. */
  exported: Exported | null
  view: View
  /** Of the slice beside an electrode seen along its path. */
  slicePlane: Plane
  shownScan: string
  overlayScan: string | null
  overlayOpacity: number
  crosshair: Point | null
  /** What the view was last asked to centre on; a new array each time. */
  centre: Point | null
  /** How often the views were asked to show the whole head again. */
  fits: number
  electrodeId: string | null
  contactNumber: number | null
  /** The electrode whose name is being typed. */
  renaming: string | null
  /** Whether the location of the selected contact is being typed. */
  locating: boolean
  hidden: ReadonlySet<string>
  mode: Mode
  /** Where leaving review mode goes back to. */
  viewBeforeReview: View
  /** Set only in place mode. */
  placing: Placing | null
  /** The scan that align mode moves. */
  alignScan: string | null
  /** A move on the screen that the engine has not been told of yet. */
  unsentMove: { scanId: string; matrix: Matrix } | null
  showMarks: boolean
  labels: Labels
  /** Of the contacts in 3D; 1 is the usual size. */
  pointScale: number
  /** Of the labels in 3D, in pixels. */
  textSize: number
  brainOpacity: number
  jobs: Job[]
  error: ShownError | null
  sheet: Sheet | null
  /** The file the case was last exported to. */
  savedTo: string | null
  creating: boolean
  createError: EngineError | null
}

const CLICK_REACH_MM = 2
const SAME_PLACE_MM = 0.001
const ALIGN_OPACITY = 0.5
const KEYS_STILL_MS = 300
const NO_MODELS = 'no_models'

/** The view of a case that has just been opened. */
const FRESH_VIEW = {
  view: 'axial',
  slicePlane: 'axial',
  shownScan: 'ct',
  overlayScan: null,
  overlayOpacity: 0.5,
  crosshair: null,
  centre: null,
  fits: 0,
  electrodeId: null,
  contactNumber: null,
  renaming: null,
  locating: false,
  hidden: new Set<string>(),
  mode: 'browse',
  viewBeforeReview: 'axial',
  placing: null,
  alignScan: null,
  unsentMove: null,
  showMarks: true,
  savedTo: null,
} satisfies Partial<State>

/** Kept from case to case until the app is closed. */
const VIEW_SETTINGS = {
  labels: 'electrodes',
  pointScale: 1,
  textSize: 12,
  brainOpacity: 0.35,
} satisfies Partial<State>

let state: State = {
  case: null,
  exported: null,
  ...FRESH_VIEW,
  ...VIEW_SETTINGS,
  jobs: [],
  error: null,
  sheet: null,
  creating: false,
  createError: null,
}

const listeners = new Set<() => void>()

function subscribe(listener: () => void): () => void {
  listeners.add(listener)
  return () => listeners.delete(listener)
}

export function getState(): State {
  return state
}

export function setState(change: Partial<State>): void {
  state = { ...state, ...change }
  for (const listener of listeners) listener()
}

/** `select` must return a value that stays the same object while its part is unchanged. */
export function useStore<T>(select: (state: State) => T): T {
  return useSyncExternalStore(subscribe, () => select(state))
}

function showError({ code, message }: EngineError): void {
  const lacksModels = code === NO_MODELS
  setState({
    error: { message, retry: null, offersImport: lacksModels, offersModels: lacksModels },
  })
}

/** Sends a request; an error goes to the error bar and gives null. */
async function ask<T>(method: string, params?: unknown): Promise<T | null> {
  try {
    return await window.seeg.request<T>(method, params)
  } catch (error) {
    showError(error as EngineError)
    return null
  }
}

// Cases

function showCase(opened: Case, isNew = false): void {
  setState({ ...FRESH_VIEW, case: opened, sheet: null, error: null, createError: null })
  void queueFirstJobs(opened, isNew)
}

async function queueFirstJobs({ proposed }: Case, isNew: boolean): Promise<void> {
  if (!proposed) await findElectrodes()
  if (!isNew) return
  await alignAutomatically('t1')
  await findRegions()
}

export async function createCase(params: NewCaseParams): Promise<void> {
  setState({ creating: true, createError: null })
  retries.set('create', () => void createCase(params))
  try {
    await window.seeg.request<JobStarted>('case.create', params)
  } catch (error) {
    setState({ creating: false, createError: error as EngineError })
  }
}

export async function openCase(folder: string): Promise<void> {
  await sendMove()
  const opened = await ask<Case>('case.open', { folder })
  if (opened) showCase(opened)
}

export async function pickAndOpenCase(): Promise<void> {
  const folder = await window.seeg.pickFolder()
  if (folder) await openCase(folder)
}

export async function closeCase(): Promise<void> {
  await sendMove()
  if (await ask('case.close')) setState({ case: null, error: null })
}

/** Asks where, and writes the case there as a page to look at in a browser. */
export async function exportViewer(): Promise<void> {
  if (!state.case) return
  const path = await window.seeg.pickSavePath(`${state.case.name}.html`)
  if (path) await exportTo(path)
}

async function exportTo(path: string): Promise<void> {
  retries.set('export', () => void exportTo(path))
  setState({ savedTo: null })
  await sendMove()
  await ask<JobStarted>('case.export', { path })
}

// Scans

export function showScan(id: string): void {
  leaveAligning()
  const overlayScan = state.overlayScan === id ? null : state.overlayScan
  setState({ shownScan: id, overlayScan })
}

export function toggleOverlay(id: string): void {
  if (id === state.shownScan) return
  leaveAligning()
  setState({ overlayScan: state.overlayScan === id ? null : id })
}

/** Lays the CT over the T1, or over the other scan that is shown; again takes it off. */
export function toggleCtOverlay(): void {
  const isOn = state.overlayScan !== null
  leaveAligning()
  if (isOn) {
    setState({ overlayScan: null })
    return
  }
  const shownScan = state.shownScan === 'ct' ? 't1' : state.shownScan
  setState({ shownScan, overlayScan: 'ct' })
}

export function changeOverlayOpacity(step: number): void {
  setState({ overlayOpacity: Math.min(1, Math.max(0, state.overlayOpacity + step)) })
}

const NIFTI_ENDING = /\.nii(\.gz)?$/i

export async function addScan(path: string): Promise<void> {
  retries.set('add_scan', () => void addScan(path))
  const name = fileName(path).replace(NIFTI_ENDING, '')
  await ask<JobStarted>('scan.add', { path, name })
}

export async function removeScan(id: string): Promise<void> {
  if (state.alignScan === id) leaveAligning()
  await sendMove()
  if (!(await ask('scan.remove', { scan_id: id })) || !state.case) return
  setState({
    case: { ...state.case, scans: state.case.scans.filter((scan) => scan.id !== id) },
    shownScan: state.shownScan === id ? 'ct' : state.shownScan,
    overlayScan: state.overlayScan === id ? null : state.overlayScan,
  })
}

// Alignment

export function movingScan({ case: opened, alignScan }: State): Scan | undefined {
  return opened?.scans.find((scan) => scan.id === alignScan)
}

/** Shows the scan over the one it is aligned to, for the keys to move. */
export function startAligning(id: string): void {
  setState({
    mode: 'align',
    alignScan: id,
    shownScan: id === 't1' ? 'ct' : 't1',
    overlayScan: id,
    overlayOpacity: ALIGN_OPACITY,
    view: isPlane(state.view) ? state.view : 'axial',
    placing: null,
  })
}

/** Back to the plain scan under it. The scan stays where it was put. */
export function leaveAligning(): void {
  if (state.mode === 'align') setState({ mode: 'browse', alignScan: null, overlayScan: null })
}

export function toggleAligningT1(): void {
  if (state.mode === 'align' && state.alignScan === 't1') leaveAligning()
  else startAligning('t1')
}

export function flickMovingScan(): void {
  setState({ overlayScan: state.overlayScan ? null : state.alignScan })
}

export function shiftScan(rightMm: number, upMm: number): void {
  moveScan((matrix, plane) => shifted(matrix, plane, rightMm, upMm))
}

export function turnScan(degrees: number): void {
  const { crosshair } = state
  if (crosshair) moveScan((matrix, plane) => turned(matrix, plane, crosshair, degrees))
}

let moveTimer: ReturnType<typeof setTimeout> | undefined

function moveScan(change: (matrix: Matrix, plane: Plane) => Matrix): void {
  const scan = movingScan(state)
  if (!scan || !isPlane(state.view)) return
  if (state.unsentMove && state.unsentMove.scanId !== scan.id) void sendMove()
  const from = state.unsentMove?.scanId === scan.id ? state.unsentMove.matrix : scan.to_ct
  setState({ unsentMove: { scanId: scan.id, matrix: change(from, state.view) } })
  clearTimeout(moveTimer)
  moveTimer = setTimeout(() => void sendMove(), KEYS_STILL_MS)
}

/** Tells the engine where the keys have put the scan. */
async function sendMove(): Promise<void> {
  clearTimeout(moveTimer)
  const move = state.unsentMove
  if (!move) return
  const { scanId: scan_id, matrix: to_ct } = move
  const placed = await ask<Placement>('scan.set_matrix', { scan_id, to_ct })
  if (placed) takePlacement(placed)
  if (state.unsentMove === move) setState({ unsentMove: null })
}

/** Starts from where the scan is, unless it has never been aligned. */
export async function alignAutomatically(id: string): Promise<void> {
  retries.set('align', () => void alignAutomatically(id))
  await sendMove()
  const scan = state.case?.scans.find((candidate) => candidate.id === id)
  if (!scan) return
  const from_current = scan.alignment !== 'identity'
  await ask<JobStarted>('scan.align', { scan_id: id, from_current })
}

export async function acceptAlignment(): Promise<void> {
  const id = state.alignScan
  const scan = movingScan(state)
  // A scan that was right from the start still has to be told from one never aligned.
  if (scan?.alignment === 'identity' && !state.unsentMove) {
    setState({ unsentMove: { scanId: scan.id, matrix: scan.to_ct } })
  }
  await sendMove()
  const accepted = await ask<Scan>('scan.accept_alignment', { scan_id: id })
  if (!accepted || !state.case) return
  setState({ case: { ...state.case, scans: withScan(accepted) } })
  if (state.alignScan === id) leaveAligning()
}

function takePlacement({ scans, electrodes }: Placement): void {
  setElectrodes(electrodes, state.contactNumber, scans)
}

function withScan(changed: Scan): Scan[] {
  return (state.case?.scans ?? []).map((scan) => (scan.id === changed.id ? changed : scan))
}

export function t1IsUnaligned({ case: opened }: State): boolean {
  return opened?.scans.some((scan) => scan.kind === 't1' && scan.alignment === 'identity') ?? false
}

/** Changes whenever the T1 moves, and with it all that was made from it. */
export function t1Place({ case: opened }: State): string {
  const t1 = opened?.scans.find((scan) => scan.kind === 't1')
  return t1 ? `${t1.alignment} ${t1.to_ct.join()}` : ''
}

// Electrodes

export function selectedElectrode({ case: opened, electrodeId }: State): Electrode | undefined {
  return opened?.electrodes.find((electrode) => electrode.id === electrodeId)
}

/** Selects an electrode with its deepest contact, and centres on it. */
export function selectElectrode(id: string): void {
  const electrode = state.case?.electrodes.find((candidate) => candidate.id === id)
  if (!electrode) return
  const [first] = electrode.contacts
  setState({
    electrodeId: id,
    contactNumber: first?.number ?? null,
    centre: [...(first?.position ?? electrode.target)],
  })
}

export function selectContact({ number, position }: Contact): void {
  setState({ contactNumber: number, centre: [...position] })
}

export function stepElectrode(step: 1 | -1): void {
  const electrodes = state.case?.electrodes ?? []
  const at = electrodes.findIndex((electrode) => electrode.id === state.electrodeId)
  const next = at === -1 ? electrodes[0] : electrodes[at + step]
  if (next) selectElectrode(next.id)
}

export function stepContact(step: 1 | -1): void {
  const contacts = selectedElectrode(state)?.contacts ?? []
  const at = contacts.findIndex((contact) => contact.number === state.contactNumber)
  const next = at === -1 ? contacts[0] : contacts[at + step]
  if (next) selectContact(next)
}

export function isPlane(view: View): view is Plane {
  return view === 'axial' || view === 'coronal' || view === 'sagittal'
}

/** Views in which a click is a place in the scan. */
export function showsSlices(view: View): boolean {
  return isPlane(view) || view === 'four'
}

/** Looking at another plane does not stop placing or aligning; in review it turns the slice. */
export function showView(view: View): void {
  if (state.mode === 'review' && isPlane(view)) {
    setState({ slicePlane: view })
    return
  }
  const staysPlacing = state.mode === 'place' && showsSlices(view)
  const staysAligning = state.mode === 'align' && isPlane(view)
  if (staysPlacing || staysAligning) {
    setState({ view })
    return
  }
  leaveAligning()
  setState({ view, mode: 'browse', placing: null })
}

/** Undoes zooming, moving and turning. The crosshair stays where it is. */
export function fitHead(): void {
  setState({ fits: state.fits + 1 })
}

/** In review, the whole head takes the place of the strips, or gives it back. */
export function showWholeHead(): void {
  if (state.mode === 'review') setState({ view: state.view === '3d' ? 'along' : '3d' })
  else showView('3d')
}

export function toggleReview(): void {
  if (state.mode === 'review') {
    setState({ mode: 'browse', view: state.viewBeforeReview })
    return
  }
  const isPlacingFromReview = state.placing?.before.mode === 'review'
  stopPlacing()
  if (isPlacingFromReview) return
  leaveAligning()
  setState({ mode: 'review', viewBeforeReview: state.view, view: 'along' })
  if (state.electrodeId) return
  const electrodes = state.case?.electrodes ?? []
  const first = electrodes.find((electrode) => !electrode.reviewed) ?? electrodes[0]
  if (first) selectElectrode(first.id)
}

/** Marks the selected electrode, or takes the mark off, and goes to the next one without it. */
export function reviewAndGoOn(): void {
  const electrode = selectedElectrode(state)
  if (!electrode) return
  void updateElectrode(electrode.id, { reviewed: !electrode.reviewed })
  const electrodes = state.case?.electrodes ?? []
  const at = electrodes.indexOf(electrode)
  const others = [...electrodes.slice(at + 1), ...electrodes.slice(0, at)]
  const next = others.find((other) => !other.reviewed)
  if (next) selectElectrode(next.id)
}

export async function pickAndImportPlan(): Promise<void> {
  const path = await window.seeg.pickPlan()
  if (!path) return
  const named = await ask<PlanAndElectrodes>('plan.import', { path })
  if (named) takePlanAndElectrodes(named)
}

function takePlanAndElectrodes({ plan, electrodes }: PlanAndElectrodes): void {
  if (state.case) setState({ case: { ...state.case, plan } })
  setElectrodes(electrodes)
}

/** Two clicks add an electrode: its deepest contact, then its outermost. */
export function startAdding(name = ''): void {
  startPlacing({ id: null, name, ends: { target: null, entry: null } })
}

/** The ends start where they are now. Nothing changes until the electrode is measured again. */
export function startRealigning(): void {
  const electrode = selectedElectrode(state)
  if (!electrode) return
  const { id, name, contacts } = electrode
  const target = contacts[0]?.position ?? electrode.target
  const entry = contacts.length > 1 ? contacts.at(-1)!.position : electrode.entry
  startPlacing({ id, name, ends: { target, entry } })
  chooseEnd('target')
}

function startPlacing(what: Pick<Placing, 'id' | 'name' | 'ends'>): void {
  leaveAligning()
  const before = state.placing?.before ?? { mode: state.mode, view: state.view }
  const view = showsSlices(state.view) ? state.view : 'four'
  setState({ mode: 'place', view, placing: { ...what, active: 'target', before } })
}

/** Back to review, or to the slices as they are now. */
export function stopPlacing(): void {
  if (!state.placing) return
  const { mode, view } = state.placing.before
  const staysInSlices = mode === 'browse' && showsSlices(view)
  setState({ mode, view: staysInSlices ? state.view : view, placing: null })
}

export function realignedElectrode({ case: opened, placing }: State): Electrode | undefined {
  return opened?.electrodes.find((electrode) => electrode.id === placing?.id)
}

/** The next click puts down this end; the slices go to where it is. */
export function chooseEnd(active: End): void {
  if (!state.placing) return
  const at = state.placing.ends[active]
  setState({ placing: { ...state.placing, active }, centre: at ? [...at] : state.centre })
}

export function chooseOtherEnd(): void {
  chooseEnd(state.placing?.active === 'target' ? 'entry' : 'target')
}

/** A click in a slice: an end of a new electrode, or the contact nearest to it. */
export function clickSlice(point: Point): void {
  if (state.placing) putEnd(state.placing, point)
  else selectNearest(point)
}

/** A new electrode is measured at its second end; one that is realigned waits to be told. */
function putEnd(placing: Placing, point: Point): void {
  const { id, active } = placing
  const ends = { ...placing.ends, [active]: point }
  const isMissing = (end: End) => ends[end] === null
  const next = (['target', 'entry'] as const).find(isMissing)
  setState({ placing: { ...placing, ends, active: next ?? active } })
  if (id === null && !next) void finishPlacing()
}

/** Measures the electrode between the ends that were clicked. */
export async function finishPlacing(): Promise<void> {
  const { placing } = state
  if (!placing?.ends.target || !placing.ends.entry) return
  const { id, name, ends } = placing
  stopPlacing()
  if (id === null) {
    const result = await ask<AddedElectrode>('electrode.add', { ...ends, name })
    if (result) showPlaced(result, result.added)
    return
  }
  const result = await ask<ElectrodeList>('electrode.realign', { id, ...ends })
  if (result) showPlaced(result, id)
}

function showPlaced({ electrodes }: ElectrodeList, id: string): void {
  setElectrodes(electrodes)
  selectElectrode(id)
}

/** The nearest contact in reach of the point, on an electrode that is not hidden. */
function contactNear({ case: opened, hidden }: State, point: Point) {
  const contacts = (opened?.electrodes ?? [])
    .filter((electrode) => !hidden.has(electrode.id))
    .flatMap(({ id, contacts }) =>
      contacts.map((contact) => ({ id, contact, mm: distance(contact.position, point) })),
    )
    .filter(({ mm }) => mm <= CLICK_REACH_MM)
  if (contacts.length === 0) return null
  return contacts.reduce((best, other) => (other.mm < best.mm ? other : best))
}

function selectNearest(point: Point): void {
  const nearest = state.showMarks ? contactNear(state, point) : null
  if (nearest) selectContactOf(nearest.id, nearest.contact)
}

export function placeAtCrosshair(current: State): string {
  const { crosshair } = current
  const nearest = crosshair && contactNear(current, crosshair)
  return nearest ? placeText(nearest.contact) : ''
}

export function selectContactOf(id: string, contact: Contact): void {
  setState({ electrodeId: id })
  selectContact(contact)
}

export function cycleLabels(): void {
  const next: Record<Labels, Labels> = {
    none: 'electrodes',
    electrodes: 'contacts',
    contacts: 'none',
  }
  setState({ labels: next[state.labels] })
}

export function toggleMarks(): void {
  setState({ showMarks: !state.showMarks })
}

export function areHidden({ hidden }: State, ids: string[]): boolean {
  return ids.every((id) => hidden.has(id))
}

/** Hides all of them, or shows all of them once none is left to hide. */
export function toggleHidden(ids: string[]): void {
  const hidden = new Set(state.hidden)
  const change = areHidden(state, ids) ? 'delete' : 'add'
  for (const id of ids) hidden[change](id)
  setState({ hidden })
}

export async function findElectrodes(): Promise<void> {
  retries.set('propose', () => void findElectrodes())
  await ask<JobStarted>('electrodes.propose')
}

export async function findRegions(): Promise<void> {
  retries.set('regions', () => void findRegions())
  await ask<JobStarted>('segmentation.run')
}

/** For a case that waits for its regions. */
export async function chooseModelsAndFindRegions(): Promise<void> {
  try {
    if (await window.seeg.chooseModels()) await findRegions()
  } catch (error) {
    showError(error as EngineError)
  }
}

export async function pickAndImportRegions(): Promise<void> {
  const path = await window.seeg.pickFile()
  if (path) await importRegions(path)
}

async function importRegions(path: string): Promise<void> {
  retries.set('import_regions', () => void importRegions(path))
  await ask<JobStarted>('segmentation.import', { path })
}

export type ElectrodeChange = Partial<
  Pick<Electrode, 'name' | 'count_hint' | 'spacing_hint_mm' | 'reviewed'>
>

export function updateElectrode(id: string, change: ElectrodeChange): Promise<void> {
  return editElectrode('electrode.update', { id, ...change })
}

/** Puts it at place `index` among the others of a side. */
export async function moveElectrode(id: string, side: Side, index: number): Promise<void> {
  const peers = (state.case?.electrodes ?? []).filter((electrode) => electrode.side === side)
  if (peers[index]?.id === id) return
  const moved = await ask<ElectrodeList>('electrode.move', { id, side, index })
  if (moved) setElectrodes(moved.electrodes)
}

export function startLocating(): void {
  if (state.contactNumber !== null) setState({ locating: true })
}

export function setLocation(id: string, number: number, location: string): Promise<void> {
  return editElectrode('contact.set_location', { id, number, location })
}

export function refitElectrode(id: string, keepManual: boolean): Promise<void> {
  return editElectrode('electrode.refit', { id, keep_manual: keepManual })
}

/** Puts contacts from end to end where the CT does not show them. */
export function spaceEvenly(id: string, count: number): Promise<void> {
  const first = ({ contacts }: Electrode) => contacts[0].number
  return afterRenumbering(() => editElectrode('electrode.space_evenly', { id, count }, first))
}

export function moveContact(id: string, number: number, position: Point): Promise<void> {
  return editElectrode('contact.move', { id, number, position })
}

export function slideElectrode(id: string, deltaMm: number): Promise<void> {
  return editElectrode('electrode.slide', { id, delta_mm: deltaMm })
}

/** The new contact is selected; the engine decides its number. */
export function addContact(id: string, position: Point): Promise<void> {
  const added = ({ contacts }: Electrode) =>
    contacts.find((contact) => distance(contact.position, position) < SAME_PLACE_MM)?.number ?? null
  return afterRenumbering(() => editElectrode('contact.add', { id, position }, added))
}

/** Nothing is selected afterwards, so a second Delete cannot take the contact that moved up. */
export function deleteSelectedContact(): Promise<void> {
  return afterRenumbering(async () => {
    const { electrodeId: id, contactNumber: number } = state
    if (!id || number === null) return
    await editElectrode('contact.delete', { id, number }, () => null)
  })
}

/** The same contact stays selected, under its new number. */
export function shiftNumbers(delta: 1 | -1): Promise<void> {
  return afterRenumbering(async () => {
    const { electrodeId: id, contactNumber: number } = state
    if (!id) return
    const shifted = () => (number === null ? null : number + delta)
    await editElectrode('electrode.shift_numbers', { id, delta }, shifted)
  })
}

/** The file of the head's surface, or null when the engine could not make it. */
export async function makeHeadSurface(): Promise<string | null> {
  if (state.exported) return state.exported.head
  const surface = await ask<HeadSurface>('head.surface')
  return surface?.head ?? null
}

export interface BlockData {
  block: Block
  ct: Int16Array
  wide: { block: WideBlock; t1: Int16Array; ct: Int16Array } | null
}

/** Null when it could not be read, or is no longer wanted: a newer block replaces its files. */
export async function loadBlock(
  id: string,
  isWanted: () => boolean,
): Promise<BlockData | null> {
  const block = await ask<Block>('electrode.block', { id })
  if (!block || !isWanted()) return null
  const read = async (file: string) => new Int16Array(await readCaseFile(file))
  try {
    const { wide } = block
    const ct = await read(block.ct)
    if (!wide) return { block, ct, wide: null }
    const [wideT1, wideCt] = await Promise.all([read(wide.t1), read(wide.ct)])
    return { block, ct, wide: { block: wide, t1: wideT1, ct: wideCt } }
  } catch {
    if (isWanted()) {
      setState({ error: { message: 'The view along the electrode could not be read.', retry: null } })
    }
    return null
  }
}

export async function deleteElectrode(id: string): Promise<void> {
  if (!(await ask('electrode.delete', { id }))) return
  setElectrodes((state.case?.electrodes ?? []).filter((electrode) => electrode.id !== id))
}

export async function undoOrRedo(method: 'undo' | 'redo'): Promise<void> {
  const result = await ask<PlanAndElectrodes>(method)
  if (result) takePlanAndElectrodes(result)
}

/** Every method that changes one electrode answers with it. */
async function editElectrode(
  method: string,
  params: object,
  contactNumber: (changed: Electrode) => number | null = () => state.contactNumber,
): Promise<void> {
  const changed = await ask<Electrode>(method, params)
  if (!changed) return
  const electrodes = (state.case?.electrodes ?? []).map((electrode) =>
    electrode.id === changed.id ? changed : electrode,
  )
  const isSelected = changed.id === state.electrodeId
  setElectrodes(electrodes, isSelected ? contactNumber(changed) : state.contactNumber)
}

let lastRenumbering: Promise<void> = Promise.resolve()

/** Contacts are known by number, so what acts on the selected one waits for new numbers. */
function afterRenumbering(edit: () => Promise<void>): Promise<void> {
  lastRenumbering = lastRenumbering.then(edit)
  return lastRenumbering
}

/** Keeps the selection where it still points at something. */
function setElectrodes(
  electrodes: Electrode[],
  contactNumber = state.contactNumber,
  scans = state.case?.scans ?? [],
): void {
  if (!state.case) return
  const selected = electrodes.find((electrode) => electrode.id === state.electrodeId)
  const isContactLeft = selected?.contacts.some((c) => c.number === contactNumber)
  setState({
    case: { ...state.case, electrodes, scans },
    electrodeId: selected?.id ?? null,
    contactNumber: isContactLeft ? contactNumber : null,
  })
}

// Jobs

/** What Retry does for a failed job, by job name. */
const retries = new Map<string, () => void>()

export function cancelJob(id: string): void {
  void ask('job.cancel', { job: id })
}

export function handleEvent(event: EngineEvent): void {
  if (event.event === 'stopped') {
    setState({
      jobs: [],
      creating: false,
      error: { message: 'The engine stopped. Reopen the app.', retry: null },
    })
    return
  }
  setState({ jobs: jobsAfter(state.jobs, event) })
  if (event.name === 'create') handleCreate(event)
  else if (event.state === 'failed') showJobError(event.name, event.error)
  else if (event.state === 'done') takeResult(event.name, event.result)
}

function takeResult(name: string, result: unknown): void {
  switch (name) {
    case 'propose':
      setElectrodes((result as ElectrodeList).electrodes)
      break
    case 'align': {
      const placed = result as Placement
      if (state.unsentMove?.scanId === placed.scan_id) setState({ unsentMove: null })
      takePlacement(placed)
      break
    }
    case 'add_scan':
      if (!state.case) return
      setState({ case: { ...state.case, scans: [...state.case.scans, result as Scan] } })
      break
    case 'export':
      setState({ savedTo: (result as { path: string }).path })
      break
    case 'regions':
    case 'import_regions':
    case 'surfaces': {
      const { segmentation, surfaces, electrodes } = result as Anatomy
      if (state.case) setState({ case: { ...state.case, segmentation, surfaces } })
      setElectrodes(electrodes)
    }
  }
}

function jobsAfter(jobs: Job[], event: JobEvent): Job[] {
  switch (event.state) {
    case 'queued':
      return [...jobs, { id: event.job, name: event.name, running: false, fraction: 0, message: '' }]
    case 'running': {
      const { fraction, message } = event
      return jobs.map((job) =>
        job.id === event.job ? { ...job, running: true, fraction, message } : job,
      )
    }
    default:
      return jobs.filter((job) => job.id !== event.job)
  }
}

function handleCreate(event: JobEvent): void {
  if (event.state === 'queued' || event.state === 'running') return
  setState({ creating: false })
  if (event.state === 'done') showCase(event.result as Case, true)
  if (event.state !== 'failed') return
  if (state.sheet === 'new-case') setState({ createError: event.error })
  else showJobError(event.name, event.error)
}

function showJobError(name: string, error: EngineError): void {
  const { message } = error
  const retry = retries.get(name) ?? null
  setState({ error: { message, retry, offersImport: name === 'regions' } })
}
