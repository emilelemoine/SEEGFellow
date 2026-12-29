/** The one store: what is open, selected, shown and running, and every action on it. */

import { useSyncExternalStore } from 'react'
import type {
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
  Point,
} from '../shared/protocol'
import type { Plane } from './nv'
import { distance } from './vector'

export type Sheet = 'new-case' | 'keys'
export type View = Plane | 'along' | '3d'
export type Mode = 'browse' | 'add-electrode' | 'review'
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
}

export interface NewCaseParams {
  folder: string
  name: string
  t1: string
  ct: string
}

export interface State {
  case: Case | null
  view: View
  shownScan: string
  overlayScan: string | null
  overlayOpacity: number
  crosshair: Point | null
  /** What the view was last asked to centre on; a new array each time. */
  centre: Point | null
  electrodeId: string | null
  contactNumber: number | null
  /** The electrode whose name is being typed. */
  renaming: string | null
  hidden: ReadonlySet<string>
  mode: Mode
  /** Where leaving review mode goes back to. */
  viewBeforeReview: View
  /** The first of the two clicks that add an electrode. */
  newTarget: Point | null
  labels: Labels
  showMarks: boolean
  jobs: Job[]
  error: ShownError | null
  sheet: Sheet | null
  creating: boolean
  createError: EngineError | null
}

const CLICK_REACH_MM = 2
const SAME_PLACE_MM = 0.001

/** The view of a case that has just been opened. */
const FRESH_VIEW = {
  view: 'axial',
  shownScan: 'ct',
  overlayScan: null,
  overlayOpacity: 0.5,
  crosshair: null,
  centre: null,
  electrodeId: null,
  contactNumber: null,
  renaming: null,
  hidden: new Set<string>(),
  mode: 'browse',
  viewBeforeReview: 'axial',
  newTarget: null,
  labels: 'none',
  showMarks: true,
} satisfies Partial<State>

let state: State = {
  case: null,
  ...FRESH_VIEW,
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

/** Sends a request; an error goes to the error bar and gives null. */
async function ask<T>(method: string, params?: unknown): Promise<T | null> {
  try {
    return await window.seeg.request<T>(method, params)
  } catch (error) {
    setState({ error: { message: (error as EngineError).message, retry: null } })
    return null
  }
}

// Cases

function showCase(opened: Case): void {
  setState({ ...FRESH_VIEW, case: opened, sheet: null, error: null, createError: null })
  if (!opened.proposed) void findElectrodes()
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
  const opened = await ask<Case>('case.open', { folder })
  if (opened) showCase(opened)
}

export async function pickAndOpenCase(): Promise<void> {
  const folder = await window.seeg.pickFolder()
  if (folder) await openCase(folder)
}

export async function closeCase(): Promise<void> {
  if (await ask('case.close')) setState({ case: null, error: null })
}

// Scans

export function showScan(id: string): void {
  const overlayScan = state.overlayScan === id ? null : state.overlayScan
  setState({ shownScan: id, overlayScan })
}

export function toggleOverlay(id: string): void {
  if (id === state.shownScan) return
  setState({ overlayScan: state.overlayScan === id ? null : id })
}

export function changeOverlayOpacity(step: number): void {
  setState({ overlayOpacity: Math.min(1, Math.max(0, state.overlayOpacity + step)) })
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
  return view !== 'along' && view !== '3d'
}

/** Looking at another plane does not stop adding an electrode; it does end review. */
export function showView(view: View): void {
  const isStillAdding = state.mode === 'add-electrode' && isPlane(view)
  if (isStillAdding) setState({ view })
  else setState({ view, mode: 'browse', newTarget: null })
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
  setState({ mode: 'review', viewBeforeReview: state.view, view: 'along', newTarget: null })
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

export function startAdding(): void {
  const view = isPlane(state.view) ? state.view : 'axial'
  setState({ mode: 'add-electrode', newTarget: null, view })
}

export function stopAdding(): void {
  if (state.mode === 'add-electrode') setState({ mode: 'browse', newTarget: null })
}

/** A click in a slice: an end of a new electrode, or the contact nearest to it. */
export function clickSlice(point: Point): void {
  if (state.mode === 'add-electrode') void addEnd(point)
  else selectNearest(point)
}

async function addEnd(point: Point): Promise<void> {
  const target = state.newTarget
  if (!target) {
    setState({ newTarget: point })
    return
  }
  stopAdding()
  const added = await ask<Electrode>('electrode.add', { target, entry: point })
  if (!added || !state.case) return
  setElectrodes([...state.case.electrodes, added])
  selectElectrode(added.id)
}

function selectNearest(point: Point): void {
  const contacts = (state.case?.electrodes ?? [])
    .filter((electrode) => !state.hidden.has(electrode.id))
    .flatMap(({ id, contacts }) =>
      contacts.map((contact) => ({ id, contact, mm: distance(contact.position, point) })),
    )
    .filter(({ mm }) => mm <= CLICK_REACH_MM)
  if (contacts.length === 0 || !state.showMarks) return
  const nearest = contacts.reduce((best, other) => (other.mm < best.mm ? other : best))
  selectContactOf(nearest.id, nearest.contact)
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

export function toggleHidden(id: string): void {
  const hidden = new Set(state.hidden)
  if (!hidden.delete(id)) hidden.add(id)
  setState({ hidden })
}

export async function findElectrodes(): Promise<void> {
  retries.set('propose', () => void findElectrodes())
  await ask<JobStarted>('electrodes.propose')
}

export type ElectrodeChange = Partial<
  Pick<Electrode, 'name' | 'count_hint' | 'spacing_hint_mm' | 'reviewed'>
>

export function updateElectrode(id: string, change: ElectrodeChange): Promise<void> {
  return editElectrode('electrode.update', { id, ...change })
}

export function refitElectrode(id: string, keepManual: boolean): Promise<void> {
  return editElectrode('electrode.refit', { id, keep_manual: keepManual })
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
  const surface = await ask<HeadSurface>('head.surface')
  return surface?.head ?? null
}

export interface BlockData {
  block: Block
  ct: Int16Array
  t1: Int16Array | null
}

/** Null when it could not be read, or is no longer wanted: a newer block replaces its files. */
export async function loadBlock(
  id: string,
  isWanted: () => boolean,
): Promise<BlockData | null> {
  const block = await ask<Block>('electrode.block', { id })
  if (!block || !isWanted()) return null
  const read = async (file: string) => {
    const response = await fetch(`case://case/${file}`)
    return new Int16Array(await response.arrayBuffer())
  }
  try {
    const [ct, t1] = await Promise.all([read(block.ct), block.t1 ? read(block.t1) : null])
    return { block, ct, t1 }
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
  const result = await ask<ElectrodeList>(method)
  if (result) setElectrodes(result.electrodes)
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
function setElectrodes(electrodes: Electrode[], contactNumber = state.contactNumber): void {
  if (!state.case) return
  const selected = electrodes.find((electrode) => electrode.id === state.electrodeId)
  const isContactLeft = selected?.contacts.some((c) => c.number === contactNumber)
  setState({
    case: { ...state.case, electrodes },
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
  else if (event.state === 'done' && event.name === 'propose') {
    setElectrodes((event.result as ElectrodeList).electrodes)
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
  if (event.state === 'done') showCase(event.result as Case)
  if (event.state !== 'failed') return
  if (state.sheet === 'new-case') setState({ createError: event.error })
  else showJobError(event.name, event.error)
}

function showJobError(name: string, error: EngineError): void {
  setState({ error: { message: error.message, retry: retries.get(name) ?? null } })
}
