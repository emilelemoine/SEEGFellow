/** Types of the engine's protocol. No logic. */

export type Point = [number, number, number]
export type Matrix = number[][]

export interface Scan {
  id: string
  name: string
  kind: 't1' | 'ct' | 'other'
  file: string
  /** From the scan's own space to that of the CT, which never moves. */
  to_ct: Matrix
  alignment: 'identity' | 'auto' | 'manual'
  alignment_checked: boolean
}

export interface Contact {
  number: number
  position: Point
  source: 'measured' | 'estimated' | 'manual'
  /** Found by the app; empty without brain regions. */
  region: string
  /** Typed by the user. */
  location: string
}

export type Side = 'left' | 'right'

export type Flag =
  | 'gap'
  | 'merged'
  | 'uneven_spacing'
  | 'count_mismatch'
  | 'few_contacts'
  | 'evenly_spaced'
  | 'near_other'

export interface Electrode {
  id: string
  name: string
  origin: 'auto' | 'clicks'
  side: Side
  target: Point
  entry: Point
  path: Point[]
  contacts: Contact[]
  spacing_mm: number | null
  count_hint: number | null
  spacing_hint_mm: number | null
  flags: Flag[]
  reviewed: boolean
  number_offset: number
  touched: boolean
  /** In the robot's plan; empty when the plan does not hold it. */
  planned_name: string
}

export interface PlannedElectrode {
  name: string
  entry: Point
  target: Point
}

export interface Segmentation {
  file: string
  source: 'synthseg' | 'imported'
}

/** Files of the two brain surfaces, in the T1's own space. */
export interface Surfaces {
  lh: string
  rh: string
}

export interface Case {
  folder: string
  schema: number
  name: string
  scans: Scan[]
  electrodes: Electrode[]
  segmentation: Segmentation | null
  surfaces: Surfaces | null
  next_electrode: number
  next_scan: number
  proposed: boolean
  /** Of the robot; empty when none was read. */
  plan: PlannedElectrode[]
}

export interface Frame {
  s_mm: number
  p: Point
  u: Point
  v: Point
}

/** The T1 and the CT further out from the path, and coarser. */
export interface WideBlock {
  t1: string
  ct: string
  shape: [number, number, number]
  mm_per_px: number
  s0_mm: number
  half_width_mm: number
}

/** The CT resampled along an electrode; the files hold int16 values of `shape`, C order. */
export interface Block {
  ct: string
  /** Null until the CT and the T1 are aligned. */
  wide: WideBlock | null
  shape: [number, number, number]
  mm_per_px: number
  s0_mm: number
  half_width_mm: number
  frames: Frame[]
}

export interface HeadSurface {
  head: string
}

export interface EngineError {
  code: string
  message: string
  field?: string
}

export interface Ping {
  engine_version: string
  protocol: number
}

/** What the engine finds on this computer. */
export interface Diagnosis {
  engine_version: string
  python: string
  platform: string
  /** Each package's version, or "missing". */
  packages: Record<string, string>
  models_found: boolean
  temp_writable: boolean
}

export interface JobStarted {
  job: string
}

/** The left ones first, each side in the user's order. */
export interface ElectrodeList {
  electrodes: Electrode[]
}

/** What undo, redo and reading a plan give. */
export interface PlanAndElectrodes extends ElectrodeList {
  plan: PlannedElectrode[]
}

export interface AddedElectrode extends ElectrodeList {
  added: string
}

/** What the jobs that find, import or draw brain regions give. */
export interface Anatomy extends ElectrodeList {
  segmentation: Segmentation
  surfaces: Surfaces
}

/** The answer to a change of one scan's matrix. Scans aligned to the T1 move with it. */
export interface Placement extends ElectrodeList {
  scan_id: string
  scans: Scan[]
}

interface JobEventBase {
  event: 'job'
  job: string
  name: string
}

export type JobEvent = JobEventBase &
  (
    | { state: 'queued' }
    | { state: 'running'; fraction: number; message: string }
    | { state: 'done'; result: unknown }
    | { state: 'failed'; error: EngineError }
    | { state: 'cancelled' }
  )

/** Sent by the app itself when the engine process ends. */
export interface StoppedEvent {
  event: 'stopped'
}

export type EngineEvent = JobEvent | StoppedEvent

export interface SystemInfo {
  totalMemoryGb: number
  cpus: number
  os: string
}

/** What a new case needs, as found in a patient's folder. Null: not there, or not clear which. */
export interface PatientFiles {
  t1: string | null
  ct: string | null
  ros: string | null
}

/** What the page of an exported case holds. */
export interface ExportedCase extends Pick<Case, 'name' | 'scans' | 'electrodes' | 'surfaces'> {
  /** The day, as YYYY-MM-DD. */
  exported: string
  /** The head's surface, for a case without a brain. */
  head: string | null
}

/** What the preload script puts on `window.seeg`. */
/** What the main process answers to the window. */
export type Reply = { result: unknown } | { error: EngineError }

export interface SeegApi {
  request<T>(method: string, params?: unknown): Promise<T>
  onEvent(listener: (event: EngineEvent) => void): () => void
  pickFile(): Promise<string | null>
  pickFolder(): Promise<string | null>
  pickPlan(): Promise<string | null>
  /** Where to save an HTML file; `name` is the one offered. */
  pickSavePath(name: string): Promise<string | null>
  /** Rejects when the folder cannot be read. */
  findPatientFiles(folder: string): Promise<PatientFiles>
  recentCases(): Promise<string[]>
  /** Asks for the folder with the brain region models and keeps it. False when none was picked;
   * rejects with an `EngineError` when the models are not in it. */
  chooseModels(): Promise<boolean>
  systemInfo(): Promise<SystemInfo>
  /** The version of a newer app that lies beside the models folder. */
  newerVersion(): Promise<string | null>
  /** Shows the zip of that app in its folder. */
  showUpdate(): Promise<void>
}
