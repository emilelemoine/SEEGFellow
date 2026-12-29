/** The one store: what is open, selected, shown and running, and every action on it. */

import { useSyncExternalStore } from 'react'
import type { Case, EngineError, EngineEvent, JobEvent, JobStarted } from '../shared/protocol'

export type Sheet = 'new-case'

export interface Job {
  id: string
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

interface State {
  case: Case | null
  jobs: Job[]
  error: ShownError | null
  sheet: Sheet | null
  creating: boolean
  createError: EngineError | null
}

let state: State = {
  case: null,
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
  setState({ case: opened, sheet: null, error: null, createError: null })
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
}

function jobsAfter(jobs: Job[], event: JobEvent): Job[] {
  switch (event.state) {
    case 'queued':
      return [...jobs, { id: event.job, running: false, fraction: 0, message: '' }]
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
