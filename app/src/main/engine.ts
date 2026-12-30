import { spawn, type ChildProcessWithoutNullStreams } from 'node:child_process'
import type { EngineError, EngineEvent } from '../shared/protocol'

const STOPPED: EngineError = {
  code: 'stopped',
  message: 'The engine stopped. Reopen the app.',
}

interface Pending {
  resolve(result: unknown): void
  reject(error: EngineError): void
}

type EngineMessage = { id: number | null; result?: unknown; error?: EngineError } | EngineEvent

/** Cuts a text stream into complete lines. */
export class LineDecoder {
  private rest = ''

  push(chunk: string): string[] {
    const lines = (this.rest + chunk).split('\n')
    this.rest = lines.pop() ?? ''
    return lines
  }
}

/** Starts the engine and matches its replies to requests. */
export class EngineClient {
  private readonly engine: ChildProcessWithoutNullStreams
  private readonly pending = new Map<number, Pending>()
  private readonly listeners = new Set<(event: EngineEvent) => void>()
  private nextId = 1
  private stopped = false

  constructor(command: string, args: string[], cwd: string) {
    this.engine = spawn(command, args, { cwd, windowsHide: true })
    const decoder = new LineDecoder()
    this.engine.stdout.setEncoding('utf8')
    this.engine.stdout.on('data', (chunk: string) => {
      // One task per line, so a reply reaches the window before an event that follows it.
      for (const line of decoder.push(chunk)) setImmediate(() => this.receive(line))
    })
    this.engine.stderr.pipe(process.stderr)
    this.engine.stdin.on('error', () => this.stop())
    this.engine.on('error', () => this.stop())
    this.engine.on('close', () => this.stop())
  }

  request<T>(method: string, params: unknown = {}): Promise<T> {
    if (this.stopped) return Promise.reject(STOPPED)
    const id = this.nextId++
    return new Promise<T>((resolve, reject) => {
      this.pending.set(id, { resolve: resolve as Pending['resolve'], reject })
      this.engine.stdin.write(JSON.stringify({ id, method, params }) + '\n')
    })
  }

  onEvent(listener: (event: EngineEvent) => void): () => void {
    this.listeners.add(listener)
    return () => this.listeners.delete(listener)
  }

  /** The engine ends its jobs and exits when its input closes. */
  dispose(): void {
    this.engine.stdin.end()
  }

  private receive(line: string): void {
    const message = JSON.parse(line) as EngineMessage
    if ('event' in message) {
      this.emit(message)
      return
    }
    if (message.id === null) return
    const pending = this.pending.get(message.id)
    this.pending.delete(message.id)
    if (message.error) pending?.reject(message.error)
    else pending?.resolve(message.result)
  }

  private stop(): void {
    if (this.stopped) return
    this.stopped = true
    for (const { reject } of this.pending.values()) reject(STOPPED)
    this.pending.clear()
    this.emit({ event: 'stopped' })
  }

  private emit(event: EngineEvent): void {
    for (const listener of this.listeners) listener(event)
  }
}
