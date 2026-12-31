import type { SeegApi } from '../shared/protocol'

declare global {
  /** The day and the commit of this build, put in by electron.vite.config.ts. */
  const __BUILD__: string
  interface Window {
    seeg: SeegApi
  }
}
