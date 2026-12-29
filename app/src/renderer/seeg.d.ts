import type { SeegApi } from '../shared/protocol'

declare global {
  interface Window {
    seeg: SeegApi
  }
}
