import { contextBridge, ipcRenderer, type IpcRendererEvent } from 'electron'
import type { EngineError, EngineEvent } from '../shared/protocol'

type Reply = { result: unknown } | { error: EngineError }

contextBridge.exposeInMainWorld('seeg', {
  request: async (method: string, params?: unknown) => {
    const reply: Reply = await ipcRenderer.invoke('request', method, params)
    if ('error' in reply) throw reply.error
    return reply.result
  },
  onEvent: (listener: (event: EngineEvent) => void) => {
    const forward = (_: IpcRendererEvent, event: EngineEvent): void => listener(event)
    ipcRenderer.on('engine-event', forward)
    return () => ipcRenderer.off('engine-event', forward)
  },
})
