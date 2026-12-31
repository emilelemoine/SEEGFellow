import { contextBridge, ipcRenderer, type IpcRendererEvent } from 'electron'
import type { EngineError, EngineEvent, SeegApi } from '../shared/protocol'

type Reply = { result: unknown } | { error: EngineError }

const api: SeegApi = {
  request: async <T,>(method: string, params?: unknown) => {
    const reply: Reply = await ipcRenderer.invoke('request', method, params)
    if ('error' in reply) throw reply.error
    return reply.result as T
  },
  onEvent: (listener: (event: EngineEvent) => void) => {
    const forward = (_: IpcRendererEvent, event: EngineEvent): void => listener(event)
    ipcRenderer.on('engine-event', forward)
    return () => ipcRenderer.off('engine-event', forward)
  },
  pickFile: () => ipcRenderer.invoke('pick-file'),
  pickFolder: () => ipcRenderer.invoke('pick-folder'),
  pickSavePath: (name: string) => ipcRenderer.invoke('pick-save-path', name),
  pickPlan: () => ipcRenderer.invoke('pick-plan'),
  findPatientFiles: (folder: string) => ipcRenderer.invoke('find-patient-files', folder),
  recentCases: () => ipcRenderer.invoke('recent-cases'),
  systemInfo: () => ipcRenderer.invoke('system-info'),
}

contextBridge.exposeInMainWorld('seeg', api)
