import { contextBridge, ipcRenderer, type IpcRendererEvent } from 'electron'
import type { EngineEvent, Reply, SeegApi } from '../shared/protocol'

async function invoke<T>(channel: string, ...args: unknown[]): Promise<T> {
  const reply: Reply = await ipcRenderer.invoke(channel, ...args)
  if ('error' in reply) throw reply.error
  return reply.result as T
}

const api: SeegApi = {
  request: <T,>(method: string, params?: unknown) => invoke<T>('request', method, params),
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
  chooseModels: () => invoke('choose-models'),
  systemInfo: () => ipcRenderer.invoke('system-info'),
  newerVersion: () => ipcRenderer.invoke('newer-version'),
  showUpdate: () => ipcRenderer.invoke('show-update'),
}

contextBridge.exposeInMainWorld('seeg', api)
