import { app, BrowserWindow, ipcMain } from 'electron'
import { join, resolve } from 'node:path'
import type { EngineError } from '../shared/protocol'
import { EngineClient } from './engine'

const WINDOW = { width: 1400, height: 900, minWidth: 1100, minHeight: 700 }

let engine: EngineClient

function startEngine(): EngineClient {
  if (app.isPackaged) {
    const folder = join(process.resourcesPath, 'engine')
    const models = join(process.resourcesPath, 'models')
    return new EngineClient(join(folder, 'seegfellow-engine'), ['--models', models], folder)
  }
  const repo = resolve(app.getAppPath(), '..')
  const uv = ['uv', 'run', '--frozen', 'python', '-m', 'seegfellow']
  const custom = process.env.SEEGFELLOW_ENGINE_CMD?.split(' ')
  const [program, ...args] = custom ?? [...uv, '--models', join(repo, 'models')]
  return new EngineClient(program, args, repo)
}

function createWindow(): void {
  const window = new BrowserWindow({
    ...WINDOW,
    backgroundColor: '#000000',
    webPreferences: {
      preload: join(import.meta.dirname, '../preload/index.cjs'),
      contextIsolation: true,
      nodeIntegration: false,
      sandbox: true,
    },
  })
  const devServer = process.env.ELECTRON_RENDERER_URL
  if (devServer) void window.loadURL(devServer)
  else void window.loadFile(join(import.meta.dirname, '../renderer/index.html'))
}

app.whenReady().then(() => {
  engine = startEngine()
  engine.onEvent((event) => {
    for (const window of BrowserWindow.getAllWindows()) {
      window.webContents.send('engine-event', event)
    }
  })
  // An error thrown through ipcMain loses its fields, so replies carry it as a value.
  ipcMain.handle('request', (_, method: string, params: unknown) =>
    engine.request(method, params).then(
      (result) => ({ result }),
      (error: EngineError) => ({ error }),
    ),
  )
  createWindow()
})

app.on('window-all-closed', () => app.quit())
app.on('quit', () => engine?.dispose())
