import { app, BrowserWindow, dialog, ipcMain, Menu, type OpenDialogOptions } from 'electron'
import { existsSync } from 'node:fs'
import { join, resolve } from 'node:path'
import type { Case, EngineError, EngineEvent } from '../shared/protocol'
import { EngineClient } from './engine'
import { RecentCases } from './recent'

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

/** No View menu in the packaged app: reloading the page would lose the open case. */
function setMenu(): void {
  const menu = Menu.buildFromTemplate([
    ...(process.platform === 'darwin' ? [{ role: 'appMenu' as const }] : []),
    { role: 'editMenu' },
    ...(app.isPackaged ? [] : [{ role: 'viewMenu' as const }]),
    { role: 'windowMenu' },
  ])
  Menu.setApplicationMenu(menu)
}

async function pick(options: OpenDialogOptions): Promise<string | null> {
  const { filePaths } = await dialog.showOpenDialog(options)
  return filePaths[0] ?? null
}

/** Sends a request to the engine and notes which case it opened or could not find. */
async function request(method: string, params: unknown, recent: RecentCases): Promise<unknown> {
  if (method !== 'case.open') return engine.request(method, params)
  const { folder } = params as { folder: string }
  try {
    const opened = await engine.request<Case>(method, params)
    recent.add(opened.folder)
    return opened
  } catch (error) {
    if (!existsSync(folder)) recent.remove(folder)
    throw error
  }
}

app.whenReady().then(() => {
  const recent = new RecentCases(join(app.getPath('userData'), 'recent-cases.json'))
  engine = startEngine()
  engine.onEvent((event: EngineEvent) => {
    if (event.event === 'job' && event.name === 'create' && event.state === 'done') {
      recent.add((event.result as Case).folder)
    }
    for (const window of BrowserWindow.getAllWindows()) {
      window.webContents.send('engine-event', event)
    }
  })
  // An error thrown through ipcMain loses its fields, so replies carry it as a value.
  ipcMain.handle('request', (_, method: string, params: unknown) =>
    request(method, params, recent).then(
      (result) => ({ result }),
      (error: EngineError) => ({ error }),
    ),
  )
  ipcMain.handle('pick-file', () =>
    pick({ properties: ['openFile'], filters: [{ name: 'NIfTI', extensions: ['nii', 'gz'] }] }),
  )
  ipcMain.handle('pick-folder', () => pick({ properties: ['openDirectory', 'createDirectory'] }))
  ipcMain.handle('recent-cases', () => recent.list())
  setMenu()
  createWindow()
})

app.on('window-all-closed', () => app.quit())
app.on('quit', () => engine?.dispose())
