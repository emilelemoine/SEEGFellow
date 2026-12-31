import {
  app,
  BrowserWindow,
  dialog,
  ipcMain,
  Menu,
  net,
  protocol,
  shell,
  type OpenDialogOptions,
} from 'electron'
import { existsSync } from 'node:fs'
import { cpus, release, totalmem, type } from 'node:os'
import { isAbsolute, join, relative, resolve } from 'node:path'
import { pathToFileURL } from 'node:url'
import type { Case, EngineError, EngineEvent, Reply, SystemInfo } from '../shared/protocol'
import { EngineClient } from './engine'
import { findPatientFiles } from './patientFiles'
import { ModelsFolder } from './modelsFolder'
import { RecentCases } from './recent'
import { findUpdate, type Update } from './update'

const ENGINE_PROGRAM = process.platform === 'win32' ? 'seegfellow-engine.exe' : 'seegfellow-engine'
const VIEWER_PAGE = 'index.html'
const BYTES_PER_GB = 1024 ** 3
const WINDOW = { width: 1400, height: 900, minWidth: 1100, minHeight: 700 }

/** Tests only: the answer to every folder dialog. */
const TEST_CASE = process.env.SEEGFELLOW_OPEN_CASE
/** Tests only: no window on the screen and no icon in the Dock. */
const IS_HIDDEN = process.env.SEEGFELLOW_HIDDEN === '1'

let engine: EngineClient
let caseFolder: string | null = null

protocol.registerSchemesAsPrivileged([
  { scheme: 'case', privileges: { standard: true, supportFetchAPI: true, corsEnabled: true } },
])

/** Serves the files inside the open case folder, and nothing else. */
async function serveCaseFile(request: Request): Promise<Response> {
  if (!caseFolder) return new Response(null, { status: 404 })
  const path = decodeURIComponent(new URL(request.url).pathname).slice(1)
  const file = resolve(caseFolder, path)
  const inside = relative(caseFolder, file)
  if (!inside || inside.startsWith('..') || isAbsolute(inside)) {
    return new Response(null, { status: 403 })
  }
  const { body, status } = await net.fetch(pathToFileURL(file).toString())
  return new Response(body, { status, headers: { 'Access-Control-Allow-Origin': '*' } })
}

/** `chosenModels` is looked in before the app's own models. */
function startEngine(chosenModels: string | null): EngineClient {
  const chosen = chosenModels ? ['--models', chosenModels] : []
  if (app.isPackaged) {
    const folder = join(process.resourcesPath, 'engine')
    const models = join(process.resourcesPath, 'models')
    const viewer = join(process.resourcesPath, 'viewer', VIEWER_PAGE)
    const args = [...chosen, '--models', models, '--viewer', viewer]
    return new EngineClient(join(folder, ENGINE_PROGRAM), args, folder)
  }
  const repo = resolve(app.getAppPath(), '..')
  const uv = ['uv', 'run', '--frozen', 'python', '-m', 'seegfellow']
  const viewer = join(app.getAppPath(), 'out', 'viewer', VIEWER_PAGE)
  const custom = process.env.SEEGFELLOW_ENGINE_CMD?.split(' ')
  const own = custom ? [] : ['--models', join(repo, 'models'), '--viewer', viewer]
  const [program, ...args] = [...(custom ?? uv), ...chosen, ...own]
  return new EngineClient(program, args, repo)
}

function createWindow(): void {
  const window = new BrowserWindow({
    ...WINDOW,
    show: !IS_HIDDEN,
    backgroundColor: '#000000',
    webPreferences: {
      backgroundThrottling: !IS_HIDDEN,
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

async function pickSavePath(name: string): Promise<string | null> {
  const filters = [{ name: 'Web page', extensions: ['html'] }]
  const { filePath } = await dialog.showSaveDialog({ defaultPath: name, filters })
  return filePath || null
}

function systemInfo(): SystemInfo {
  return {
    totalMemoryGb: Math.round(totalmem() / BYTES_PER_GB),
    cpus: cpus().length,
    os: `${type()} ${release()} ${process.arch}`,
  }
}

function opens(opened: Case, recent: RecentCases): void {
  caseFolder = opened.folder
  recent.add(opened.folder)
}

/** Sends a request to the engine and notes which case it opened or could not find. */
async function request(method: string, params: unknown, recent: RecentCases): Promise<unknown> {
  if (method === 'case.close') caseFolder = null
  if (method !== 'case.open') return engine.request(method, params)
  const { folder } = params as { folder: string }
  try {
    const opened = await engine.request<Case>(method, params)
    opens(opened, recent)
    return opened
  } catch (error) {
    if (!existsSync(folder)) recent.remove(folder)
    throw error
  }
}

/** Asks for the folder and keeps it for the next starts. False when none was picked. */
async function chooseModels(kept: ModelsFolder): Promise<boolean> {
  const folder = await pick({ properties: ['openDirectory'] })
  if (!folder) return false
  await engine.request('models.use', { folder })
  kept.set(folder)
  return true
}

async function updateBeside(kept: ModelsFolder): Promise<Update | null> {
  const models = kept.get()
  return models ? findUpdate(models, app.getVersion()) : null
}

/** Shows the zip in Explorer or the Finder. */
async function showUpdate(kept: ModelsFolder): Promise<void> {
  const update = await updateBeside(kept)
  if (update) shell.showItemInFolder(update.file)
}

/** An error thrown through ipcMain loses its fields, so replies carry it as a value. */
function asReply(answer: Promise<unknown>): Promise<Reply> {
  return answer.then(
    (result) => ({ result }),
    (error: EngineError) => ({ error }),
  )
}

if (IS_HIDDEN && process.platform === 'darwin') app.setActivationPolicy('accessory')

app.whenReady().then(() => {
  const recent = new RecentCases(join(app.getPath('userData'), 'recent-cases.json'))
  const modelsFolder = new ModelsFolder(join(app.getPath('userData'), 'models-folder.json'))
  protocol.handle('case', serveCaseFile)
  engine = startEngine(modelsFolder.get())
  engine.onEvent((event: EngineEvent) => {
    if (event.event === 'job' && event.name === 'create' && event.state === 'done') {
      opens(event.result as Case, recent)
    }
    for (const window of BrowserWindow.getAllWindows()) {
      window.webContents.send('engine-event', event)
    }
  })
  ipcMain.handle('request', (_, method: string, params: unknown) =>
    asReply(request(method, params, recent)),
  )
  ipcMain.handle('choose-models', () => asReply(chooseModels(modelsFolder)))
  ipcMain.handle('pick-file', () =>
    pick({ properties: ['openFile'], filters: [{ name: 'NIfTI', extensions: ['nii', 'gz'] }] }),
  )
  ipcMain.handle(
    'pick-folder',
    () => TEST_CASE ?? pick({ properties: ['openDirectory', 'createDirectory'] }),
  )
  ipcMain.handle('pick-plan', () =>
    pick({ properties: ['openFile'], filters: [{ name: 'ROSA robot plan', extensions: ['ros'] }] }),
  )
  ipcMain.handle('pick-save-path', (_, name: string) => pickSavePath(name))
  ipcMain.handle('find-patient-files', (_, folder: string) => findPatientFiles(folder))
  ipcMain.handle('recent-cases', () => recent.list())
  ipcMain.handle('system-info', systemInfo)
  ipcMain.handle('newer-version', async () => (await updateBeside(modelsFolder))?.version ?? null)
  ipcMain.handle('show-update', () => showUpdate(modelsFolder))
  setMenu()
  createWindow()
})

app.on('window-all-closed', () => app.quit())
app.on('quit', () => engine?.dispose())
