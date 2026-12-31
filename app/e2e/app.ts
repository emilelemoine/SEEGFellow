import {
  _electron,
  type ElectronApplication,
  expect,
  test as base,
  type Page,
} from '@playwright/test'
import { execFileSync } from 'node:child_process'
import { cpSync, mkdtempSync, rmSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join, resolve } from 'node:path'

const APP = resolve(import.meta.dirname, '..')
/** The program of a packed app, to test that one and not the source. */
const PACKED_APP = process.env.SEEGFELLOW_APP
/** Windows stay off the screen, except on GitHub's computers or when asked for. */
export const IS_HIDDEN = !process.env.CI && !process.env.SEEGFELLOW_SHOW
/** Room for the first start of the packed app, which is slow on GitHub's Windows computers. */
const PREPARING_TIMEOUT_MS = 120_000
const FINDING_TIMEOUT_MS = 60_000
const LOADING_TIMEOUT_MS = 40_000

interface Fixtures {
  /** Whether the test gets a case just made, whose electrodes the app has still to find. */
  isFresh: boolean
  /** The folder of a demo case for this test alone. */
  demo: string
  app: ElectronApplication
  /** The app with the demo case open. */
  page: Page
}

interface WorkerFixtures {
  /** A folder with a demo case whose electrodes are found, for tests to copy. */
  prepared: string
}

export function launch(userData: string, env: Record<string, string>): Promise<ElectronApplication> {
  return _electron.launch({
    executablePath: PACKED_APP,
    args: [...(PACKED_APP ? [] : [APP]), `--user-data-dir=${userData}`],
    env: {
      ...(process.env as Record<string, string>),
      ...(IS_HIDDEN ? { SEEGFELLOW_HIDDEN: '1' } : {}),
      ...env,
    },
  })
}

const temporaryFolder = () => mkdtempSync(join(tmpdir(), 'seegfellow-'))

function makeDemo(folder: string): void {
  execFileSync('uv', ['run', '--frozen', 'python', 'scripts/make_demo_case.py', join(folder, 'demo')], {
    cwd: resolve(APP, '..'),
  })
}

async function openCase(app: ElectronApplication): Promise<Page> {
  const page = await app.firstWindow()
  await page.getByRole('button', { name: 'Open case' }).click()
  return page
}

/** A prepared case lists its electrodes before the slice takes clicks. */
async function scanIsDrawn(page: Page): Promise<void> {
  await expect(page.locator('.slice-view')).toBeVisible({ timeout: LOADING_TIMEOUT_MS })
  await expect(page.getByText(/^Loading .+\.\.\.$/)).toHaveCount(0, { timeout: LOADING_TIMEOUT_MS })
}

export const test = base.extend<Fixtures, WorkerFixtures>({
  isFresh: [false, { option: true }],
  prepared: [
    async ({}, use) => {
      const folder = temporaryFolder()
      const userData = temporaryFolder()
      makeDemo(folder)
      const app = await launch(userData, { SEEGFELLOW_OPEN_CASE: join(folder, 'demo') })
      const page = await openCase(app)
      await expect(page.locator('.row')).toHaveCount(4, { timeout: FINDING_TIMEOUT_MS })
      await app.close()
      rmSync(userData, { recursive: true })
      await use(folder)
      rmSync(folder, { recursive: true })
    },
    { scope: 'worker', timeout: PREPARING_TIMEOUT_MS },
  ],
  demo: async ({ isFresh, prepared }, use) => {
    const folder = temporaryFolder()
    if (isFresh) makeDemo(folder)
    else cpSync(prepared, folder, { recursive: true })
    await use(join(folder, 'demo'))
    rmSync(folder, { recursive: true })
  },
  app: async ({ demo }, use) => {
    const app = await launch(join(demo, '..', 'user-data'), { SEEGFELLOW_OPEN_CASE: demo })
    await use(app)
    await app.close()
  },
  page: async ({ app, isFresh }, use) => {
    const page = await openCase(app)
    if (!isFresh) await scanIsDrawn(page)
    await use(page)
  },
})
