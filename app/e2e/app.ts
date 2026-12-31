import { _electron, type ElectronApplication, test as base, type Page } from '@playwright/test'
import { execFileSync } from 'node:child_process'
import { mkdtempSync, rmSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join, resolve } from 'node:path'

const APP = resolve(import.meta.dirname, '..')
/** The program of a packed app, to test that one and not the source. */
export const PACKED_APP = process.env.SEEGFELLOW_APP

interface Fixtures {
  /** The folder of a demo case made for this test. */
  demo: string
  app: ElectronApplication
  /** The app with the demo case open. */
  page: Page
}

export const test = base.extend<Fixtures>({
  demo: async ({}, use) => {
    const folder = mkdtempSync(join(tmpdir(), 'seegfellow-'))
    const demo = join(folder, 'demo')
    execFileSync('uv', ['run', '--frozen', 'python', 'scripts/make_demo_case.py', demo], {
      cwd: resolve(APP, '..'),
    })
    await use(demo)
    rmSync(folder, { recursive: true })
  },
  app: async ({ demo }, use) => {
    const app = await _electron.launch({
      executablePath: PACKED_APP,
      args: [...(PACKED_APP ? [] : [APP]), `--user-data-dir=${join(demo, '..', 'user-data')}`],
      env: { ...process.env, SEEGFELLOW_OPEN_CASE: demo } as Record<string, string>,
    })
    await use(app)
    await app.close()
  },
  page: async ({ app }, use) => {
    const page = await app.firstWindow()
    await page.getByRole('button', { name: 'Open case' }).click()
    await use(page)
  },
})
