import { _electron, test as base, type Page } from '@playwright/test'
import { execFileSync } from 'node:child_process'
import { mkdtempSync, rmSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join, resolve } from 'node:path'

const APP = resolve(import.meta.dirname, '..')

/** The app with the demo case open. */
export const test = base.extend<{ page: Page }>({
  page: async ({}, use) => {
    const folder = mkdtempSync(join(tmpdir(), 'seegfellow-'))
    const demo = join(folder, 'demo')
    execFileSync('uv', ['run', '--frozen', 'python', 'scripts/make_demo_case.py', demo], {
      cwd: resolve(APP, '..'),
    })
    const app = await _electron.launch({
      args: [APP, `--user-data-dir=${join(folder, 'user-data')}`],
      env: { ...process.env, SEEGFELLOW_OPEN_CASE: demo } as Record<string, string>,
    })
    const page = await app.firstWindow()
    await page.getByRole('button', { name: 'Open case' }).click()
    await use(page)
    await app.close()
    rmSync(folder, { recursive: true })
  },
})
