import { readdir } from 'node:fs/promises'
import { dirname, join } from 'node:path'

/** Beside the models folder, on the drive that everyone shares. */
const UPDATE_FOLDER = 'Current version'
/** The names that electron-builder gives. */
const ZIP_NAMES: Partial<Record<NodeJS.Platform, RegExp>> = {
  win32: /^SEEGFellow-(\d+\.\d+\.\d+)-win\.zip$/i,
  darwin: /^SEEGFellow-(\d+\.\d+\.\d+)-arm64-mac\.zip$/i,
}

export interface Update {
  version: string
  file: string
}

/** The newest app on the drive, when it is newer than `version`. */
export async function findUpdate(
  modelsFolder: string,
  version: string,
  platform: NodeJS.Platform = process.platform,
): Promise<Update | null> {
  const zipName = ZIP_NAMES[platform]
  if (!zipName) return null
  const updates: Update[] = []
  for (const folder of placesFor(modelsFolder)) {
    for (const name of await namesIn(folder)) {
      const found = zipName.exec(name)?.[1]
      if (found && isNewer(found, version)) updates.push({ version: found, file: join(folder, name) })
    }
  }
  return updates.reduce<Update | null>(
    (best, update) => (best && !isNewer(update.version, best.version) ? best : update),
    null,
  )
}

/** Windows may extract the models into one more folder of the same name. */
function placesFor(modelsFolder: string): string[] {
  const parent = dirname(modelsFolder)
  return [...new Set([parent, dirname(parent)])].map((folder) => join(folder, UPDATE_FOLDER))
}

/** Nothing when the folder is not there, or its drive is away. */
async function namesIn(folder: string): Promise<string[]> {
  try {
    return await readdir(folder)
  } catch {
    return []
  }
}

function isNewer(version: string, other: string): boolean {
  const [a, b] = [version, other].map((text) => text.split('.').map(Number))
  const at = a.findIndex((part, i) => part !== b[i])
  return at >= 0 && a[at] > b[at]
}
