import { readFileSync, writeFileSync } from 'node:fs'

/** The folder with the brain region models that the user chose, kept in a file. */
export class ModelsFolder {
  private readonly file: string

  constructor(file: string) {
    this.file = file
  }

  get(): string | null {
    try {
      return JSON.parse(readFileSync(this.file, 'utf8')) as string
    } catch {
      return null
    }
  }

  set(folder: string): void {
    writeFileSync(this.file, JSON.stringify(folder))
  }
}
