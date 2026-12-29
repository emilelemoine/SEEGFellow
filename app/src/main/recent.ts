import { readFileSync, writeFileSync } from 'node:fs'

const MAX_RECENT = 8

/** The case folders opened last, newest first, kept in a file. */
export class RecentCases {
  private readonly file: string

  constructor(file: string) {
    this.file = file
  }

  list(): string[] {
    try {
      return JSON.parse(readFileSync(this.file, 'utf8')) as string[]
    } catch {
      return []
    }
  }

  add(folder: string): void {
    this.write([folder, ...this.list().filter((other) => other !== folder)])
  }

  remove(folder: string): void {
    this.write(this.list().filter((other) => other !== folder))
  }

  private write(folders: string[]): void {
    writeFileSync(this.file, JSON.stringify(folders.slice(0, MAX_RECENT)))
  }
}
