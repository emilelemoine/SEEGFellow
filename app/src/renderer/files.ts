/** The last part of a path, on Mac or Windows. */
export function fileName(path: string): string {
  return path.split(/[\\/]/).pop() ?? path
}
