/** Reads the scans and surfaces of the shown case. */

type Read = (file: string) => Promise<ArrayBuffer>

let read: Read = async (file) => {
  const response = await fetch(`case://case/${file}`)
  if (!response.ok) throw new Error(`${file}: ${response.status}`)
  return response.arrayBuffer()
}

/** `file` is a path in the case folder. */
export function readCaseFile(file: string): Promise<ArrayBuffer> {
  return read(file)
}

/** For a case that is not in a folder. Call before anything is shown. */
export function readCaseFilesWith(other: Read): void {
  read = other
}
