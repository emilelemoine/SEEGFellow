export type Plane = 'axial' | 'coronal' | 'sagittal'

/** World axes shown to the right and up, and the one through the slice. */
export const AXES = {
  axial: { right: 0, up: 1, through: 2 },
  coronal: { right: 0, up: 2, through: 1 },
  sagittal: { right: 1, up: 2, through: 0 },
}
