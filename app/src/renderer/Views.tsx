import { useEffect, useRef, useState } from 'react'
import { AlongView } from './AlongView'
import { overviewRect, type Rect, type Size, planeRect } from './alongLayout'
import { Overview } from './Overview'
import { SliceView } from './SliceView'
import { showsSlices, useStore } from './store'
import { headQuarter } from './tiles'

/** A slice, the whole head, three slices with the head, or an electrode along its path. */
export function Views() {
  const view = useStore((s) => s.view)
  const area = useRef<HTMLDivElement>(null)
  const [size, setSize] = useState<Size | null>(null)
  useEffect(() => {
    const observer = new ResizeObserver(([entry]) => {
      const { width, height } = entry.contentRect
      setSize({ width, height })
    })
    observer.observe(area.current!)
    return () => observer.disconnect()
  }, [])

  const isAlong = view === 'along'
  const isFour = view === 'four'
  const whole: Rect | null = size && { left: 0, top: 0, ...size }
  let headRect = whole
  if (size && isAlong) headRect = overviewRect(size)
  if (size && isFour) headRect = headQuarter(size)
  return (
    <div className="views" ref={area}>
      {size && whole && headRect && (
        <>
          {isAlong && <AlongView size={size} />}
          <SliceView
            rect={isAlong ? planeRect(size) : whole}
            isVisible={isAlong || showsSlices(view)}
          />
          <Overview rect={headRect} isVisible={isAlong || isFour || view === '3d'} />
          {isFour && <div className="four-lines" />}
        </>
      )}
    </div>
  )
}
