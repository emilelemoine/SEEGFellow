import { useEffect, useRef, useState } from 'react'
import { AlongView } from './AlongView'
import { overviewRect, type Rect, type Size, sliceRect } from './alongLayout'
import { Overview } from './Overview'
import { SliceView } from './SliceView'
import { isPlane, useStore } from './store'

/** A slice, the whole head, or an electrode along its path with both beside it. */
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
  const whole: Rect | null = size && { left: 0, top: 0, ...size }
  return (
    <div className="views" ref={area}>
      {size && whole && (
        <>
          {isAlong && <AlongView size={size} />}
          <SliceView rect={isAlong ? sliceRect(size) : whole} isVisible={isAlong || isPlane(view)} />
          <Overview
            rect={isAlong ? overviewRect(size) : whole}
            isVisible={isAlong || view === '3d'}
          />
        </>
      )}
    </div>
  )
}
