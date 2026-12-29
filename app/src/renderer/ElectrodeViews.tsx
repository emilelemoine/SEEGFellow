import { useEffect, useRef, useState } from 'react'
import { AlongView } from './AlongView'
import { overviewRect, type Size } from './alongLayout'
import { Overview } from './Overview'
import { isPlane, useStore } from './store'

/** The view along the electrode with the whole head beside it, or the head alone. */
export function ElectrodeViews() {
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

  const isOff = isPlane(view)
  return (
    <div className={isOff ? 'electrode-views off' : 'electrode-views'} ref={area}>
      {size && view === 'along' && <AlongView size={size} />}
      {size && (
        <Overview
          rect={view === '3d' ? { left: 0, top: 0, ...size } : overviewRect(size)}
          isVisible={!isOff}
        />
      )}
    </div>
  )
}
