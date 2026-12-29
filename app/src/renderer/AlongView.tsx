import { type PointerEvent, useEffect, useMemo, useRef, useState, type WheelEvent } from 'react'
import type { Block, Contact, Electrode, Point } from '../shared/protocol'
import {
  type AlongLayout,
  contains,
  layOut,
  type Rect,
  type Size,
  type Strip,
  TICK_PX,
  type Zoom,
} from './alongLayout'
import {
  type BlockPoint,
  crossSection,
  type GreyWindow,
  type Plane2D,
  stripOf,
  toBlock,
  toGrey,
  toTint,
  toWorld,
} from './block'
import { startDrawing } from './marks'
import {
  addContact,
  ctPlace,
  type BlockData,
  loadBlock,
  moveContact,
  selectContact,
  selectedElectrode,
  slideElectrode,
  useStore,
} from './store'

type Drag =
  | { kind: 'contact'; number: number; strip: Strip; from: BlockPoint; to: BlockPoint }
  | { kind: 'slide'; deltaMm: number }
  | { kind: 'window'; from: GreyWindow }

const CT_WINDOW: GreyWindow = { low: 0, high: 3071 }
/** The engine scales the T1 to this range. */
const T1_WINDOW: GreyWindow = { low: 0, high: 4000 }
/** A colour, because grey metal does not show on white matter. */
const CT_OVER_T1_COLOR: Point = [255, 110, 40]
const CT_OVER_T1_OPACITY = 0.6
const WINDOW_HU_PER_PX = 5
const MIN_WINDOW_HU = 50
const ZOOM_PER_WHEEL_PX = 0.005
const DRAG_SLACK_PX = 2
const RIGHT_BUTTON = 2
const HIT_WIDTH_PX = 14

export function AlongView({ size }: { size: Size }) {
  const electrode = useStore(selectedElectrode)
  if (!electrode) {
    return (
      <div className="along-view">
        <p className="view-note quiet">Select an electrode in the list to see it along its path.</p>
      </div>
    )
  }
  return <AlongElectrode electrode={electrode} size={size} />
}

function AlongElectrode({ electrode, size }: { electrode: Electrode; size: Size }) {
  const loaded = useBlock(electrode)
  const showMarks = useStore((s) => s.showMarks && !s.hidden.has(electrode.id))
  const isReview = useStore((s) => s.mode === 'review')
  const canEdit = isReview && showMarks
  const selected = useStore((s) => s.contactNumber)
  const view = useRef<HTMLDivElement>(null)
  const canvas = useRef<HTMLCanvasElement>(null)
  const [zoom, setZoom] = useState<Zoom>({ factor: 1, startMm: -Infinity })
  const [ctWindow, setCtWindow] = useState(CT_WINDOW)
  const [drag, setDrag] = useState<Drag | null>(null)
  const pressed = useRef({ x: 0, y: 0 })
  const ctIsAt = useStore(ctPlace)
  useEffect(() => setDrag(null), [electrode.id, ctIsAt])

  const layout = useMemo(
    () => (loaded ? layOut(size, loaded.block, zoom) : null),
    [loaded, size, zoom],
  )
  const places = useMemo(() => {
    if (!loaded) return []
    return electrode.contacts.map((contact) => ({
      contact,
      at: toBlock(loaded.block.frames, contact.position),
    }))
  }, [loaded, electrode.contacts])
  const shown = places.map((place) => ({ ...place, at: afterDrag(place.contact, place.at, drag) }))
  const current = shown.find(({ contact }) => contact.number === selected)

  useDrawing(canvas, loaded, layout, ctWindow, current?.at.s)

  // Brings a contact selected elsewhere into a zoomed view.
  const selectedPlace = places.find(({ contact }) => contact.number === selected)?.at.s
  useEffect(() => {
    if (!layout || selectedPlace === undefined) return
    const { startMm, factor } = layout.zoom
    const isVisible = selectedPlace >= startMm && selectedPlace <= startMm + layout.visibleMm
    if (!isVisible) setZoom({ factor, startMm: selectedPlace - layout.visibleMm / 2 })
  }, [selectedPlace])

  if (!loaded || !layout) {
    return (
      <div className="along-view" ref={view}>
        <canvas ref={canvas} />
      </div>
    )
  }

  const { block } = loaded
  const pointer = (event: { clientX: number; clientY: number }) => {
    const box = view.current!.getBoundingClientRect()
    return { x: event.clientX - box.left, y: event.clientY - box.top }
  }

  const onPointerDown = (event: PointerEvent) => {
    const start = pointer(event)
    pressed.current = start
    view.current!.setPointerCapture(event.pointerId)
    if (event.button === RIGHT_BUTTON) {
      setDrag({ kind: 'window', from: ctWindow })
      return
    }
    if (event.button !== 0) return
    const strip = layout.strips.find((candidate) => contains(candidate, start.x, start.y))
    if (canEdit && event.altKey) {
      if (strip) setDrag({ kind: 'slide', deltaMm: 0 })
      return
    }
    const mark = (event.target as Element).closest<SVGGElement>('[data-contact]')
    const place = places.find(({ contact }) => contact.number === Number(mark?.dataset.contact))
    if (!mark || !place) return
    selectContact(place.contact)
    if (!canEdit) return
    setDrag({
      kind: 'contact',
      number: place.contact.number,
      strip: layout.strips.find(({ axis }) => axis === mark.dataset.axis)!,
      from: place.at,
      to: place.at,
    })
  }

  const onPointerMove = (event: PointerEvent) => {
    if (!drag) return
    const { x, y } = pointer(event)
    const start = pressed.current
    const alongMm = layout.sAt(x) - layout.sAt(start.x)
    if (drag.kind === 'window') {
      const width = drag.from.high - drag.from.low + (x - start.x) * WINDOW_HU_PER_PX
      const level = (drag.from.high + drag.from.low) / 2 + (y - start.y) * WINDOW_HU_PER_PX
      const half = Math.max(MIN_WINDOW_HU, width) / 2
      setCtWindow({ low: level - half, high: level + half })
      return
    }
    if (drag.kind === 'slide') {
      setDrag({ ...drag, deltaMm: alongMm })
      return
    }
    const { strip, from } = drag
    const isStill = Math.hypot(x - start.x, y - start.y) <= DRAG_SLACK_PX
    const acrossMm = layout.mmAt(strip, y) - layout.mmAt(strip, start.y)
    const to = isStill
      ? from
      : { ...from, s: from.s + alongMm, [strip.axis]: from[strip.axis] + acrossMm }
    setDrag({ ...drag, to: keepInside(to, block) })
  }

  // The marks stay where they were let go until the engine has answered.
  const onPointerUp = async () => {
    if (drag?.kind === 'contact' && drag.to !== drag.from) {
      await moveContact(electrode.id, drag.number, toWorld(block.frames, drag.to))
    }
    if (drag?.kind === 'slide' && drag.deltaMm !== 0) {
      await slideElectrode(electrode.id, drag.deltaMm)
    }
    setDrag(null)
  }

  const onDoubleClick = (event: React.MouseEvent) => {
    if (!canEdit || event.altKey) return
    const { x, y } = pointer(event)
    const strip = layout.strips.find((candidate) => contains(candidate, x, y))
    const isOnSelected = current && Math.abs(x - layout.xOf(current.at.s)) < HIT_WIDTH_PX / 2
    if (!strip || isOnSelected) return
    const point = { s: layout.sAt(x), u: 0, v: 0, [strip.axis]: layout.mmAt(strip, y) }
    void addContact(electrode.id, toWorld(block.frames, point))
  }

  const onWheel = (event: WheelEvent) => {
    const { startMm, factor } = layout.zoom
    if (Math.abs(event.deltaX) > Math.abs(event.deltaY)) {
      const pxPerMm = layout.strips[0].width / layout.visibleMm
      setZoom({ factor, startMm: startMm + event.deltaX / pxPerMm })
      return
    }
    const fixed = layout.sAt(pointer(event).x)
    const wanted = Math.max(1, factor * Math.exp(-event.deltaY * ZOOM_PER_WHEEL_PX))
    setZoom({ factor: wanted, startMm: fixed - ((fixed - startMm) * factor) / wanted })
  }

  return (
    <div
      className={isReview ? 'along-view review' : 'along-view'}
      ref={view}
      onPointerDown={onPointerDown}
      onPointerMove={onPointerMove}
      onPointerUp={() => void onPointerUp()}
      onPointerCancel={() => setDrag(null)}
      onDoubleClick={onDoubleClick}
      onContextMenu={(event) => event.preventDefault()}
      onWheel={onWheel}
    >
      <canvas ref={canvas} />
      <svg>
        <clipPath id="along-strips">
          <rect x={layout.strips[0].left - 1} width={layout.strips[0].width + 2} height="100%" />
        </clipPath>
        <g clipPath="url(#along-strips)">
          {showMarks &&
            layout.strips.map((strip) =>
              shown.map(({ contact, at }) => (
                <ContactMark
                  key={strip.axis + contact.number}
                  contact={contact}
                  isSelected={contact.number === selected}
                  strip={strip}
                  x={layout.xOf(at.s)}
                  y={layout.yOf(strip, at[strip.axis])}
                />
              )),
            )}
        </g>
        <SquareFrame rect={layout.ctSquare} name="CT across the path" />
        <SquareFrame rect={layout.t1Square} name={loaded.wide ? 'T1 and CT, wider' : 'T1: align the CT first'} />
        {showMarks && current && (
          <CrossMark rect={layout.ctSquare} at={current.at} halfMm={block.half_width_mm} />
        )}
      </svg>
    </div>
  )
}

interface ContactMarkProps {
  contact: Contact
  isSelected: boolean
  strip: Strip
  x: number
  y: number
}

/** A tick above and below the strip; the selected contact's are joined across it. */
function ContactMark({ contact, isSelected, strip, x, y }: ContactMarkProps) {
  const { axis, top, height } = strip
  const bottom = top + height
  const above = top - TICK_PX
  return (
    <g
      data-contact={contact.number}
      data-axis={axis}
      className={`mark ${contact.source}${isSelected ? ' selected' : ''}`}
      transform={`translate(${x} 0)`}
    >
      <rect className="hit" x={-HIT_WIDTH_PX / 2} y={above - 16} width={HIT_WIDTH_PX} height={TICK_PX + 16} />
      <rect className="hit" x={-HIT_WIDTH_PX / 2} y={bottom} width={HIT_WIDTH_PX} height={TICK_PX} />
      {[above, bottom].map((start) =>
        contact.source === 'manual' ? (
          <rect key={start} className="tick-mark" x={-2.5} y={start + 1} width={5} height={TICK_PX - 3} />
        ) : (
          <line key={start} className="tick-mark" y1={start} y2={start + TICK_PX - 2} />
        ),
      )}
      <text y={above - 4}>{contact.number}</text>
      {isSelected && (
        <>
          <rect className="hit" x={-HIT_WIDTH_PX / 2} y={top} width={HIT_WIDTH_PX} height={height} />
          <line className="across" y1={top} y2={bottom} />
          <line className="across" x1={-5} x2={5} y1={y} y2={y} />
        </>
      )}
    </g>
  )
}

function SquareFrame({ rect, name }: { rect: Rect; name: string }) {
  const { left, top, width, height } = rect
  return (
    <>
      <rect className="square-frame" x={left} y={top} width={width} height={height} />
      <text className="square-name" x={left} y={top + height + 16}>
        {name}
      </text>
    </>
  )
}

/** Four short lines around the contact, with its metal left open. */
function CrossMark({ rect, at, halfMm }: { rect: Rect; at: BlockPoint; halfMm: number }) {
  const { left, top, width, height } = rect
  const x = left + ((at.v + halfMm) / (2 * halfMm)) * width
  const y = top + ((at.u + halfMm) / (2 * halfMm)) * height
  const [near, far] = [width / 8, width / 5]
  const lines = [
    [-far, 0, -near, 0],
    [near, 0, far, 0],
    [0, -far, 0, -near],
    [0, near, 0, far],
  ]
  return (
    <g className="cross-mark" transform={`translate(${x} ${y})`}>
      {lines.map(([x1, y1, x2, y2]) => (
        <line key={`${x1} ${y1}`} x1={x1} y1={y1} x2={x2} y2={y2} />
      ))}
    </g>
  )
}

function afterDrag({ number }: Contact, at: BlockPoint, drag: Drag | null): BlockPoint {
  if (drag?.kind === 'slide') return { ...at, s: at.s + drag.deltaMm }
  if (drag?.kind === 'contact' && drag.number === number) return drag.to
  return at
}

function keepInside(point: BlockPoint, block: Block): BlockPoint {
  const { s0_mm, half_width_mm: half } = block
  const clamp = (value: number, low: number, high: number) => Math.min(high, Math.max(low, value))
  return {
    s: clamp(point.s, s0_mm, s0_mm + (block.shape[0] - 1) * block.mm_per_px),
    u: clamp(point.u, -half, half),
    v: clamp(point.v, -half, half),
  }
}

/** The block of this electrode, never of the one before; asked for again when it or the CT moves. */
function useBlock({ id, path }: Electrode): BlockData | null {
  const [loaded, setLoaded] = useState<{ id: string; data: BlockData } | null>(null)
  const pathKey = path.join()
  const place = useStore(ctPlace)
  useEffect(() => {
    let isCurrent = true
    void loadBlock(id, () => isCurrent).then((data) => {
      if (isCurrent && data) setLoaded({ id, data })
    })
    return () => {
      isCurrent = false
    }
  }, [id, pathKey, place])
  return loaded?.id === id ? loaded.data : null
}

function useDrawing(
  canvas: React.RefObject<HTMLCanvasElement | null>,
  loaded: BlockData | null,
  layout: AlongLayout | null,
  ctWindow: GreyWindow,
  selectedS: number | undefined,
): void {
  const strips = useMemo(
    () => loaded && [stripOf(loaded.ct, loaded.block, 'u'), stripOf(loaded.ct, loaded.block, 'v')],
    [loaded],
  )
  useEffect(() => {
    if (!loaded || !layout || !strips) return
    const context = startDrawing(canvas.current!)
    const { block, ct, wide } = loaded
    strips.forEach((plane, i) => {
      const { left, top, width, height } = layout.strips[i]
      const start = layout.xOf(block.s0_mm - block.mm_per_px / 2)
      const end = layout.xOf(block.s0_mm + (block.shape[0] - 0.5) * block.mm_per_px)
      context.save()
      context.beginPath()
      context.rect(left, top, width, height)
      context.clip()
      context.drawImage(picture(plane, ctWindow), start, top, end - start, height)
      context.restore()
    })
    if (selectedS === undefined) return
    const drawSquare = (image: OffscreenCanvas, { left, top, width, height }: Rect) =>
      context.drawImage(image, left, top, width, height)
    drawSquare(picture(crossSection(ct, block, selectedS), ctWindow), layout.ctSquare)
    if (!wide) return
    drawSquare(picture(crossSection(wide.t1, wide.block, selectedS), T1_WINDOW), layout.t1Square)
    const wideCt = crossSection(wide.ct, wide.block, selectedS)
    const tint = toTint(wideCt, CT_WINDOW, CT_OVER_T1_COLOR, CT_OVER_T1_OPACITY)
    drawSquare(toCanvas(wideCt, tint), layout.t1Square)
  }, [loaded, layout, strips, ctWindow, selectedS])
}

function picture(plane: Plane2D, grey: GreyWindow): OffscreenCanvas {
  return toCanvas(plane, toGrey(plane, grey))
}

function toCanvas(
  { width, height }: Plane2D,
  pixels: Uint8ClampedArray<ArrayBuffer>,
): OffscreenCanvas {
  const canvas = new OffscreenCanvas(width, height)
  canvas.getContext('2d')!.putImageData(new ImageData(pixels, width, height), 0, 0)
  return canvas
}
