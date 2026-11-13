import { PITCH } from '@withqwerty/campos-stadia'

function clampCampos(value: number) {
  return Math.max(0, Math.min(100, value))
}

export function metresToCampos(
  xMetres: number,
  yMetres: number,
  pitch: { length: number; width: number },
) {
  const x = ((xMetres + pitch.length / 2) / pitch.length) * 100
  const y = ((yMetres + pitch.width / 2) / pitch.width) * 100
  return {
    x: clampCampos(x),
    y: clampCampos(y),
  }
}

export function clientToSvg(svg: SVGSVGElement, clientX: number, clientY: number) {
  const ctm = svg.getScreenCTM()
  if (!ctm) return null
  const point = svg.createSVGPoint()
  point.x = clientX
  point.y = clientY
  const mapped = point.matrixTransform(ctm.inverse())
  return { x: mapped.x, y: mapped.y }
}

/** Inverse of the right-facing pitch overlay: SVG user units back to pitch metres. */
export function svgToMetres(
  svgX: number,
  svgY: number,
  pitch: { length: number; width: number },
) {
  const camposX = clampCampos((svgX / PITCH.length) * 100)
  const camposY = clampCampos(100 - (svgY / PITCH.width) * 100)
  return {
    x: (camposX / 100) * pitch.length - pitch.length / 2,
    y: (camposY / 100) * pitch.width - pitch.width / 2,
  }
}
