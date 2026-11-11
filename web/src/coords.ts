export function metresToCampos(
  xMetres: number,
  yMetres: number,
  pitch: { length: number; width: number },
) {
  const x = ((xMetres + pitch.length / 2) / pitch.length) * 100
  const y = ((yMetres + pitch.width / 2) / pitch.width) * 100
  return {
    x: Math.max(0, Math.min(100, x)),
    y: Math.max(0, Math.min(100, y)),
  }
}
