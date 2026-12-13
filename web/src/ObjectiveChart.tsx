export type SequencePoint = {
  x: number
  iteration: number
  kind: 'start' | 'attack' | 'defend'
  xt: number
}

export function alongIteration(index: number) {
  const iteration = Math.ceil((index + 1) / 2)
  return iteration + (index % 2) * 0.5
}

export function ObjectiveChart({ points }: { points: SequencePoint[] }) {
  const width = 760
  const height = 360
  const pad = { left: 56, right: 18, top: 16, bottom: 40 }
  const plotWidth = width - pad.left - pad.right
  const plotHeight = height - pad.top - pad.bottom
  if (points.length === 0) {
    return <p className="hint">Run a sequence to plot the objective.</p>
  }
  const xs = points.map((point) => point.x)
  const xMin = xs[0] - 0.35
  const xMax = xs[xs.length - 1] + 0.35
  let yMin = Math.min(...points.map((point) => point.xt))
  let yMax = Math.max(...points.map((point) => point.xt))
  const yPad = yMax === yMin ? Math.max(Math.abs(yMax) * 0.1, 0.05) : (yMax - yMin) * 0.12
  yMin -= yPad
  yMax += yPad
  if (points.every((point) => point.xt >= 0)) yMin = Math.max(0, yMin)
  const xOf = (value: number) => pad.left + ((value - xMin) / (xMax - xMin)) * plotWidth
  const yOf = (value: number) => pad.top + (1 - (value - yMin) / (yMax - yMin)) * plotHeight
  const yTicks = [0, 1, 2, 3, 4].map((step) => yMin + ((yMax - yMin) * step) / 4)
  const xTicks = [...new Set(points.map((point) => point.iteration))]
  const line = points.map((point, index) => `${xOf(xs[index])},${yOf(point.xt)}`).join(' ')

  return (
      <svg className="objective-chart" viewBox={`0 0 ${width} ${height}`} role="img" aria-label="Objective against iteration">
      <text x={16} y={height / 2} className="chart-axis" transform={`rotate(-90 16 ${height / 2})`}>
        Objective
      </text>
      <text x={pad.left + plotWidth / 2} y={height - 8} className="chart-axis" textAnchor="middle">
        Iteration
      </text>
      {yTicks.map((tick) => (
        <g key={tick}>
          <line x1={pad.left} x2={pad.left + plotWidth} y1={yOf(tick)} y2={yOf(tick)} className="chart-grid" />
          <text x={pad.left - 8} y={yOf(tick) + 4} className="chart-tick" textAnchor="end">
            {tick.toFixed(3)}
          </text>
        </g>
      ))}
      {xTicks.map((tick) => (
        <text key={tick} x={xOf(tick)} y={pad.top + plotHeight + 18} className="chart-tick" textAnchor="middle">
          {tick}
        </text>
      ))}
      <polyline points={line} fill="none" stroke="#d5e0d5" strokeWidth="1.6" />
      {points.map((point, index) => {
        const x = xOf(xs[index])
        const y = yOf(point.xt)
        if (point.kind === 'start') {
          return <circle key={index} cx={x} cy={y} r="5" fill="#121a16" stroke="#d5e0d5" strokeWidth="2" />
        }
        return point.kind === 'attack' ? (
          <circle key={index} cx={x} cy={y} r="5" fill="#f6c945" />
        ) : (
          <rect key={index} x={x - 4.5} y={y - 4.5} width="9" height="9" fill="#7eb6ff" />
        )
      })}
    </svg>
  )
}
