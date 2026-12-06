const SEGMENT_COLORS = [
  'var(--color-yellow)',
  'var(--color-green)',
  'var(--color-blue)',
  'var(--color-orange)',
  'var(--color-pink)',
];

function formatTime(seconds) {
  const m = Math.floor(seconds / 60);
  const s = Math.floor(seconds % 60);
  return `${m}:${String(s).padStart(2, '0')}`;
}

export default function Timeline({ chunks, duration, onChunkClick, activeChunkIndex }) {
  if (!chunks || chunks.length === 0) {
    return (
      <div className="timeline-bar" style={{ justifyContent: 'center', alignItems: 'center' }}>
        <span className="mono text-xs" style={{ color: '#888' }}>No chunks</span>
      </div>
    );
  }

  const totalDuration = duration || chunks[chunks.length - 1]?.end || 1;

  return (
    <div>
      <div className="timeline-bar">
        {chunks.map((chunk, i) => {
          const start = chunk.start ?? chunk.start_time ?? 0;
          const end = chunk.end ?? chunk.end_time ?? 0;
          const widthPct = Math.max(((end - start) / totalDuration) * 100, 2);
          const isActive = activeChunkIndex === i;

          return (
            <div
              key={i}
              className="timeline-segment"
              style={{
                width: `${widthPct}%`,
                background: isActive ? 'var(--color-black)' : SEGMENT_COLORS[i % SEGMENT_COLORS.length],
                color: isActive ? 'var(--color-white)' : 'var(--color-black)',
              }}
              onClick={() => onChunkClick?.(i)}
              title={`${formatTime(start)} — ${formatTime(end)}`}
            >
              {widthPct > 5 ? formatTime(start) : ''}
            </div>
          );
        })}
      </div>
      {/* Time labels */}
      <div className="flex justify-between mt-2">
        <span className="mono text-xs">0:00</span>
        <span className="mono text-xs">{formatTime(totalDuration)}</span>
      </div>
    </div>
  );
}
