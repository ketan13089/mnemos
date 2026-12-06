import { Clock, Star } from 'lucide-react';

function formatTime(seconds) {
  const m = Math.floor(seconds / 60);
  const s = Math.floor(seconds % 60);
  return `${m}:${String(s).padStart(2, '0')}`;
}

export default function SourceCard({ source, index }) {
  const start = source.start_time ?? 0;
  const end = source.end_time ?? 0;
  const score = source.score ?? 0;

  return (
    <div className="card card-hover" style={{ padding: 'var(--space-4) var(--space-5)' }}>
      <div className="flex items-center justify-between mb-4">
        <div className="flex items-center gap-3">
          <span className="badge badge-blue">Source #{index + 1}</span>
          <span className="flex items-center gap-2 mono text-xs">
            <Clock size={12} />
            {formatTime(start)} — {formatTime(end)}
          </span>
        </div>
        <div className="flex items-center gap-2">
          <Star size={12} />
          <span className="mono bold text-sm">{(score * 100).toFixed(0)}%</span>
        </div>
      </div>

      {source.text_preview && (
        <p className="text-sm" style={{ lineHeight: 1.6, color: 'var(--muted)' }}>
          {source.text_preview}
        </p>
      )}

      {source.source && (
        <span className="tag mt-2">{source.source}</span>
      )}
    </div>
  );
}
