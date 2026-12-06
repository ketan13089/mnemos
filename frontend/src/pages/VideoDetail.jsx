import { useState, useEffect } from 'react';
import { useParams, Link } from 'react-router-dom';
import { apiFetch } from '../config/apiClient';
import { ENDPOINTS } from '../config/endpoints';
import Timeline from '../components/Timeline';
import ChunkCard from '../components/ChunkCard';
import { ArrowLeft, Film, Clock, Layers, FileText, Eye } from 'lucide-react';

function formatDuration(seconds) {
  if (!seconds) return '—';
  const m = Math.floor(seconds / 60);
  const s = Math.floor(seconds % 60);
  return `${m}m ${s}s`;
}

export default function VideoDetail() {
  const { id } = useParams();
  const [timeline, setTimeline] = useState(null);
  const [chunks, setChunks] = useState([]);
  const [status, setStatus] = useState(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState(null);
  const [activeChunkIndex, setActiveChunkIndex] = useState(null);

  useEffect(() => {
    async function fetchData() {
      try {
        const [tl, ch, st] = await Promise.allSettled([
          apiFetch(ENDPOINTS.timeline(id)),
          apiFetch(ENDPOINTS.chunks(id)),
          apiFetch(ENDPOINTS.ingestStatus(id)),
        ]);
        if (tl.status === 'fulfilled') setTimeline(tl.value);
        if (ch.status === 'fulfilled') setChunks(ch.value);
        if (st.status === 'fulfilled') setStatus(st.value);
      } catch (err) {
        setError(err.message);
      }
      setLoading(false);
    }
    fetchData();
  }, [id]);

  const handleChunkClick = (index) => {
    setActiveChunkIndex(activeChunkIndex === index ? null : index);
    // Scroll to the chunk card
    const el = document.getElementById(`chunk-${index}`);
    if (el) el.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
  };

  if (loading) {
    return (
      <div className="card flex items-center gap-3">
        <div className="loading-spinner" />
        <span className="mono text-sm">Loading video details...</span>
      </div>
    );
  }

  if (error) {
    return (
      <div className="card card-pink">
        <span className="mono bold">Error: </span>{error}
      </div>
    );
  }

  const videoName = timeline?.filename || status?.filename || 'Video';
  const duration = timeline?.duration || status?.duration_seconds;
  const totalChunks = timeline?.total_chunks || chunks.length;

  // Count unique objects
  const allObjects = new Set();
  chunks.forEach((c) => {
    const objs = c.objects;
    if (Array.isArray(objs)) objs.forEach((o) => allObjects.add(o));
    else if (typeof objs === 'string' && objs) objs.split(', ').forEach((o) => allObjects.add(o.trim()));
  });

  return (
    <div>
      {/* Back link */}
      <Link to="/" className="flex items-center gap-2 mono text-sm mb-6" style={{ color: '#666' }}>
        <ArrowLeft size={16} /> Back to dashboard
      </Link>

      {/* Header */}
      <div className="flex items-center justify-between mb-6" style={{ flexWrap: 'wrap', gap: 16 }}>
        <div>
          <h1 className="flex items-center gap-3">
            <Film size={28} />
            {videoName}
          </h1>
          <div className="flex items-center gap-4 mt-2">
            {status?.source_type && <span className="tag">{status.source_type}</span>}
            {status?.status && (
              <span className={`badge ${status.status === 'completed' ? 'badge-green' : status.status === 'failed' ? 'badge-pink' : 'badge-yellow'}`}>
                {status.status}
              </span>
            )}
          </div>
        </div>
      </div>

      {/* Stats */}
      <div className="stats-grid mb-8">
        <div className="stat-card card-yellow">
          <div className="stat-value">{formatDuration(duration)}</div>
          <div className="stat-label">
            <Clock size={12} style={{ display: 'inline', verticalAlign: 'middle', marginRight: 4 }} />
            Duration
          </div>
        </div>
        <div className="stat-card card-green">
          <div className="stat-value">{totalChunks}</div>
          <div className="stat-label">
            <Layers size={12} style={{ display: 'inline', verticalAlign: 'middle', marginRight: 4 }} />
            Chunks
          </div>
        </div>
        <div className="stat-card card-blue">
          <div className="stat-value">{allObjects.size}</div>
          <div className="stat-label">
            <Eye size={12} style={{ display: 'inline', verticalAlign: 'middle', marginRight: 4 }} />
            Objects Found
          </div>
        </div>
        <div className="stat-card card-orange">
          <div className="stat-value">{chunks.filter((c) => c.transcript).length}</div>
          <div className="stat-label">
            <FileText size={12} style={{ display: 'inline', verticalAlign: 'middle', marginRight: 4 }} />
            With Transcript
          </div>
        </div>
      </div>

      {/* Timeline */}
      <div className="mb-8">
        <h2 className="mb-4">Timeline</h2>
        <Timeline
          chunks={timeline?.timeline || chunks}
          duration={duration}
          onChunkClick={handleChunkClick}
          activeChunkIndex={activeChunkIndex}
        />
      </div>

      {/* Chunks List */}
      <div>
        <div className="flex items-center justify-between mb-4">
          <h2>Chunks</h2>
          <span className="mono text-xs" style={{ color: '#888' }}>{chunks.length} total</span>
        </div>

        {chunks.length === 0 ? (
          <div className="empty-state">
            <div className="empty-state-icon">📦</div>
            <p className="mono">No chunks available</p>
            <p className="text-sm mt-2" style={{ color: '#888' }}>Video may still be processing</p>
          </div>
        ) : (
          chunks.map((chunk, i) => (
            <div key={chunk.id || i} id={`chunk-${i}`}>
              <ChunkCard
                chunk={chunk}
                index={i}
                isOpen={activeChunkIndex === i}
                onToggle={() => handleChunkClick(i)}
              />
            </div>
          ))
        )}
      </div>
    </div>
  );
}
