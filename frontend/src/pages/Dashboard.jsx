import { useState, useEffect } from 'react';
import { Link, useNavigate } from 'react-router-dom';
import { apiFetch } from '../config/apiClient';
import { ENDPOINTS } from '../config/endpoints';
import { Upload, MessageSquare, Film, Database, Cpu, HardDrive, ArrowRight } from 'lucide-react';

function formatDuration(seconds) {
  if (!seconds) return '—';
  const m = Math.floor(seconds / 60);
  const s = Math.floor(seconds % 60);
  return `${m}m ${s}s`;
}

function formatDate(isoStr) {
  if (!isoStr) return '—';
  const d = new Date(isoStr);
  return d.toLocaleDateString('en-US', { month: 'short', day: 'numeric', year: 'numeric' });
}

export default function Dashboard() {
  const [videos, setVideos] = useState([]);
  const [health, setHealth] = useState(null);
  const [loading, setLoading] = useState(true);
  const navigate = useNavigate();

  useEffect(() => {
    async function fetchData() {
      try {
        const [vids, hp] = await Promise.allSettled([
          apiFetch(ENDPOINTS.listVideos),
          apiFetch(ENDPOINTS.healthDetailed),
        ]);
        if (vids.status === 'fulfilled') setVideos(vids.value);
        if (hp.status === 'fulfilled') setHealth(hp.value);
      } catch {
        // partial data is fine
      }
      setLoading(false);
    }
    fetchData();
  }, []);

  const totalChunks = health?.vector_store?.chunks ?? 0;
  const totalSummaries = health?.vector_store?.summaries ?? 0;
  const deviceInfo = health?.device?.gpu_name || health?.device?.resolved_device || '—';

  return (
    <div>
      {/* Hero */}
      <div className="mb-8">
        <h1 style={{ fontSize: '3rem', lineHeight: 1 }}>MNEMOS</h1>
        <p className="mono text-sm mt-2" style={{ color: '#666', maxWidth: 500 }}>
          Live Multimodal RAG for Video & Audio Streams.
          Upload videos, extract knowledge, ask questions.
        </p>
      </div>

      {/* Quick Actions */}
      <div className="flex gap-4 mb-8" style={{ flexWrap: 'wrap' }}>
        <button className="btn btn-primary btn-lg" onClick={() => navigate('/ingest')}>
          <Upload size={18} /> Upload Video
        </button>
        <button className="btn btn-blue btn-lg" onClick={() => navigate('/query')}>
          <MessageSquare size={18} /> Ask a Question
        </button>
      </div>

      {/* Stats */}
      <div className="stats-grid mb-8">
        <div className="stat-card card-yellow">
          <div className="stat-value">{videos.length}</div>
          <div className="stat-label">
            <Film size={12} style={{ display: 'inline', verticalAlign: 'middle', marginRight: 4 }} />
            Videos
          </div>
        </div>
        <div className="stat-card card-green">
          <div className="stat-value">{totalChunks}</div>
          <div className="stat-label">
            <Database size={12} style={{ display: 'inline', verticalAlign: 'middle', marginRight: 4 }} />
            Chunks
          </div>
        </div>
        <div className="stat-card card-blue">
          <div className="stat-value">{totalSummaries}</div>
          <div className="stat-label">
            <HardDrive size={12} style={{ display: 'inline', verticalAlign: 'middle', marginRight: 4 }} />
            Summaries
          </div>
        </div>
        <div className="stat-card card-orange">
          <div className="stat-value mono" style={{ fontSize: '1rem' }}>{deviceInfo}</div>
          <div className="stat-label">
            <Cpu size={12} style={{ display: 'inline', verticalAlign: 'middle', marginRight: 4 }} />
            Device
          </div>
        </div>
      </div>

      {/* Recent Videos */}
      <div className="flex items-center justify-between mb-4">
        <h2>Recent Videos</h2>
      </div>

      {loading ? (
        <div className="card flex items-center gap-3">
          <div className="loading-spinner" />
          <span className="mono text-sm">Loading...</span>
        </div>
      ) : videos.length === 0 ? (
        <div className="empty-state">
          <div className="empty-state-icon">📹</div>
          <p className="mono">No videos yet</p>
          <p className="text-sm mt-2" style={{ color: '#888' }}>Upload a video to get started</p>
          <button className="btn btn-primary mt-6" onClick={() => navigate('/ingest')}>
            <Upload size={16} /> Upload First Video
          </button>
        </div>
      ) : (
        <div className="table-wrap">
          <table>
            <thead>
              <tr>
                <th>Filename</th>
                <th>Source</th>
                <th>Status</th>
                <th>Duration</th>
                <th>Created</th>
                <th></th>
              </tr>
            </thead>
            <tbody>
              {videos.map((v) => (
                <tr key={v.id} style={{ cursor: 'pointer' }} onClick={() => navigate(`/videos/${v.id}`)}>
                  <td className="mono bold">{v.filename}</td>
                  <td>
                    <span className="tag">{v.source_type}</span>
                  </td>
                  <td>
                    <span
                      className={`badge ${
                        v.status === 'completed'
                          ? 'badge-green'
                          : v.status === 'failed'
                          ? 'badge-pink'
                          : 'badge-yellow'
                      }`}
                    >
                      {v.status}
                    </span>
                  </td>
                  <td className="mono text-sm">{formatDuration(v.duration_seconds)}</td>
                  <td className="text-sm">{formatDate(v.created_at)}</td>
                  <td>
                    <ArrowRight size={16} />
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </div>
  );
}
