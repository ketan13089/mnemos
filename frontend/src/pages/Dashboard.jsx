import { useState, useEffect } from 'react';
import { Link, useNavigate } from 'react-router-dom';
import { apiFetch } from '../config/apiClient';
import { ENDPOINTS } from '../config/endpoints';
import { Upload, MessageSquare, ArrowRight } from 'lucide-react';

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
  const [question, setQuestion] = useState('');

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
      <section className="hero">
        <h1>Ask your footage.</h1>
        <p className="hero-lede">
          Mnemos listens to your videos, reads the text on screen and recognizes what appears in them.
          Ask a question and get the answer with the exact moment it happened.
        </p>
        <form
          className="ask-form"
          onSubmit={(e) => {
            e.preventDefault();
            const q = question.trim();
            navigate(q ? `/query?q=${encodeURIComponent(q)}` : '/query');
          }}
        >
          <input
            className="input"
            value={question}
            onChange={(e) => setQuestion(e.target.value)}
            placeholder="When did someone mention Docker?"
            aria-label="Question about your videos"
          />
          <button className="btn btn-primary" type="submit">
            <MessageSquare size={18} /> Ask
          </button>
        </form>
        <div className="ruler" aria-hidden="true"><div className="ruler-head" /></div>
      </section>

      {/* Stats */}
      <div className="stat-strip">
        <div>
          <div className="stat-value">{videos.length}</div>
          <div className="stat-label">Videos</div>
        </div>
        <div>
          <div className="stat-value">{totalChunks}</div>
          <div className="stat-label">Indexed moments</div>
        </div>
        <div>
          <div className="stat-value">{totalSummaries}</div>
          <div className="stat-label">Summaries</div>
        </div>
        <div>
          <div className="stat-value" style={{ fontSize: '1.1rem', paddingTop: 8 }}>{deviceInfo}</div>
          <div className="stat-label">Processing on</div>
        </div>
      </div>

      {/* Recent Videos */}
      <div className="flex items-center justify-between mb-4">
        <h2>Your videos</h2>
        <button className="btn btn-sm" onClick={() => navigate('/ingest')}><Upload size={14} /> Upload video</button>
      </div>

      {loading ? (
        <div className="card flex items-center gap-3">
          <div className="loading-spinner" />
          <span className="mono text-sm">Loading videos</span>
        </div>
      ) : videos.length === 0 ? (
        <div className="empty-state">
          <p className="mono">No videos yet</p>
          <p className="text-sm mt-2" style={{ color: 'var(--muted)' }}>Upload a video to get started</p>
          <button className="btn btn-primary mt-6" onClick={() => navigate('/ingest')}>
            <Upload size={16} /> Upload your first video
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
