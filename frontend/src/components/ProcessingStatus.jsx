import { useState, useEffect } from 'react';
import { useNavigate } from 'react-router-dom';
import { apiFetch } from '../config/apiClient';
import { ENDPOINTS } from '../config/endpoints';
import { Loader, CheckCircle, XCircle } from 'lucide-react';

const STAGE_PROGRESS = {
  'Stage 1': 10,
  'Stage 2': 20,
  'Stage 3': 30,
  'Stage 4': 40,
  'Stage 5a': 50,
  'Stage 5b': 55,
  'Stage 5c': 60,
  'Stage 5d': 65,
  'Stage 6': 70,
  'Stage 7': 80,
  'Stage 8': 90,
  'Stage 9': 95,
};

function getProgress(stage) {
  if (!stage) return 5;
  for (const [key, val] of Object.entries(STAGE_PROGRESS)) {
    if (stage.includes(key)) return val;
  }
  return 50;
}

export default function ProcessingStatus({ videoId }) {
  const [status, setStatus] = useState(null);
  const [error, setError] = useState(null);
  const navigate = useNavigate();

  useEffect(() => {
    if (!videoId) return;

    const poll = async () => {
      try {
        const data = await apiFetch(ENDPOINTS.ingestStatus(videoId));
        setStatus(data);
        if (data.status === 'completed' || data.status === 'failed') {
          clearInterval(interval);
        }
      } catch (err) {
        setError(err.message);
      }
    };

    poll();
    const interval = setInterval(poll, 3000);
    return () => clearInterval(interval);
  }, [videoId]);

  if (error) {
    return (
      <div className="card card-pink mt-6">
        <div className="flex items-center gap-3">
          <XCircle size={20} />
          <span className="mono bold">Error: {error}</span>
        </div>
      </div>
    );
  }

  if (!status) {
    return (
      <div className="card mt-6 flex items-center gap-3">
        <div className="loading-spinner" />
        <span className="mono text-sm">Loading status...</span>
      </div>
    );
  }

  const isComplete = status.status === 'completed';
  const isFailed = status.status === 'failed';
  const progress = isComplete ? 100 : isFailed ? 0 : getProgress(status.current_stage);

  return (
    <div className="mt-6 flex flex-col gap-4">
      <div className="flex items-center justify-between">
        <h3>{status.filename}</h3>
        <span className={`badge ${isComplete ? 'badge-green' : isFailed ? 'badge-pink' : 'badge-yellow'}`}>
          {status.status}
        </span>
      </div>

      {/* Progress bar */}
      <div className="processing-bar">
        <div
          className="processing-fill"
          style={{
            width: `${progress}%`,
            background: isFailed ? 'var(--color-pink)' : 'var(--color-yellow)',
          }}
        />
      </div>

      {/* Current stage */}
      {status.current_stage && !isComplete && !isFailed && (
        <div className="stage-badge">
          <Loader size={14} style={{ animation: 'spin 1s linear infinite' }} />
          {status.current_stage}
        </div>
      )}

      {isComplete && (
        <div className="card card-green card-flat flex items-center justify-between">
          <div className="flex items-center gap-3">
            <CheckCircle size={20} />
            <span className="mono bold">Processing Complete!</span>
          </div>
          <button className="btn btn-sm" onClick={() => navigate(`/videos/${videoId}`)}>
            View Details →
          </button>
        </div>
      )}

      {isFailed && (
        <div className="card card-pink card-flat flex items-center gap-3">
          <XCircle size={20} />
          <span className="mono bold">Processing Failed</span>
        </div>
      )}

      {/* Stats */}
      {status.stats && Object.keys(status.stats).length > 0 && (
        <div className="stats-grid mt-4">
          {Object.entries(status.stats).map(([key, val]) => (
            <div className="stat-card card-cream" key={key}>
              <div className="stat-value">{typeof val === 'number' ? val : String(val)}</div>
              <div className="stat-label">{key.replace(/_/g, ' ')}</div>
            </div>
          ))}
        </div>
      )}
    </div>
  );
}
