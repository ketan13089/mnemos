import { useState, useEffect } from 'react';
import { apiFetch, apiPost } from '../config/apiClient';
import { ENDPOINTS } from '../config/endpoints';
import SourceCard from '../components/SourceCard';
import { Search, Send, Loader, Film, Filter } from 'lucide-react';

export default function Query() {
  const [question, setQuestion] = useState(() => new URLSearchParams(window.location.search).get('q') || '');
  const [answer, setAnswer] = useState(null);
  const [sources, setSources] = useState([]);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState(null);

  // Filters
  const [showFilters, setShowFilters] = useState(false);
  const [videoId, setVideoId] = useState('');
  const [searchType, setSearchType] = useState('hybrid');
  const [topK, setTopK] = useState(5);

  // Videos list for filter dropdown
  const [videos, setVideos] = useState([]);

  useEffect(() => {
    apiFetch(ENDPOINTS.listVideos)
      .then((data) => {
        setVideos(data);
        if (data.length > 0) {
          setVideoId(data[0].id);
        }
      })
      .catch(() => {});
  }, []);

  const handleQuery = async () => {
    if (!question.trim()) return;
    setLoading(true);
    setError(null);
    setAnswer(null);
    setSources([]);

    try {
      const res = await apiPost(ENDPOINTS.query, {
        question: question.trim(),
        video_id: videoId || undefined,
        search_type: searchType,
        top_k: topK,
      });
      setAnswer(res.answer);
      setSources(res.sources || []);
    } catch (err) {
      setError(err.message);
    }
    setLoading(false);
  };

  const handleKeyDown = (e) => {
    if (e.key === 'Enter' && !e.shiftKey) {
      e.preventDefault();
      handleQuery();
    }
  };

  return (
    <div>
      <h1 className="mb-6">Ask a Question</h1>

      {/* Query Input */}
      <div className="card mb-6" style={{ padding: 'var(--space-5)' }}>
        <div className="flex gap-3" style={{ alignItems: 'flex-start' }}>
          <div style={{ flex: 1 }}>
            <textarea
              className="input input-lg"
              value={question}
              onChange={(e) => setQuestion(e.target.value)}
              onKeyDown={handleKeyDown}
              placeholder="What happens in the video? Who is speaking? What objects are visible?"
              rows={2}
              style={{ resize: 'none' }}
            />
          </div>
          <button
            className="btn btn-primary btn-lg"
            onClick={handleQuery}
            disabled={!question.trim() || loading}
            style={{ alignSelf: 'stretch', minHeight: 60 }}
          >
            {loading ? (
              <Loader size={18} style={{ animation: 'spin 1s linear infinite' }} />
            ) : (
              <Send size={18} />
            )}
          </button>
        </div>

        {/* Filter toggle */}
        <div className="mt-4">
          <button
            className="btn btn-sm"
            onClick={() => setShowFilters(!showFilters)}
          >
            <Filter size={14} />
            {showFilters ? 'Hide Filters' : 'Filters'}
          </button>

          {showFilters && (
            <div className="flex gap-4 mt-4" style={{ flexWrap: 'wrap' }}>
              {/* Video filter */}
              <div>
                <label className="mono text-xs uppercase bold" style={{ display: 'block', marginBottom: 4 }}>
                  Video
                </label>
                <select
                  className="input"
                  value={videoId}
                  onChange={(e) => setVideoId(e.target.value)}
                  style={{ width: 220 }}
                >
                  <option value="">All videos</option>
                  {videos.map((v) => (
                    <option key={v.id} value={v.id}>
                      {v.filename}
                    </option>
                  ))}
                </select>
              </div>

              {/* Search type */}
              <div>
                <label className="mono text-xs uppercase bold" style={{ display: 'block', marginBottom: 4 }}>
                  Search Type
                </label>
                <select
                  className="input"
                  value={searchType}
                  onChange={(e) => setSearchType(e.target.value)}
                  style={{ width: 160 }}
                >
                  <option value="hybrid">Hybrid</option>
                  <option value="semantic">Semantic</option>
                  <option value="keyword">Keyword</option>
                </select>
              </div>

              {/* Top K */}
              <div>
                <label className="mono text-xs uppercase bold" style={{ display: 'block', marginBottom: 4 }}>
                  Results
                </label>
                <select
                  className="input"
                  value={topK}
                  onChange={(e) => setTopK(Number(e.target.value))}
                  style={{ width: 100 }}
                >
                  {[3, 5, 10, 15, 20].map((n) => (
                    <option key={n} value={n}>{n}</option>
                  ))}
                </select>
              </div>
            </div>
          )}
        </div>
      </div>

      {/* Error */}
      {error && (
        <div className="card card-pink mb-6">
          <span className="mono bold">Error: </span>{error}
        </div>
      )}

      {/* Loading */}
      {loading && (
        <div className="card flex items-center gap-3 mb-6">
          <div className="loading-spinner" />
          <span className="mono text-sm">Thinking...</span>
        </div>
      )}

      {/* Answer */}
      {answer && (
        <div className="mb-8">
          <div className="answer-box">
            <div className="answer-label">Answer</div>
            <div className="answer-text">{answer}</div>
          </div>
        </div>
      )}

      {/* Sources */}
      {sources.length > 0 && (
        <div>
          <div className="flex items-center justify-between mb-4">
            <h2>Sources</h2>
            <span className="mono text-xs" style={{ color: 'var(--muted)' }}>{sources.length} retrieved</span>
          </div>
          <div className="flex flex-col gap-3">
            {sources.map((source, i) => (
              <SourceCard key={source.chunk_id || i} source={source} index={i} />
            ))}
          </div>
        </div>
      )}

      {/* Empty state */}
      {!loading && !answer && !error && (
        <div className="empty-state">
          <div className="empty-state-icon">
            <Search size={48} strokeWidth={1.5} />
          </div>
          <p className="mono">Ask anything about your videos</p>
          <p className="text-sm mt-2" style={{ color: 'var(--muted)', maxWidth: 400, margin: '8px auto 0' }}>
            Questions like "What was discussed?", "What objects appear?",
            "Who is the speaker?" work best
          </p>
        </div>
      )}
    </div>
  );
}
