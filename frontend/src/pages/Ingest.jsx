import { useState } from 'react';
import { Link2, Upload, Loader } from 'lucide-react';
import FileDropzone from '../components/FileDropzone';
import ProcessingStatus from '../components/ProcessingStatus';
import { apiUpload, apiPost } from '../config/apiClient';
import { ENDPOINTS } from '../config/endpoints';

export default function Ingest() {
  const [activeTab, setActiveTab] = useState('file');
  const [uploading, setUploading] = useState(false);
  const [videoId, setVideoId] = useState(null);
  const [error, setError] = useState(null);

  // File upload state
  const [selectedFile, setSelectedFile] = useState(null);
  const [chunkStrategy, setChunkStrategy] = useState('time');

  // URL state
  const [url, setUrl] = useState('');
  const [urlStrategy, setUrlStrategy] = useState('time');

  const handleFileUpload = async () => {
    if (!selectedFile) return;
    setUploading(true);
    setError(null);
    try {
      const formData = new FormData();
      formData.append('file', selectedFile);
      formData.append('chunk_strategy', chunkStrategy);
      const res = await apiUpload(ENDPOINTS.ingestFile, formData);
      setVideoId(res.video_id);
    } catch (err) {
      setError(err.message);
    }
    setUploading(false);
  };

  const handleUrlSubmit = async () => {
    if (!url.trim()) return;
    setUploading(true);
    setError(null);
    try {
      const res = await apiPost(ENDPOINTS.ingestUrl, {
        url: url.trim(),
        chunk_strategy: urlStrategy,
      });
      setVideoId(res.video_id);
    } catch (err) {
      setError(err.message);
    }
    setUploading(false);
  };

  const handleReset = () => {
    setVideoId(null);
    setSelectedFile(null);
    setUrl('');
    setError(null);
  };

  return (
    <div>
      <div className="flex items-center justify-between mb-6">
        <h1>Upload Video</h1>
        {videoId && (
          <button className="btn btn-sm" onClick={handleReset}>
            + New Upload
          </button>
        )}
      </div>

      {!videoId ? (
        <>
          {/* Tabs */}
          <div className="tabs mb-6">
            <button
              className={`tab ${activeTab === 'file' ? 'active' : ''}`}
              onClick={() => setActiveTab('file')}
            >
              <Upload size={14} style={{ display: 'inline', verticalAlign: 'middle', marginRight: 6 }} />
              File Upload
            </button>
            <button
              className={`tab ${activeTab === 'url' ? 'active' : ''}`}
              onClick={() => setActiveTab('url')}
            >
              <Link2 size={14} style={{ display: 'inline', verticalAlign: 'middle', marginRight: 6 }} />
              URL / YouTube
            </button>
          </div>

          {/* File Upload Tab */}
          {activeTab === 'file' && (
            <div className="flex flex-col gap-6">
              <FileDropzone onFileSelect={setSelectedFile} disabled={uploading} />

              <div className="flex items-center gap-4" style={{ flexWrap: 'wrap' }}>
                <div>
                  <label className="mono text-xs uppercase bold" style={{ display: 'block', marginBottom: 4 }}>
                    Chunk Strategy
                  </label>
                  <select
                    className="input"
                    value={chunkStrategy}
                    onChange={(e) => setChunkStrategy(e.target.value)}
                    style={{ width: 180 }}
                  >
                    <option value="time">Time-based</option>
                    <option value="scene">Scene-based</option>
                    <option value="hybrid">Hybrid</option>
                  </select>
                </div>

                <div style={{ alignSelf: 'flex-end' }}>
                  <button
                    className="btn btn-primary btn-lg"
                    onClick={handleFileUpload}
                    disabled={!selectedFile || uploading}
                  >
                    {uploading ? (
                      <><Loader size={16} style={{ animation: 'spin 1s linear infinite' }} /> Uploading...</>
                    ) : (
                      <><Upload size={16} /> Start Processing</>
                    )}
                  </button>
                </div>
              </div>
            </div>
          )}

          {/* URL Tab */}
          {activeTab === 'url' && (
            <div className="flex flex-col gap-6">
              <div>
                <label className="mono text-xs uppercase bold" style={{ display: 'block', marginBottom: 8 }}>
                  Video URL
                </label>
                <input
                  className="input input-lg"
                  value={url}
                  onChange={(e) => setUrl(e.target.value)}
                  placeholder="https://youtube.com/watch?v=... or direct video URL"
                  disabled={uploading}
                />
                <p className="text-xs mt-2" style={{ color: '#888' }}>
                  YouTube, direct .mp4 links, or any video URL supported by yt-dlp
                </p>
              </div>

              <div className="flex items-center gap-4" style={{ flexWrap: 'wrap' }}>
                <div>
                  <label className="mono text-xs uppercase bold" style={{ display: 'block', marginBottom: 4 }}>
                    Chunk Strategy
                  </label>
                  <select
                    className="input"
                    value={urlStrategy}
                    onChange={(e) => setUrlStrategy(e.target.value)}
                    style={{ width: 180 }}
                  >
                    <option value="time">Time-based</option>
                    <option value="scene">Scene-based</option>
                    <option value="hybrid">Hybrid</option>
                  </select>
                </div>

                <div style={{ alignSelf: 'flex-end' }}>
                  <button
                    className="btn btn-primary btn-lg"
                    onClick={handleUrlSubmit}
                    disabled={!url.trim() || uploading}
                  >
                    {uploading ? (
                      <><Loader size={16} style={{ animation: 'spin 1s linear infinite' }} /> Processing...</>
                    ) : (
                      <><Link2 size={16} /> Start Processing</>
                    )}
                  </button>
                </div>
              </div>
            </div>
          )}

          {/* Error */}
          {error && (
            <div className="card card-pink mt-6">
              <span className="mono bold">Error: </span>
              {error}
            </div>
          )}
        </>
      ) : (
        /* Processing Status */
        <ProcessingStatus videoId={videoId} />
      )}
    </div>
  );
}
