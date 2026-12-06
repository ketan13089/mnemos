import { useState } from 'react';
import { getApiUrl, setApiUrl } from '../config/api';
import { apiFetch } from '../config/apiClient';
import { ENDPOINTS } from '../config/endpoints';
import { X, Wifi, WifiOff, Loader } from 'lucide-react';

export default function SettingsModal({ onClose }) {
  const [url, setUrl] = useState(getApiUrl());
  const [testStatus, setTestStatus] = useState(null); // null | 'testing' | 'success' | 'error'
  const [errorMsg, setErrorMsg] = useState('');

  const handleTest = async () => {
    setTestStatus('testing');
    setErrorMsg('');
    try {
      // temporarily set url to test
      const original = getApiUrl();
      setApiUrl(url);
      await apiFetch(ENDPOINTS.health);
      setTestStatus('success');
    } catch (err) {
      setTestStatus('error');
      setErrorMsg(err.message || 'Connection failed');
      // restore original if test fails
      const stored = localStorage.getItem('mnemos_api_url');
      if (!stored) localStorage.removeItem('mnemos_api_url');
    }
  };

  const handleSave = () => {
    setApiUrl(url);
    onClose();
    window.location.reload();
  };

  return (
    <div className="modal-overlay" onClick={onClose}>
      <div className="modal" onClick={(e) => e.stopPropagation()}>
        <div className="modal-header">
          <span>API Settings</span>
          <button
            onClick={onClose}
            style={{ background: 'none', border: 'none', cursor: 'pointer' }}
          >
            <X size={20} />
          </button>
        </div>

        <div className="modal-body flex flex-col gap-4">
          <div>
            <label
              className="mono text-sm uppercase bold"
              style={{ display: 'block', marginBottom: '8px', letterSpacing: '0.08em' }}
            >
              Backend URL
            </label>
            <input
              className="input"
              value={url}
              onChange={(e) => {
                setUrl(e.target.value);
                setTestStatus(null);
              }}
              placeholder="https://your-tunnel.trycloudflare.com"
            />
            <p className="text-xs mt-2" style={{ color: 'var(--muted)' }}>
              Paste your cloudflared tunnel URL here. Changes take effect immediately.
            </p>
          </div>

          {testStatus === 'success' && (
            <div className="card card-green card-flat flex items-center gap-3 p-4">
              <Wifi size={18} />
              <span className="mono text-sm bold">Connected successfully!</span>
            </div>
          )}

          {testStatus === 'error' && (
            <div className="card card-pink card-flat flex items-center gap-3 p-4">
              <WifiOff size={18} />
              <div>
                <span className="mono text-sm bold">Connection failed</span>
                {errorMsg && <p className="text-xs mt-2">{errorMsg}</p>}
              </div>
            </div>
          )}

          <div className="flex gap-3">
            <button className="btn" onClick={handleTest} disabled={testStatus === 'testing'}>
              {testStatus === 'testing' ? (
                <>
                  <Loader size={14} className="loading-spinner" /> Testing...
                </>
              ) : (
                <>
                  <Wifi size={14} /> Test Connection
                </>
              )}
            </button>
          </div>
        </div>

        <div className="modal-footer">
          <button className="btn" onClick={onClose}>Cancel</button>
          <button className="btn btn-primary" onClick={handleSave}>
            Save & Reload
          </button>
        </div>
      </div>
    </div>
  );
}
