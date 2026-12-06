import { useState, useEffect, useCallback } from 'react';
import { apiFetch } from '../config/apiClient';
import { ENDPOINTS } from '../config/endpoints';

export default function ConnectionStatus() {
  const [status, setStatus] = useState('checking'); // connected | disconnected | checking

  const checkHealth = useCallback(async () => {
    setStatus('checking');
    try {
      await apiFetch(ENDPOINTS.health);
      setStatus('connected');
    } catch {
      setStatus('disconnected');
    }
  }, []);

  useEffect(() => {
    checkHealth();
    const interval = setInterval(checkHealth, 30000);
    return () => clearInterval(interval);
  }, [checkHealth]);

  const label = {
    connected: 'Connected',
    disconnected: 'Offline',
    checking: 'Checking...',
  }[status];

  return (
    <div className="connection-indicator" onClick={checkHealth} style={{ cursor: 'pointer' }}>
      <span className={`status-dot ${status}`} />
      <span>{label}</span>
    </div>
  );
}
