// Priority: localStorage > env var > fallback
export function getApiUrl() {
  return (
    localStorage.getItem('mnemos_api_url') ||
    import.meta.env.VITE_API_URL ||
    'http://localhost:8000'
  );
}

// Tolerates pasted whitespace, a missing scheme, a trailing slash or a trailing /api
export function normalizeApiUrl(url) {
  let u = url.trim().replace(/\/+$/, '').replace(/\/api$/, '');
  if (!/^https?:\/\//.test(u)) u = `${/^(localhost|127\.)/.test(u) ? 'http' : 'https'}://${u}`;
  return u;
}

export function setApiUrl(url) {
  localStorage.setItem('mnemos_api_url', normalizeApiUrl(url));
}

export function getWsUrl() {
  const http = getApiUrl();
  return http.replace(/^http/, 'ws');
}
