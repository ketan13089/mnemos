// Priority: localStorage > env var > fallback
export function getApiUrl() {
  return (
    localStorage.getItem('mnemos_api_url') ||
    import.meta.env.VITE_API_URL ||
    'http://localhost:8000'
  );
}

export function setApiUrl(url) {
  localStorage.setItem('mnemos_api_url', url.replace(/\/+$/, ''));
}

export function getWsUrl() {
  const http = getApiUrl();
  return http.replace(/^http/, 'ws');
}
