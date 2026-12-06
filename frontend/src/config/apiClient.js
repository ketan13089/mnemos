import { getApiUrl } from './api';

export async function apiFetch(endpoint, options = {}) {
  const base = getApiUrl();
  const url = `${base}${endpoint}`;

  const config = {
    ...options,
    headers: {
      ...options.headers,
    },
  };

  // Don't set Content-Type for FormData (browser sets multipart boundary)
  if (!(options.body instanceof FormData)) {
    config.headers['Content-Type'] = 'application/json';
  }

  const res = await fetch(url, config);

  if (!res.ok) {
    const errorText = await res.text().catch(() => res.statusText);
    throw new Error(`API ${res.status}: ${errorText}`);
  }

  return res.json();
}

export async function apiPost(endpoint, body) {
  return apiFetch(endpoint, {
    method: 'POST',
    body: JSON.stringify(body),
  });
}

export async function apiUpload(endpoint, formData) {
  return apiFetch(endpoint, {
    method: 'POST',
    body: formData,
  });
}
