export const ENDPOINTS = {
  health: '/api/health',
  healthDetailed: '/api/health/detailed',
  ingestFile: '/api/ingest/file',
  ingestUrl: '/api/ingest/url',
  ingestStatus: (id) => `/api/ingest/status/${id}`,
  listVideos: '/api/ingest/videos',
  query: '/api/query',
  search: '/api/search',
  chunks: (id) => `/api/chunks/${id}`,
  timeline: (id) => `/api/timeline/${id}`,
  wsProcessing: (id) => `/api/ws/processing/${id}`,
  wsQuery: '/api/ws/query',
};
