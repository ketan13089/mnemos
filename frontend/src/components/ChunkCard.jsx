import { useState } from 'react';
import { ChevronDown, ChevronUp, Clock, User, Eye, Type, FileText } from 'lucide-react';

function formatTime(seconds) {
  const m = Math.floor(seconds / 60);
  const s = Math.floor(seconds % 60);
  return `${m}:${String(s).padStart(2, '0')}`;
}

export default function ChunkCard({ chunk, index, isOpen, onToggle }) {
  const start = chunk.start_time ?? 0;
  const end = chunk.end_time ?? 0;

  return (
    <div className="chunk-card">
      <div className="chunk-header" onClick={onToggle}>
        <div className="flex items-center gap-3">
          <span className="badge badge-yellow">#{index + 1}</span>
          <span className="flex items-center gap-2">
            <Clock size={14} />
            {formatTime(start)} — {formatTime(end)}
          </span>
          {chunk.speaker && (
            <span className="badge badge-blue">
              <User size={10} /> {chunk.speaker}
            </span>
          )}
          {chunk.chunk_type && (
            <span className="tag">{chunk.chunk_type}</span>
          )}
        </div>
        {isOpen ? <ChevronUp size={18} /> : <ChevronDown size={18} />}
      </div>

      {isOpen && (
        <div className="chunk-body">
          {/* Summary */}
          {chunk.summary && (
            <div>
              <div className="chunk-section-label">
                <FileText size={12} style={{ display: 'inline', verticalAlign: 'middle', marginRight: 4 }} />
                Summary
              </div>
              <div className="chunk-section-text">{chunk.summary}</div>
            </div>
          )}

          {/* Transcript */}
          {chunk.transcript && (
            <div>
              <div className="chunk-section-label">
                <Type size={12} style={{ display: 'inline', verticalAlign: 'middle', marginRight: 4 }} />
                Transcript
              </div>
              <div className="chunk-section-text" style={{ fontStyle: 'italic' }}>
                "{chunk.transcript}"
              </div>
            </div>
          )}

          {/* Caption */}
          {chunk.caption && (
            <div>
              <div className="chunk-section-label">
                <Eye size={12} style={{ display: 'inline', verticalAlign: 'middle', marginRight: 4 }} />
                Scene Caption
              </div>
              <div className="chunk-section-text">{chunk.caption}</div>
            </div>
          )}

          {/* Objects */}
          {chunk.objects && chunk.objects.length > 0 && (
            <div>
              <div className="chunk-section-label">Objects Detected</div>
              <div className="flex gap-2" style={{ flexWrap: 'wrap' }}>
                {(Array.isArray(chunk.objects) ? chunk.objects : [chunk.objects]).map((obj, i) => (
                  <span key={i} className="tag">{obj}</span>
                ))}
              </div>
            </div>
          )}

          {/* OCR */}
          {chunk.ocr_texts && chunk.ocr_texts.length > 0 && (
            <div>
              <div className="chunk-section-label">On-Screen Text (OCR)</div>
              <div className="flex gap-2" style={{ flexWrap: 'wrap' }}>
                {(Array.isArray(chunk.ocr_texts) ? chunk.ocr_texts : [chunk.ocr_texts]).map((t, i) => (
                  <span key={i} className="badge">{t}</span>
                ))}
              </div>
            </div>
          )}

          {/* Keywords */}
          {chunk.keywords && chunk.keywords.length > 0 && (
            <div>
              <div className="chunk-section-label">Keywords</div>
              <div className="flex gap-2" style={{ flexWrap: 'wrap' }}>
                {(Array.isArray(chunk.keywords) ? chunk.keywords : [chunk.keywords]).map((kw, i) => (
                  <span key={i} className="badge badge-green">{kw}</span>
                ))}
              </div>
            </div>
          )}
        </div>
      )}
    </div>
  );
}
