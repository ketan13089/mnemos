import { useRef, useState } from 'react';
import { Upload, FileVideo } from 'lucide-react';

export default function FileDropzone({ onFileSelect, disabled }) {
  const [dragOver, setDragOver] = useState(false);
  const [selectedFile, setSelectedFile] = useState(null);
  const inputRef = useRef(null);

  const handleDrag = (e) => {
    e.preventDefault();
    e.stopPropagation();
  };

  const handleDragIn = (e) => {
    e.preventDefault();
    e.stopPropagation();
    setDragOver(true);
  };

  const handleDragOut = (e) => {
    e.preventDefault();
    e.stopPropagation();
    setDragOver(false);
  };

  const handleDrop = (e) => {
    e.preventDefault();
    e.stopPropagation();
    setDragOver(false);
    if (e.dataTransfer.files && e.dataTransfer.files.length > 0) {
      const file = e.dataTransfer.files[0];
      setSelectedFile(file);
      onFileSelect(file);
    }
  };

  const handleClick = () => {
    if (!disabled) inputRef.current?.click();
  };

  const handleChange = (e) => {
    if (e.target.files && e.target.files.length > 0) {
      const file = e.target.files[0];
      setSelectedFile(file);
      onFileSelect(file);
    }
  };

  return (
    <div
      className={`dropzone ${dragOver ? 'drag-over' : ''}`}
      onDragEnter={handleDragIn}
      onDragLeave={handleDragOut}
      onDragOver={handleDrag}
      onDrop={handleDrop}
      onClick={handleClick}
      style={{ opacity: disabled ? 0.5 : 1, pointerEvents: disabled ? 'none' : 'auto' }}
    >
      <input
        ref={inputRef}
        type="file"
        accept="video/*"
        onChange={handleChange}
        style={{ display: 'none' }}
      />
      {selectedFile ? (
        <>
          <div className="dropzone-icon"><FileVideo size={40} /></div>
          <div className="dropzone-text">{selectedFile.name}</div>
          <div className="dropzone-sub">
            {(selectedFile.size / (1024 * 1024)).toFixed(1)} MB — Click or drag to change
          </div>
        </>
      ) : (
        <>
          <div className="dropzone-icon"><Upload size={40} /></div>
          <div className="dropzone-text">Drop video file here</div>
          <div className="dropzone-sub">or click to browse • MP4, AVI, MKV, MOV, WebM</div>
        </>
      )}
    </div>
  );
}
