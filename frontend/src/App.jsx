import { Routes, Route } from 'react-router-dom';
import Layout from './components/Layout';
import Dashboard from './pages/Dashboard';
import Ingest from './pages/Ingest';
import VideoDetail from './pages/VideoDetail';
import Query from './pages/Query';

export default function App() {
  return (
    <Routes>
      <Route element={<Layout />}>
        <Route path="/" element={<Dashboard />} />
        <Route path="/ingest" element={<Ingest />} />
        <Route path="/videos/:id" element={<VideoDetail />} />
        <Route path="/query" element={<Query />} />
      </Route>
    </Routes>
  );
}
