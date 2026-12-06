import { useState } from 'react';
import { Outlet, NavLink, useLocation } from 'react-router-dom';
import { Home, Upload, Film, MessageSquare, Settings, Menu, X } from 'lucide-react';
import ConnectionStatus from './ConnectionStatus';
import SettingsModal from './SettingsModal';

const NAV_ITEMS = [
  { to: '/', label: 'Home', icon: Home },
  { to: '/ingest', label: 'Upload', icon: Upload },
  { to: '/query', label: 'Ask', icon: MessageSquare },
];

export default function Layout() {
  const [sidebarOpen, setSidebarOpen] = useState(false);
  const [settingsOpen, setSettingsOpen] = useState(false);
  const location = useLocation();

  const closeSidebar = () => setSidebarOpen(false);

  return (
    <div className="app-layout">
      {/* Mobile overlay */}
      <div
        className={`sidebar-overlay ${sidebarOpen ? 'open' : ''}`}
        onClick={closeSidebar}
      />

      {/* Sidebar */}
      <aside className={`sidebar ${sidebarOpen ? 'open' : ''}`}>
        <div className="sidebar-logo">
          <div className="sidebar-logo-icon">▶</div>
          MNEMOS
        </div>

        <nav className="sidebar-nav">
          {NAV_ITEMS.map(({ to, label, icon: Icon }) => (
            <NavLink
              key={to}
              to={to}
              end={to === '/'}
              className={({ isActive }) =>
                `sidebar-link ${isActive ? 'active' : ''}`
              }
              onClick={closeSidebar}
            >
              <Icon size={18} />
              {label}
            </NavLink>
          ))}
        </nav>

        <div className="sidebar-footer">
          <button
            className="sidebar-link"
            onClick={() => setSettingsOpen(true)}
            style={{ border: 'none', background: 'none', textAlign: 'left', width: '100%' }}
          >
            <Settings size={18} />
            Settings
          </button>
        </div>
      </aside>

      {/* Main */}
      <main className="main-content">
        <div className="topbar">
          <div className="topbar-left">
            <button
              className="mobile-menu-btn"
              onClick={() => setSidebarOpen(!sidebarOpen)}
            >
              {sidebarOpen ? <X size={24} /> : <Menu size={24} />}
            </button>
            <span className="mono bold text-sm uppercase" style={{ letterSpacing: '0.1em' }}>
              {getPageTitle(location.pathname)}
            </span>
          </div>
          <div className="topbar-right">
            <ConnectionStatus />
            <button
              className="btn btn-sm"
              onClick={() => setSettingsOpen(true)}
              style={{ padding: '6px 10px' }}
            >
              <Settings size={14} />
            </button>
          </div>
        </div>

        <div className="page-content">
          <Outlet />
        </div>
      </main>

      {/* Settings Modal */}
      {settingsOpen && <SettingsModal onClose={() => setSettingsOpen(false)} />}
    </div>
  );
}

function getPageTitle(pathname) {
  if (pathname === '/') return 'Dashboard';
  if (pathname === '/ingest') return 'Upload Video';
  if (pathname === '/query') return 'Ask Questions';
  if (pathname.startsWith('/videos/')) return 'Video Details';
  return 'MNEMOS';
}
