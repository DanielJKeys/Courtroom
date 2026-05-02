import { NavLink } from 'react-router-dom'

const links = [
  { to: '/', icon: '🏠', label: 'Home' },
  { to: '/training', icon: '📊', label: 'Training Metrics' },
  { to: '/inference', icon: '🤖', label: 'Live Inference' },
  { to: '/cases', icon: '📁', label: 'Case Browser' },
  { to: '/checkpoints', icon: '🔖', label: 'Checkpoints' },
]

export default function Layout({ children }) {
  return (
    <div className="layout">
      <aside className="sidebar">
        <div className="sidebar-logo">
          <span className="icon">⚖️</span>
          <span>AI Courtroom</span>
        </div>
        <nav>
          {links.map(({ to, icon, label }) => (
            <NavLink
              key={to}
              to={to}
              end={to === '/'}
              className={({ isActive }) => isActive ? 'active' : ''}
            >
              <span>{icon}</span>
              <span>{label}</span>
            </NavLink>
          ))}
        </nav>
        <div className="sidebar-footer">
          Multi-Agent RL<br />
          Prosecutor · Defense · Judge
        </div>
      </aside>
      <main className="main">
        {children}
      </main>
    </div>
  )
}
