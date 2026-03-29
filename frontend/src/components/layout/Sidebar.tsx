import { NavLink } from 'react-router-dom'
import clsx from 'clsx'

const nav = [
  { to: '/', label: 'Recherche', icon: '🔍' },
  { to: '/ingest', label: 'Documents', icon: '📄' },
  { to: '/eval', label: 'Évaluation', icon: '📊' },
]

export default function Sidebar() {
  return (
    <aside className="w-60 min-h-screen bg-white border-r border-gray-100 flex flex-col">
      {/* Logo */}
      <div className="px-5 py-5 border-b border-gray-100">
        <div className="flex items-center gap-2">
          <div className="w-8 h-8 rounded-lg bg-primary-600 flex items-center justify-center text-white text-sm font-bold">M</div>
          <div>
            <p className="font-semibold text-gray-900 text-sm">MedRAG-FR</p>
            <p className="text-xs text-gray-400">Recherche médicale IA</p>
          </div>
        </div>
      </div>

      {/* Nav */}
      <nav className="flex-1 px-3 py-4 space-y-1">
        {nav.map(({ to, label, icon }) => (
          <NavLink
            key={to}
            to={to}
            end={to === '/'}
            className={({ isActive }) =>
              clsx(
                'flex items-center gap-3 px-3 py-2.5 rounded-lg text-sm font-medium transition-colors',
                isActive
                  ? 'bg-primary-50 text-primary-700'
                  : 'text-gray-600 hover:bg-gray-50 hover:text-gray-900'
              )
            }
          >
            <span className="text-base">{icon}</span>
            {label}
          </NavLink>
        ))}
      </nav>

      {/* Footer */}
      <div className="px-5 py-4 border-t border-gray-100">
        <p className="text-xs text-gray-400">LangGraph + RAGAS + Qdrant</p>
      </div>
    </aside>
  )
}
