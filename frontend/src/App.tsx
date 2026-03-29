import { BrowserRouter, Routes, Route } from 'react-router-dom'
import Sidebar from './components/layout/Sidebar'
import ChatPage from './pages/ChatPage'
import IngestPage from './pages/IngestPage'
import EvalPage from './pages/EvalPage'

export default function App() {
  return (
    <BrowserRouter>
      <div className="flex h-screen overflow-hidden bg-gray-50">
        <Sidebar />
        <main className="flex-1 overflow-hidden">
          <Routes>
            <Route path="/" element={<ChatPage />} />
            <Route path="/ingest" element={<div className="h-full overflow-y-auto"><IngestPage /></div>} />
            <Route path="/eval" element={<div className="h-full overflow-y-auto"><EvalPage /></div>} />
          </Routes>
        </main>
      </div>
    </BrowserRouter>
  )
}
