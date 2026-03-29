import { useState, useRef, useEffect } from 'react'
import ReactMarkdown from 'react-markdown'
import medragApi, { ChatResponse } from '../api/client'
import clsx from 'clsx'

interface Message {
  id: string
  role: 'user' | 'assistant'
  content: string
  response?: ChatResponse
}

const SUGGESTED = [
  'Quels sont les symptômes de la pneumonie bactérienne?',
  'Comment diagnostiquer un infarctus du myocarde?',
  'Quels antibiotiques pour une infection urinaire?',
]

export default function ChatPage() {
  const [messages, setMessages] = useState<Message[]>([])
  const [input, setInput] = useState('')
  const [loading, setLoading] = useState(false)
  const [selectedSource, setSelectedSource] = useState<number | null>(null)
  const bottomRef = useRef<HTMLDivElement>(null)

  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: 'smooth' })
  }, [messages, loading])

  const sendMessage = async (query: string) => {
    if (!query.trim() || loading) return
    const userMsg: Message = { id: Date.now().toString(), role: 'user', content: query }
    setMessages(prev => [...prev, userMsg])
    setInput('')
    setLoading(true)
    setSelectedSource(null)

    try {
      const { data } = await medragApi.chat(query)
      const assistantMsg: Message = {
        id: (Date.now() + 1).toString(),
        role: 'assistant',
        content: data.answer,
        response: data,
      }
      setMessages(prev => [...prev, assistantMsg])
    } catch {
      setMessages(prev => [
        ...prev,
        { id: (Date.now() + 1).toString(), role: 'assistant', content: '⚠️ Erreur lors de la requête. Vérifiez que le backend est démarré.' },
      ])
    } finally {
      setLoading(false)
    }
  }

  const lastAssistant = [...messages].reverse().find(m => m.role === 'assistant' && m.response)

  return (
    <div className="flex h-screen overflow-hidden">
      {/* Chat column */}
      <div className="flex flex-col flex-1 min-w-0">
        {/* Header */}
        <div className="px-6 py-4 border-b border-gray-100 bg-white flex items-center gap-3">
          <div className="w-2 h-2 rounded-full bg-green-400 animate-pulse" />
          <h1 className="font-semibold text-gray-900">Recherche médicale</h1>
          {lastAssistant?.response && (
            <span className="ml-auto text-xs text-gray-400">
              {lastAssistant.response.latency_ms}ms
            </span>
          )}
        </div>

        {/* Messages */}
        <div className="flex-1 overflow-y-auto px-6 py-4 space-y-4">
          {messages.length === 0 && (
            <div className="flex flex-col items-center justify-center h-full gap-6 pb-10">
              <div className="text-center">
                <p className="text-2xl font-semibold text-gray-800 mb-1">Bonjour 👋</p>
                <p className="text-gray-500 text-sm">Posez une question médicale en français</p>
              </div>
              <div className="flex flex-col gap-2 w-full max-w-md">
                {SUGGESTED.map(s => (
                  <button
                    key={s}
                    onClick={() => sendMessage(s)}
                    className="text-left px-4 py-3 rounded-xl border border-gray-200 text-sm text-gray-700 hover:border-primary-300 hover:bg-primary-50 transition-colors"
                  >
                    {s}
                  </button>
                ))}
              </div>
            </div>
          )}

          {messages.map(msg => (
            <div key={msg.id} className={clsx('flex', msg.role === 'user' ? 'justify-end' : 'justify-start')}>
              <div
                className={clsx(
                  'max-w-2xl px-4 py-3 rounded-2xl text-sm',
                  msg.role === 'user'
                    ? 'bg-primary-600 text-white rounded-br-sm'
                    : 'bg-white border border-gray-100 shadow-sm text-gray-800 rounded-bl-sm'
                )}
              >
                {msg.role === 'assistant' ? (
                  <div className="prose-medical">
                    <ReactMarkdown>{msg.content}</ReactMarkdown>
                    {msg.response && (
                      <div className="mt-3 pt-3 border-t border-gray-100 flex flex-wrap gap-2 text-xs text-gray-400">
                        <span>Requête réécrite: <em className="text-gray-600">{msg.response.rewritten_query}</em></span>
                        <span className="ml-auto">
                          Précision@k: <strong className="text-primary-600">{(msg.response.retrieval_scores.precision_at_k ?? 0).toFixed(2)}</strong>
                        </span>
                        <span>
                          Sources: <strong>{msg.response.sources.length}</strong>
                        </span>
                      </div>
                    )}
                  </div>
                ) : (
                  msg.content
                )}
              </div>
            </div>
          ))}

          {loading && (
            <div className="flex justify-start">
              <div className="bg-white border border-gray-100 shadow-sm px-4 py-3 rounded-2xl rounded-bl-sm">
                <div className="flex gap-1.5">
                  {[0, 0.15, 0.3].map((d, i) => (
                    <div key={i} className="w-2 h-2 rounded-full bg-primary-400 animate-bounce" style={{ animationDelay: `${d}s` }} />
                  ))}
                </div>
              </div>
            </div>
          )}
          <div ref={bottomRef} />
        </div>

        {/* Input */}
        <div className="px-6 py-4 border-t border-gray-100 bg-white">
          <div className="flex gap-3 max-w-3xl mx-auto">
            <input
              value={input}
              onChange={e => setInput(e.target.value)}
              onKeyDown={e => e.key === 'Enter' && !e.shiftKey && sendMessage(input)}
              placeholder="Posez votre question médicale..."
              className="flex-1 px-4 py-2.5 rounded-xl border border-gray-200 text-sm focus:outline-none focus:ring-2 focus:ring-primary-500 focus:border-transparent"
              disabled={loading}
            />
            <button onClick={() => sendMessage(input)} disabled={loading || !input.trim()} className="btn-primary rounded-xl px-5">
              Envoyer
            </button>
          </div>
        </div>
      </div>

      {/* Sources panel */}
      {lastAssistant?.response && lastAssistant.response.sources.length > 0 && (
        <div className="w-72 border-l border-gray-100 bg-white flex flex-col overflow-hidden">
          <div className="px-4 py-4 border-b border-gray-100">
            <p className="font-medium text-gray-900 text-sm">Sources ({lastAssistant.response.sources.length})</p>
          </div>
          <div className="flex-1 overflow-y-auto p-3 space-y-2">
            {lastAssistant.response.sources.map((src, i) => (
              <button
                key={i}
                onClick={() => setSelectedSource(selectedSource === i ? null : i)}
                className={clsx(
                  'w-full text-left p-3 rounded-lg border text-xs transition-colors',
                  selectedSource === i ? 'border-primary-300 bg-primary-50' : 'border-gray-100 hover:border-gray-200 bg-gray-50'
                )}
              >
                <div className="flex items-center justify-between mb-1">
                  <span className="font-medium text-gray-700">Doc {i + 1}</span>
                  <span className="badge bg-primary-100 text-primary-700">{src.score.toFixed(3)}</span>
                </div>
                <p className={clsx('text-gray-500 leading-relaxed', selectedSource === i ? '' : 'line-clamp-3')}>
                  {src.content}
                </p>
                {src.metadata?.filename && (
                  <p className="mt-1 text-gray-400 truncate">📄 {src.metadata.filename as string}</p>
                )}
              </button>
            ))}
          </div>
        </div>
      )}
    </div>
  )
}
