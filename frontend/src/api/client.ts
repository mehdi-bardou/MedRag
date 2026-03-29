import axios from 'axios'

const api = axios.create({
  baseURL: '/api/v1',
  headers: { 'Content-Type': 'application/json' },
})

// ── Types ──────────────────────────────────────────────────────────────────────

export interface SourceDocument {
  content: string
  metadata: Record<string, unknown>
  score: number
}

export interface ChatResponse {
  answer: string
  sources: SourceDocument[]
  rewritten_query: string
  retrieval_scores: Record<string, number>
  latency_ms: number
  run_id?: string
}

export interface IngestResponse {
  status: string
  document_id: string
  chunks_created: number
  filename: string
  message: string
}

export interface EvalMetrics {
  faithfulness: number
  answer_relevancy: number
  context_precision: number
  context_recall: number
  answer_correctness: number
}

export interface EvalRun {
  run_id: string
  metrics: EvalMetrics
  sample_count: number
  duration_seconds: number
  timestamp: string
}

export interface CollectionInfo {
  name: string
  vectors_count: number
  status: string
}

// ── API calls ──────────────────────────────────────────────────────────────────

export const medragApi = {
  // System
  health: () => api.get<{ status: string }>('/health'),
  collectionInfo: () => api.get<CollectionInfo>('/collection'),

  // Ingestion
  ingestDocument: (file: File, strategy: 'semantic' | 'recursive' = 'semantic') => {
    const form = new FormData()
    form.append('file', file)
    return api.post<IngestResponse>(`/ingest?strategy=${strategy}`, form, {
      headers: { 'Content-Type': 'multipart/form-data' },
    })
  },

  // Chat
  chat: (query: string, topK = 5) =>
    api.post<ChatResponse>('/chat', { query, top_k: topK, conversation_history: [] }),

  // Eval
  generateDataset: (nSamples = 20) =>
    api.post(`/eval/generate-dataset?n_samples=${nSamples}`),

  runEval: (sampleSize = 20) =>
    api.post<EvalRun>('/eval/run', { dataset_name: 'medrag_golden_fr', sample_size: sampleSize }),

  evalHistory: () => api.get<EvalRun[]>('/eval/history'),
}

export default medragApi
