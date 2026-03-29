import { useState, useCallback } from 'react'
import { useDropzone } from 'react-dropzone'
import medragApi, { IngestResponse, CollectionInfo } from '../api/client'
import clsx from 'clsx'
import { useEffect } from 'react'

interface UploadResult {
  filename: string
  status: 'success' | 'error'
  message: string
  chunks?: number
}

export default function IngestPage() {
  const [results, setResults] = useState<UploadResult[]>([])
  const [uploading, setUploading] = useState(false)
  const [strategy, setStrategy] = useState<'semantic' | 'recursive'>('semantic')
  const [collection, setCollection] = useState<CollectionInfo | null>(null)

  useEffect(() => {
    medragApi.collectionInfo().then(r => setCollection(r.data)).catch(() => {})
  }, [results])

  const onDrop = useCallback(async (files: File[]) => {
    if (!files.length) return
    setUploading(true)
    const batch: UploadResult[] = []

    for (const file of files) {
      try {
        const { data } = await medragApi.ingestDocument(file, strategy)
        batch.push({ filename: file.name, status: 'success', message: data.message, chunks: data.chunks_created })
      } catch (err: any) {
        batch.push({ filename: file.name, status: 'error', message: err?.response?.data?.detail || 'Erreur inconnue' })
      }
    }

    setResults(prev => [...batch, ...prev])
    setUploading(false)
  }, [strategy])

  const { getRootProps, getInputProps, isDragActive } = useDropzone({
    onDrop,
    accept: { 'application/pdf': ['.pdf'], 'application/vnd.openxmlformats-officedocument.wordprocessingml.document': ['.docx'] },
    multiple: true,
    disabled: uploading,
  })

  return (
    <div className="p-6 max-w-3xl mx-auto">
      <div className="mb-6">
        <h1 className="text-2xl font-semibold text-gray-900">Documents médicaux</h1>
        <p className="text-gray-500 text-sm mt-1">Ingérez des PDF ou DOCX pour alimenter la base de connaissance</p>
      </div>

      {/* Collection stats */}
      {collection && (
        <div className="card p-4 mb-6 flex items-center gap-4">
          <div className="w-10 h-10 rounded-full bg-medical-50 flex items-center justify-center text-medical-600 text-lg">🗄️</div>
          <div>
            <p className="font-medium text-gray-900">{collection.name}</p>
            <p className="text-sm text-gray-500">{collection.vectors_count.toLocaleString()} vecteurs indexés</p>
          </div>
          <span className={clsx('badge ml-auto', collection.status === 'green' ? 'bg-green-100 text-green-700' : 'bg-yellow-100 text-yellow-700')}>
            {collection.status}
          </span>
        </div>
      )}

      {/* Strategy selector */}
      <div className="card p-4 mb-4">
        <p className="text-sm font-medium text-gray-700 mb-3">Stratégie de chunking</p>
        <div className="flex gap-3">
          {(['semantic', 'recursive'] as const).map(s => (
            <button
              key={s}
              onClick={() => setStrategy(s)}
              className={clsx(
                'flex-1 py-2 px-4 rounded-lg border text-sm font-medium transition-colors',
                strategy === s ? 'bg-primary-600 text-white border-primary-600' : 'bg-white text-gray-600 border-gray-200 hover:border-primary-300'
              )}
            >
              {s === 'semantic' ? '🧠 Sémantique (recommandé)' : '✂️ Récursif'}
            </button>
          ))}
        </div>
        <p className="text-xs text-gray-400 mt-2">
          {strategy === 'semantic'
            ? 'Détecte les sections médicales françaises avant de découper — meilleure cohérence contextuelle.'
            : 'Découpage fixe par nombre de caractères — rapide et fiable.'}
        </p>
      </div>

      {/* Dropzone */}
      <div
        {...getRootProps()}
        className={clsx(
          'border-2 border-dashed rounded-xl p-10 text-center cursor-pointer transition-colors mb-6',
          isDragActive ? 'border-primary-400 bg-primary-50' : 'border-gray-200 hover:border-primary-300 hover:bg-gray-50',
          uploading && 'opacity-50 cursor-not-allowed'
        )}
      >
        <input {...getInputProps()} />
        {uploading ? (
          <div className="flex flex-col items-center gap-3">
            <div className="w-8 h-8 border-2 border-primary-600 border-t-transparent rounded-full animate-spin" />
            <p className="text-sm text-gray-500">Ingestion en cours...</p>
          </div>
        ) : (
          <div className="flex flex-col items-center gap-3">
            <span className="text-4xl">📂</span>
            <p className="font-medium text-gray-700">
              {isDragActive ? 'Déposez vos fichiers ici' : 'Glissez vos documents ou cliquez pour parcourir'}
            </p>
            <p className="text-xs text-gray-400">PDF, DOCX — plusieurs fichiers acceptés</p>
          </div>
        )}
      </div>

      {/* Results */}
      {results.length > 0 && (
        <div className="space-y-2">
          <p className="text-sm font-medium text-gray-700">Résultats</p>
          {results.map((r, i) => (
            <div key={i} className={clsx('card p-3 flex items-start gap-3', r.status === 'error' && 'border-red-100')}>
              <span className="text-lg">{r.status === 'success' ? '✅' : '❌'}</span>
              <div className="flex-1 min-w-0">
                <p className="text-sm font-medium text-gray-900 truncate">{r.filename}</p>
                <p className="text-xs text-gray-500 mt-0.5">{r.message}</p>
              </div>
              {r.chunks && (
                <span className="badge bg-primary-100 text-primary-700">{r.chunks} chunks</span>
              )}
            </div>
          ))}
        </div>
      )}
    </div>
  )
}
