'use client';

import { useEffect, useRef } from 'react';

interface TranscriptDisplayProps {
  transcript: string;
  isLoading?: boolean;
  isLive?: boolean;
}

export default function TranscriptDisplay({ transcript, isLoading = false, isLive = false }: TranscriptDisplayProps) {
  const transcriptRef = useRef<HTMLDivElement>(null);

  // Auto-scroll to bottom for live transcripts
  useEffect(() => {
    if (isLive && transcriptRef.current) {
      transcriptRef.current.scrollTop = transcriptRef.current.scrollHeight;
    }
  }, [transcript, isLive]);

  return (
    <div className="bg-white dark:bg-gray-800 shadow sm:rounded-lg">
      <div className="px-4 py-5 sm:p-6">
        <h3 className="text-lg font-medium text-gray-900 dark:text-white mb-4 flex items-center">
          📝 Transcript
          {isLive && (
            <span className="ml-2 inline-flex items-center px-2 py-1 rounded-full text-xs font-medium bg-red-100 text-red-800">
              🔴 LIVE
            </span>
          )}
        </h3>
        
        <div 
          ref={transcriptRef}
          className={`bg-gray-50 dark:bg-gray-700 rounded-md p-4 ${
            isLive ? 'max-h-96 overflow-y-auto' : 'min-h-32'
          }`}
        >
          {isLoading ? (
            <div className="flex items-center justify-center py-8">
              <div className="animate-spin rounded-full h-8 w-8 border-b-2 border-red-600"></div>
              <span className="ml-2 text-gray-600 dark:text-gray-300">Processing audio...</span>
            </div>
          ) : transcript ? (
            <p className="text-gray-800 dark:text-gray-200 leading-relaxed whitespace-pre-wrap">
              {transcript}
            </p>
          ) : (
            <p className="text-gray-500 dark:text-gray-400 italic">
              {isLive ? 'Waiting for live audio...' : 'No transcript available. Upload an audio file to generate a transcript.'}
            </p>
          )}
        </div>
        
        {transcript && (
          <div className="mt-4 text-sm text-gray-500 dark:text-gray-400">
            {isLive ? (
              `Live transcript • ${transcript.length} characters • Updates every 10 seconds`
            ) : (
              `Transcript length: ${transcript.length} characters`
            )}
          </div>
        )}
      </div>
    </div>
  );
}
