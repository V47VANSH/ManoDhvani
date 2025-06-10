'use client';

interface TranscriptDisplayProps {
  transcript: string;
  isLoading?: boolean;
}

export default function TranscriptDisplay({ transcript, isLoading }: TranscriptDisplayProps) {
  return (
    <div className="bg-white dark:bg-gray-800 shadow sm:rounded-lg h-fit">
      <div className="px-4 py-5 sm:p-6">
        <h3 className="text-lg font-medium text-gray-900 dark:text-white mb-4">
          📄 Transcript
        </h3>
        
        {isLoading ? (
          <div className="animate-pulse">
            <div className="h-4 bg-gray-200 rounded w-3/4 mb-2"></div>
            <div className="h-4 bg-gray-200 rounded w-1/2 mb-2"></div>
            <div className="h-4 bg-gray-200 rounded w-5/6"></div>
          </div>
        ) : (
          <div className="bg-gray-50 dark:bg-gray-700 rounded-lg p-4">
            <p className="text-sm text-gray-700 dark:text-gray-300 leading-relaxed whitespace-pre-wrap">
              {transcript || "No transcript available"}
            </p>
          </div>
        )}
        
        {transcript && (
          <div className="mt-4 flex justify-between items-center text-xs text-gray-500 dark:text-gray-400">
            <span>{transcript.split(' ').length} words</span>
            <span>{transcript.length} characters</span>
          </div>
        )}
      </div>
    </div>
  );
}
