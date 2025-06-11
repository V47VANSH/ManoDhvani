'use client';

interface ReportProps {
  result: {
    status: string;
    filename: string;
    transcript: string;
    emotion: string;
    confidence: number;
    emotion_probs: Record<string, number>;
    timestamp: string;
  };
}

export default function Report({ result }: ReportProps) {
  const { status, filename, transcript, emotion, confidence, emotion_probs, timestamp } = result;

  return (
    <div className="bg-white dark:bg-gray-800 shadow sm:rounded-lg p-6 space-y-4">
      <h3 className="text-lg font-medium text-gray-900 dark:text-white">Report</h3>
      
      <div className="text-sm text-gray-700 dark:text-gray-300 space-y-1">
        <div><span className="font-medium">Status:</span> {status}</div>
        <div><span className="font-medium">Filename:</span> {filename}</div>
        <div>
          <span className="font-medium">Timestamp:</span>{' '}
          {new Date(timestamp).toLocaleString()}
        </div>
      </div>

      <div>
        <h4 className="text-sm font-medium text-gray-700 dark:text-gray-300 mb-1">Transcript</h4>
        <div className="bg-gray-50 dark:bg-gray-700 rounded-lg p-3 text-sm text-gray-900 dark:text-gray-100 whitespace-pre-wrap max-h-40 overflow-auto">
          {transcript}
        </div>
      </div>

      <div>
        <h4 className="text-sm font-medium text-gray-700 dark:text-gray-300 mb-1">
          Emotion Detected
        </h4>
        <div className="inline-flex items-center px-3 py-1 rounded-full text-sm font-medium bg-blue-50 text-blue-600">
          {emotion} ({(confidence * 100).toFixed(1)}%)
        </div>
      </div>

      <div>
        <h4 className="text-sm font-medium text-gray-700 dark:text-gray-300 mb-2">
          Emotion Probabilities
        </h4>
        <div className="space-y-2">
          {Object.entries(emotion_probs).map(([emo, prob]) => (
            <div key={emo} className="flex items-center text-xs">
              <span className="w-16 text-gray-600 dark:text-gray-400">{emo}</span>
              <div className="flex-1 h-2 bg-gray-200 dark:bg-gray-600 rounded mx-2 overflow-hidden">
                <div
                  className="bg-green-600 h-2"
                  style={{ width: `${prob * 100}%` }}
                ></div>
              </div>
              <span className="min-w-[2rem] text-gray-500 dark:text-gray-400">
                {(prob * 100).toFixed(0)}%
              </span>
            </div>
          ))}
        </div>
      </div>
    </div>
  );
}
