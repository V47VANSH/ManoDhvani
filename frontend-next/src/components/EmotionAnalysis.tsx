'use client';

interface EmotionAnalysisProps {
  emotion: string;
  confidence: number;
  emotionProbs?: Record<string, number>;
}

export default function EmotionAnalysis({ emotion, confidence, emotionProbs }: EmotionAnalysisProps) {
  const getEmotionColor = (emotion: string) => {
    const colors: Record<string, string> = {
      'Distressed': 'text-red-600 bg-red-50',
      'Anxious': 'text-orange-600 bg-orange-50',
      'Calm': 'text-green-600 bg-green-50',
      'Angry': 'text-red-800 bg-red-100',
      'Fearful': 'text-purple-600 bg-purple-50'
    };
    return colors[emotion] || 'text-gray-600 bg-gray-50';
  };

  return (
    <div className="bg-white dark:bg-gray-800 shadow sm:rounded-lg">
      <div className="px-4 py-5 sm:p-6">
        <h3 className="text-lg font-medium text-gray-900 dark:text-white mb-4">
          🤖 Emotion Detected
        </h3>
        
        <div className={`inline-flex items-center px-3 py-1 rounded-full text-sm font-medium ${getEmotionColor(emotion)}`}>
          {emotion}
        </div>
        
        <div className="mt-3">
          <div className="flex items-center justify-between text-sm">
            <span className="text-gray-500 dark:text-gray-400">Confidence</span>
            <span className="font-medium text-gray-900 dark:text-white">
              {(confidence * 100).toFixed(1)}%
            </span>
          </div>
          <div className="mt-1 w-full bg-gray-200 rounded-full h-2">
            <div 
              className="bg-blue-600 h-2 rounded-full transition-all duration-300"
              style={{ width: `${confidence * 100}%` }}
            ></div>
          </div>
        </div>

        {emotionProbs && (
          <div className="mt-4">
            <h4 className="text-sm font-medium text-gray-700 dark:text-gray-300 mb-2">
              Emotion Probabilities
            </h4>
            <div className="space-y-2">
              {Object.entries(emotionProbs).map(([emotionType, prob]) => (
                <div key={emotionType} className="flex items-center justify-between text-xs">
                  <span className="text-gray-600 dark:text-gray-400">{emotionType}</span>
                  <div className="flex items-center space-x-2">
                    <div className="w-16 bg-gray-200 rounded-full h-1">
                      <div 
                        className="bg-gray-600 h-1 rounded-full"
                        style={{ width: `${prob * 100}%` }}
                      ></div>
                    </div>
                    <span className="text-gray-500 min-w-[2rem]">
                      {(prob * 100).toFixed(0)}%
                    </span>
                  </div>
                </div>
              ))}
            </div>
          </div>
        )}
      </div>
    </div>
  );
}
