'use client';

interface UrgencyAnalysisProps {
  urgencyLevel: string;
  category: string;
  percentage: number;
}

export default function UrgencyAnalysis({ urgencyLevel, category, percentage }: UrgencyAnalysisProps) {
  const getUrgencyColor = (level: string) => {
    const colors: Record<string, { bg: string, text: string, bar: string }> = {
      'High': { bg: 'bg-red-50', text: 'text-red-600', bar: 'bg-red-500' },
      'Medium': { bg: 'bg-yellow-50', text: 'text-yellow-600', bar: 'bg-yellow-500' },
      'Low': { bg: 'bg-green-50', text: 'text-green-600', bar: 'bg-green-500' }
    };
    return colors[level] || { bg: 'bg-gray-50', text: 'text-gray-600', bar: 'bg-gray-500' };
  };

  const urgencyColors = getUrgencyColor(urgencyLevel);

  const getCategoryIcon = (category: string) => {
    const icons: Record<string, string> = {
      'Medical Emergency': '🏥',
      'Fire Emergency': '🔥',
      'Police Emergency': '👮',
      'Traffic Emergency': '🚗',
      'Natural Disaster': '🌪️'
    };
    return icons[category] || '🚨';
  };

  return (
    <div className="bg-white dark:bg-gray-800 shadow sm:rounded-lg">
      <div className="px-4 py-5 sm:p-6">
        <h3 className="text-lg font-medium text-gray-900 dark:text-white mb-4">
          ⚡ Emergency Insights
        </h3>
        
        <div className="space-y-4">
          <div>
            <div className="flex items-center justify-between mb-2">
              <span className="text-sm font-medium text-gray-700 dark:text-gray-300">
                Emergency Category
              </span>
            </div>
            <div className="flex items-center space-x-2">
              <span className="text-lg">{getCategoryIcon(category)}</span>
              <span className="text-sm text-gray-900 dark:text-white font-medium">
                {category}
              </span>
            </div>
          </div>

          <div>
            <div className="flex items-center justify-between mb-2">
              <span className="text-sm font-medium text-gray-700 dark:text-gray-300">
                Urgency Level
              </span>
              <span className={`text-sm font-medium ${urgencyColors.text}`}>
                {percentage.toFixed(1)}%
              </span>
            </div>
            
            <div className={`inline-flex items-center px-3 py-1 rounded-full text-sm font-medium ${urgencyColors.bg} ${urgencyColors.text} mb-3`}>
              🚨 {urgencyLevel}
            </div>
            
            <div className="w-full bg-gray-200 rounded-full h-3">
              <div 
                className={`${urgencyColors.bar} h-3 rounded-full transition-all duration-500 flex items-center justify-end pr-2`}
                style={{ width: `${percentage}%` }}
              >
                {percentage > 20 && (
                  <span className="text-xs text-white font-medium">
                    {percentage.toFixed(0)}%
                  </span>
                )}
              </div>
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}
