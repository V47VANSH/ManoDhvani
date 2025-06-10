'use client';

import { useState, useEffect } from 'react';
import { apiService } from '@/services/api';

export default function History() {
  const [logs, setLogs] = useState<Array<{
    filename: string;
    emotion: string;
    confidence: number;
    urgencyLevel: string;
    category: string;
    percentage: number;
    timestamp: string;
  }>>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    const fetchLogs = async () => {
      try {
        const data = await apiService.getLogs();
        setLogs(data);
      } catch (error: any) {
        console.error('Error fetching logs:', error);
        setError(error.message || 'Failed to fetch logs');
      } finally {
        setLoading(false);
      }
    };

    fetchLogs();
  }, []);

  if (loading) {
    return (
      <div className="space-y-6">
        <div className="animate-pulse">
          <div className="h-8 bg-gray-200 rounded w-1/4 mb-4"></div>
          <div className="space-y-3">
            <div className="h-16 bg-gray-200 rounded"></div>
            <div className="h-16 bg-gray-200 rounded"></div>
            <div className="h-16 bg-gray-200 rounded"></div>
          </div>
        </div>
      </div>
    );
  }

  if (error) {
    return (
      <div className="space-y-6">
        <div className="border-b border-gray-200 pb-5">
          <h1 className="text-3xl font-bold text-gray-900 dark:text-white">
            📃 Analysis History
          </h1>
        </div>
        <div className="bg-red-50 border border-red-200 rounded-md p-4">
          <p className="text-red-800">Error loading history: {error}</p>
        </div>
      </div>
    );
  }

  return (
    <div className="space-y-6">
      <div className="border-b border-gray-200 pb-5">
        <h1 className="text-3xl font-bold text-gray-900 dark:text-white">
          📃 Analysis History
        </h1>
        <p className="mt-2 text-sm text-gray-500 dark:text-gray-400">
          View past emergency call analyses
        </p>
      </div>

      <div className="bg-white dark:bg-gray-800 shadow overflow-hidden sm:rounded-md">
        <ul className="divide-y divide-gray-200 dark:divide-gray-700">
          {logs.length === 0 ? (
            <li className="px-6 py-4 text-center text-gray-500">
              No analysis history found
            </li>
          ) : (
            logs.map((log, index) => (
              <li key={index} className="px-6 py-4 hover:bg-gray-50 dark:hover:bg-gray-700">
                <div className="flex items-center justify-between">
                  <div>
                    <p className="text-sm font-medium text-gray-900 dark:text-white">
                      {log.filename || `Analysis ${index + 1}`}
                    </p>
                    <p className="text-sm text-gray-500 dark:text-gray-400">
                      {log.emotion} • {log.urgencyLevel} • {log.category}
                    </p>
                  </div>
                  <div className="text-sm text-gray-500 dark:text-gray-400">
                    {log.timestamp}
                  </div>
                </div>
              </li>
            ))
          )}
        </ul>
      </div>
    </div>
  );
}
