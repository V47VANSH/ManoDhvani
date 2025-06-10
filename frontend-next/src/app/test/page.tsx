'use client';

import { useState } from 'react';
import { apiService } from '@/services/api';

export default function Test() {
  const [testResults, setTestResults] = useState<any>(null);
  const [isRunning, setIsRunning] = useState(false);

  const runSystemTest = async () => {
    setIsRunning(true);
    try {
      const result = await apiService.testConnection();
      setTestResults(result);
    } catch (error) {
      setTestResults({ error: error instanceof Error ? error.message : 'An unknown error occurred' });
    } finally {
      setIsRunning(false);
    }
  };

  return (
    <div className="space-y-6">
      <div className="border-b border-gray-200 pb-5">
        <h1 className="text-3xl font-bold text-gray-900 dark:text-white">
          🧪 System Test
        </h1>
        <p className="mt-2 text-sm text-gray-500 dark:text-gray-400">
          Test system components and API connectivity
        </p>
      </div>

      <div className="bg-white dark:bg-gray-800 shadow sm:rounded-lg">
        <div className="px-4 py-5 sm:p-6">
          <button
            onClick={runSystemTest}
            disabled={isRunning}
            className="w-full flex justify-center py-2 px-4 border border-transparent rounded-md shadow-sm text-sm font-medium text-white bg-red-600 hover:bg-red-700 focus:outline-none focus:ring-2 focus:ring-offset-2 focus:ring-red-500 disabled:opacity-50"
          >
            {isRunning ? 'Running Tests...' : 'Run System Test'}
          </button>

          {testResults && (
            <div className="mt-6">
              <h3 className="text-lg font-medium text-gray-900 dark:text-white mb-3">
                Test Results
              </h3>
              <pre className="bg-gray-100 dark:bg-gray-700 p-4 rounded-md text-sm overflow-auto">
                {JSON.stringify(testResults, null, 2)}
              </pre>
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
