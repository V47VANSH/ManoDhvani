'use client';

import { API_BASE_URL } from '@/services/api';

import { useState } from 'react';

export default function Settings() {
  const [settings, setSettings] = useState({
    autoSave: true,
    debugMode: false,
    apiEndpoint: API_BASE_URL,
    confidenceThreshold: 0.7,
  });

  const handleSettingChange = (key: string, value: boolean | string | number) => {
    setSettings(prev => ({ ...prev, [key]: value }));
  };

  return (
    <div className="space-y-6">
      <div className="border-b border-gray-200 pb-5">
        <h1 className="text-3xl font-bold text-gray-900 dark:text-white">
          ⚙️ Settings
        </h1>
        <p className="mt-2 text-sm text-gray-500 dark:text-gray-400">
          Configure your emergency analyzer preferences
        </p>
      </div>

      <div className="bg-white dark:bg-gray-800 shadow sm:rounded-lg">
        <div className="px-4 py-5 sm:p-6">
          <div className="space-y-6">
            <div className="flex items-center justify-between">
              <div>
                <label className="text-base font-medium text-gray-900 dark:text-white">
                  Auto Save Results
                </label>
                <p className="text-sm text-gray-500 dark:text-gray-400">
                  Automatically save analysis results to history
                </p>
              </div>
              <input
                type="checkbox"
                checked={settings.autoSave}
                onChange={(e) => handleSettingChange('autoSave', e.target.checked)}
                className="h-4 w-4 text-red-600 focus:ring-red-500 border-gray-300 rounded"
              />
            </div>

            <div className="flex items-center justify-between">
              <div>
                <label className="text-base font-medium text-gray-900 dark:text-white">
                  Debug Mode
                </label>
                <p className="text-sm text-gray-500 dark:text-gray-400">
                  Show detailed processing information
                </p>
              </div>
              <input
                type="checkbox"
                checked={settings.debugMode}
                onChange={(e) => handleSettingChange('debugMode', e.target.checked)}
                className="h-4 w-4 text-red-600 focus:ring-red-500 border-gray-300 rounded"
              />
            </div>

            <div>
              <label className="block text-sm font-medium text-gray-700 dark:text-gray-300">
                API Endpoint
              </label>
              <input
                type="text"
                value={settings.apiEndpoint}
                onChange={(e) => handleSettingChange('apiEndpoint', e.target.value)}
                className="mt-1 block w-full border-gray-300 rounded-md shadow-sm focus:ring-red-500 focus:border-red-500 sm:text-sm dark:bg-gray-700 dark:border-gray-600 dark:text-white"
              />
            </div>

            <div>
              <label className="block text-sm font-medium text-gray-700 dark:text-gray-300">
                Confidence Threshold
              </label>
              <input
                type="range"
                min="0"
                max="1"
                step="0.1"
                value={settings.confidenceThreshold}
                onChange={(e) => handleSettingChange('confidenceThreshold', parseFloat(e.target.value))}
                className="mt-1 block w-full"
              />
              <span className="text-sm text-gray-500">{settings.confidenceThreshold}</span>
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}
