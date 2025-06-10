'use client';

import { useState } from 'react';
import AudioUpload from '@/components/AudioUpload';
import EmotionAnalysis from '@/components/EmotionAnalysis';
import TranscriptDisplay from '@/components/TranscriptDisplay';
import UrgencyAnalysis from '@/components/UrgencyAnalysis';
import { apiService } from '@/services/api';

export default function Home() {
  const [audioFile, setAudioFile] = useState<File | null>(null);
  const [analysisData, setAnalysisData] = useState<any>(null);
  const [isProcessing, setIsProcessing] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const handleAudioUpload = async (file: File) => {
    setAudioFile(file);
    setIsProcessing(true);
    setError(null);
    
    try {
      const result = await apiService.analyzeAudio(file);
      setAnalysisData(result);
    } catch (error: any) {
      console.error('Error processing audio:', error);
      setError(error.message || 'Failed to process audio');
    } finally {
      setIsProcessing(false);
    }
  };

  return (
    <div className="space-y-8">
      <div className="border-b border-gray-200 pb-5">
        <h1 className="text-3xl font-bold leading-6 text-gray-900 dark:text-white flex items-center">
          🚨 Emergency Call Analyzer
        </h1>
        <p className="mt-2 max-w-4xl text-sm text-gray-500 dark:text-gray-400">
          Upload or record audio to analyze emotion, urgency, and emergency category
        </p>
      </div>

      {error && (
        <div className="bg-red-50 border border-red-200 rounded-md p-4">
          <div className="flex">
            <div className="ml-3">
              <h3 className="text-sm font-medium text-red-800">
                Error processing audio
              </h3>
              <div className="mt-2 text-sm text-red-700">
                {error}
              </div>
            </div>
          </div>
        </div>
      )}

      <div className="grid grid-cols-1 gap-8 lg:grid-cols-2">
        <div className="space-y-6">
          <AudioUpload onAudioUpload={handleAudioUpload} isProcessing={isProcessing} />
          
          {analysisData && (
            <>
              <EmotionAnalysis 
                emotion={analysisData.emotion}
                confidence={analysisData.confidence}
                emotionProbs={analysisData.emotion_probs}
              />
              <UrgencyAnalysis 
                urgencyLevel={analysisData.urgency_level}
                category={analysisData.category}
                percentage={analysisData.percentage}
              />
            </>
          )}
        </div>

        <div>
          <TranscriptDisplay 
            transcript={analysisData?.transcript || ''} 
            isLoading={isProcessing}
          />
        </div>
      </div>
    </div>
  );
}
