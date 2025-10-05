'use client';

import { API_BASE_URL, WS_BASE_URL, type FullReport } from '@/services/api';

import { useState, useRef } from 'react';

// One message from /ws/live-recording.
interface LiveChunk {
  chunk: number;
  timestamp: string;
  transcript: string;
  emotion: string;
  confidence: number;
  emotion_probs: Record<string, number>;
}
import EmergencyCallReport from '@/components/Emergency_report';
import NewReport from '@/components/NewReport';
import EmotionAnalysis from '@/components/EmotionAnalysis';
import TranscriptDisplay from '@/components/TranscriptDisplay';

export default function Test() {
 
  const [isRunning, setIsRunning] = useState(false);
  const [selectedFile, setSelectedFile] = useState<File | null>(null);
  const [liveMessages, setLiveMessages] = useState<string[]>([]);
  const [liveResult, setLiveResult] = useState<LiveChunk | null>(null);
  const [isRecording, setIsRecording] = useState(false);
  const [uploadResults, setUploadResults] = useState<FullReport | null>(null);
  const [uploadError, setUploadError] = useState<string | null>(null);
  const wsRef = useRef<WebSocket | null>(null);
  const mediaRecorderRef = useRef<MediaRecorder | null>(null);
  const streamRef = useRef<MediaStream | null>(null);


  const handleFileChange = (event: React.ChangeEvent<HTMLInputElement>) => {
    setSelectedFile(event.target.files?.[0] || null);
  };

  const uploadAudioFile = async () => {
    if (!selectedFile) return;
    setIsRunning(true);
    try {
      const formData = new FormData();
      formData.append('file', selectedFile);
      
      const response = await fetch(`${API_BASE_URL}/upload-audio`, {
        method: 'POST',
        body: formData,
      });
      
      if (!response.ok) throw new Error('Upload failed');
      
      const result: FullReport = await response.json();
      setUploadResults(result);
      setUploadError(null);
    } catch (error) {
      setUploadResults(null);
      setUploadError(error instanceof Error ? error.message : 'Upload failed');
    } finally {
      setIsRunning(false);
    }
  };

  const startLiveRecording = async () => {
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ 
        audio: { 
          sampleRate: 16000,
          channelCount: 1,
          echoCancellation: true,
          noiseSuppression: true
        } 
      });
      
      streamRef.current = stream;
      setIsRecording(true);
      setLiveMessages([]);
      
      // Initialize WebSocket
      wsRef.current = new WebSocket(`${WS_BASE_URL}/ws/live-recording`);
      
      wsRef.current.onopen = () => {
        console.log('WebSocket connected');
      };
      
      wsRef.current.onmessage = (event) => {
        const data = JSON.parse(event.data);
        setLiveMessages((prev) => [...prev, `${data.timestamp}: ${data.transcript} [${data.emotion}]`]);
        setLiveResult(data);
      };
      
      wsRef.current.onerror = (error) => {
        console.error('WebSocket error:', error);
        setLiveMessages((prev) => [...prev, 'WebSocket connection error']);
      };
      
      // Setup MediaRecorder to send audio chunks
      const mediaRecorder = new MediaRecorder(stream, {
        mimeType: 'audio/webm;codecs=opus'
      });
      
      mediaRecorderRef.current = mediaRecorder;
      
      mediaRecorder.ondataavailable = async (event) => {
        if (event.data.size > 0 && wsRef.current?.readyState === WebSocket.OPEN) {
          const reader = new FileReader();
          reader.onloadend = () => {
            const base64Audio = (reader.result as string).split(',')[1];
            wsRef.current?.send(JSON.stringify({
              type: 'audio_chunk',
              data: base64Audio
            }));
          };
          reader.readAsDataURL(event.data);
        }
      };
      
      mediaRecorder.start(5000); // Send chunks every 5 seconds
      
    } catch (error) {
      console.error('Error accessing microphone:', error);
      setLiveMessages(['Error: Could not access microphone']);
    }
  };

  const stopLiveRecording = () => {
    setIsRecording(false);
    
    if (mediaRecorderRef.current) {
      mediaRecorderRef.current.stop();
    }
    
    if (streamRef.current) {
      streamRef.current.getTracks().forEach(track => track.stop());
    }
    
    if (wsRef.current) {
      wsRef.current.close();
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
          <h2 className="text-lg font-medium text-gray-900 dark:text-white mb-4">
            Audio Analysis
          </h2>
          
          <div className="space-y-4">
            <div>
              <label htmlFor="audioFile" className="block text-sm font-medium text-gray-700 dark:text-gray-300">
                Upload Audio File:
              </label>
              <div className="mt-1 flex items-center space-x-2">
                <input
                  id="audioFile"
                  type="file"
                  accept="audio/*"
                  onChange={handleFileChange}
                  className="block w-full text-sm text-gray-900 border-gray-300 rounded-md shadow-sm focus:ring-red-500 focus:border-red-500 dark:bg-gray-700 dark:border-gray-600 dark:text-white"
                />
                <button
                  onClick={uploadAudioFile}
                  disabled={!selectedFile || isRunning}
                  className="px-4 py-2 border border-transparent rounded-md shadow-sm text-sm font-medium text-white bg-blue-600 hover:bg-blue-700 focus:outline-none focus:ring-2 focus:ring-offset-2 focus:ring-blue-500 disabled:opacity-50"
                >
                  {isRunning ? 'Processing...' : 'Upload & Analyze'}
                </button>
              </div>
            </div>

            <div className="border-t pt-4">
              <label className="block text-sm font-medium text-gray-700 dark:text-gray-300 mb-2">
                Live Recording:
              </label>
              <div className="flex space-x-2">
                <button
                  onClick={startLiveRecording}
                  disabled={isRecording}
                  className="flex-1 py-2 px-4 border border-transparent rounded-md shadow-sm text-sm font-medium text-white bg-green-600 hover:bg-green-700 focus:outline-none focus:ring-2 focus:ring-offset-2 focus:ring-green-500 disabled:opacity-50"
                >
                  {isRecording ? '🎤 Recording...' : '🎤 Start Live Recording'}
                </button>
                <button
                  onClick={stopLiveRecording}
                  disabled={!isRecording}
                  className="flex-1 py-2 px-4 border border-transparent rounded-md shadow-sm text-sm font-medium text-white bg-red-600 hover:bg-red-700 focus:outline-none focus:ring-2 focus:ring-offset-2 focus:ring-red-500 disabled:opacity-50"
                >
                  ⏹️ Stop Recording
                </button>
              </div>
            </div>
          </div>

          {uploadError && (
            <div
              role="alert"
              className="mt-6 rounded-md border border-red-200 bg-red-50 p-4 text-sm text-red-800"
            >
              <strong className="font-medium">Upload failed.</strong> {uploadError}
            </div>
          )}

          {uploadResults && (
            <div className="mt-6">
              <EmergencyCallReport
                call_sid={uploadResults.call_sid}
                timestamp={uploadResults.timestamp}
                name={uploadResults.name}
                transcript={uploadResults.transcript}
                majorEmotion={uploadResults.emotion}
                emotionProbs={uploadResults.emotion_probs}
                confidence={uploadResults.emotion_confidence}
                category={uploadResults.category}
                urgency={uploadResults.urgency}
                status={uploadResults.status}
                audioUrl={uploadResults.media?.audio ?? null}
                waveformUrl={uploadResults.media?.waveform ?? null}
                spectrogramUrl={uploadResults.media?.spectrogram ?? null}
                attendedBy={uploadResults.attended_by}
                segments={uploadResults.segments}
                summary={uploadResults.summary}
                warnings={uploadResults.warnings}
              />
            </div>
          )}

          {uploadResults?.segments && uploadResults.segments.length > 0 && (
            <div className="mt-6">
              <NewReport
                call_sid={uploadResults.call_sid}
                timestamp={uploadResults.timestamp ?? undefined}
                from_no={uploadResults.from_no ?? undefined}
                segments={uploadResults.segments}
                events={uploadResults.events}
              />
            </div>
          )}

          {liveResult && (
            <div className="mt-6">
              <h3 className="text-lg font-medium text-gray-900 dark:text-white mb-3">
                Latest Live Chunk (#{liveResult.chunk})
              </h3>
              <div className="grid gap-4 md:grid-cols-2">
                <TranscriptDisplay
                  transcript={liveResult.transcript}
                  isLoading={false}
                  isLive
                />
                <EmotionAnalysis
                  emotion={liveResult.emotion}
                  confidence={liveResult.confidence}
                  emotionProbs={liveResult.emotion_probs}
                />
              </div>
            </div>
          )}

          {liveMessages.length > 0 && (
            <div className="mt-6">
              <h3 className="text-lg font-medium text-gray-900 dark:text-white mb-3">
                Live Transcription & Emotion Analysis
              </h3>
              <div className="bg-gray-100 dark:bg-gray-700 p-4 rounded-md text-sm max-h-60 overflow-auto">
                {liveMessages.map((msg, i) => (
                  <div key={i} className="mb-2 p-2 bg-white dark:bg-gray-600 rounded">
                    {msg}
                  </div>
                ))}
              </div>
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
