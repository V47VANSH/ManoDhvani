'use client';

import { useState, useEffect, useRef } from 'react';
import AudioUpload from '@/components/AudioUpload';
import EmotionAnalysis from '@/components/EmotionAnalysis';
import TranscriptDisplay from '@/components/TranscriptDisplay';
import UrgencyAnalysis from '@/components/UrgencyAnalysis';
import { api, API_BASE_URL, WS_BASE_URL, type FullReport } from '@/services/api';

interface LiveCall {
  call_sid: string;
  from_number: string;
  to_number: string;
  transcript: string;
  emotion: string;
  confidence: number;
  emotion_probs: Record<string, number>;
  status: string;
  last_update?: string;
  start_time: string;
}

export default function Home() {
  const [analysisData, setAnalysisData] = useState<FullReport | null>(null);
  const [isProcessing, setIsProcessing] = useState(false);
  const [error, setError] = useState<string | null>(null);
  
  // Live calls state
  const [liveCalls, setLiveCalls] = useState<LiveCall[]>([]);
  const [selectedCall, setSelectedCall] = useState<LiveCall | null>(null);
  const [isConnectedToLive, setIsConnectedToLive] = useState(false);
  const wsRef = useRef<WebSocket | null>(null);

  // Update WebSocket connection with better message handling
  useEffect(() => {
    const connectToLiveCalls = () => {
      try {
        const ws = new WebSocket(`${WS_BASE_URL}/ws/live-calls`);
        wsRef.current = ws;

        ws.onopen = () => {
          console.log('Connected to live calls feed');
          setIsConnectedToLive(true);
          setError(null);
        };

        ws.onmessage = (event) => {
          try {
            const message = JSON.parse(event.data);
            console.log('Received WebSocket message:', message);
            
            if (message.type === 'active_calls') {
              setLiveCalls(message.calls);
            } else if (message.type === 'call_update') {
              const updatedCall = message.data;
              setLiveCalls(prev => {
                const existingIndex = prev.findIndex(call => call.call_sid === updatedCall.call_sid);
                if (existingIndex >= 0) {
                  const updated = [...prev];
                  updated[existingIndex] = { ...updated[existingIndex], ...updatedCall };
                  return updated;
                } else {
                  return [...prev, updatedCall];
                }
              });
              
              // Functional update, so this does not need selectedCall in the
              // effect's dependencies — having it there tore down and rebuilt
              // the socket every time the dispatcher clicked a different call.
              setSelectedCall(prev =>
                prev && prev.call_sid === updatedCall.call_sid
                  ? { ...prev, ...updatedCall }
                  : prev,
              );
            } else if (message.type === 'connection_status') {
              console.log('Connection status:', message);
              if (message.status === 'connected') {
                setError(null);
              }
            } else if (message.type === 'ping') {
              // Respond to ping with pong
              if (ws.readyState === WebSocket.OPEN) {
                ws.send(JSON.stringify({ type: 'pong', timestamp: new Date().toISOString() }));
              }
            }
          } catch (parseError) {
            console.error('Error parsing WebSocket message:', parseError);
          }
        };

        ws.onclose = (event) => {
          console.log('Disconnected from live calls feed. Code:', event.code, 'Reason:', event.reason);
          setIsConnectedToLive(false);
          // Attempt to reconnect after 3 seconds if not a manual close
          if (event.code !== 1000) {
            setTimeout(connectToLiveCalls, 3000);
          }
        };

        ws.onerror = (error) => {
          console.error('Live calls WebSocket error:', error);
          setIsConnectedToLive(false);
          setError('Cannot connect to live call service. Make sure the backend is running on port 8000.');
        };
      } catch (error) {
        console.error('Error creating WebSocket connection:', error);
        setIsConnectedToLive(false);
        setError('Failed to establish WebSocket connection');
      }
    };

    connectToLiveCalls();

    return () => {
      if (wsRef.current) {
        wsRef.current.close(1000); // Normal closure
      }
    };
  }, []);

  const handleAudioUpload = async (file: File) => {
    setIsProcessing(true);
    setError(null);
    
    try {
      const result = await api.analyzeAudio(file);
      setAnalysisData(result);
    } catch (err) {
      console.error('Error processing audio:', err);
      setError(err instanceof Error ? err.message : 'Failed to process audio');
    } finally {
      setIsProcessing(false);
    }
  };
  
  return (
    <div className="space-y-8">
      <div className="border-b border-gray-200 pb-5">
        <h1 className="text-3xl font-bold leading-6 text-gray-900 dark:text-white flex items-center">
          🚨 Emergency Call Analyzer
          {isConnectedToLive ? (
            <span className="ml-3 inline-flex items-center px-2.5 py-0.5 rounded-full text-xs font-medium bg-green-100 text-green-800">
              🟢 Live Connected
            </span>
          ) : (
            <span className="ml-3 inline-flex items-center px-2.5 py-0.5 rounded-full text-xs font-medium bg-red-100 text-red-800">
              🔴 Disconnected
            </span>
          )}
        </h1>
        <p className="mt-2 max-w-4xl text-sm text-gray-500 dark:text-gray-400">
          Monitor live emergency calls and analyze uploaded audio for emotion, urgency, and emergency category
        </p>
        
        {/* Test Controls */}
        <div className="mt-4 flex space-x-2">
          <button
            onClick={() => window.open(`${API_BASE_URL}/health`, '_blank')}
            className="inline-flex items-center px-3 py-2 border border-gray-300 text-sm leading-4 font-medium rounded-md text-gray-700 bg-white hover:bg-gray-50 focus:outline-none focus:ring-2 focus:ring-offset-2 focus:ring-blue-500"
          >
            🔍 Check Backend Status
          </button>
          <a
            href="/test"
            className="inline-flex items-center px-3 py-2 border border-purple-300 text-sm leading-4 font-medium rounded-md text-purple-700 bg-white hover:bg-purple-50 focus:outline-none focus:ring-2 focus:ring-offset-2 focus:ring-purple-500"
          >
            🧪 Test Page
          </a>
        </div>
      </div>

      {/* Connection Status Warning */}
      {!isConnectedToLive && (
        <div className="bg-yellow-50 border border-yellow-200 rounded-md p-4">
          <div className="flex">
            <div className="ml-3">
              <h3 className="text-sm font-medium text-yellow-800">
                Live Call Service Disconnected
              </h3>
              <div className="mt-2 text-sm text-yellow-700">
                Make sure the backend is reachable at {API_BASE_URL}. Connection will retry automatically.
              </div>
            </div>
          </div>
        </div>
      )}

      {/* Live Calls Section */}
      {liveCalls.length > 0 && (
        <div className="bg-red-50 border border-red-200 rounded-lg p-6">
          <h2 className="text-xl font-bold text-red-900 mb-4 flex items-center">
            🔴 Live Emergency Calls ({liveCalls.filter(call => call.status === 'active').length} active)
          </h2>
          
          <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
            {liveCalls.filter(call => call.status === 'active').map(call => (
              <div 
                key={call.call_sid}
                className={`bg-white border rounded-lg p-4 cursor-pointer transition-all ${
                  selectedCall?.call_sid === call.call_sid 
                    ? 'border-red-500 ring-2 ring-red-200' 
                    : 'border-gray-300 hover:border-red-300'
                }`}
                onClick={() => setSelectedCall(call)}
              >
                <div className="flex justify-between items-start mb-2">
                  <div className="text-sm font-medium text-gray-900">
                    📞 {call.from_number}
                  </div>
                  <div className="text-xs text-gray-500">
                    {call.last_update ? new Date(call.last_update).toLocaleTimeString() : 'Just started'}
                  </div>
                </div>
                
                {call.emotion && (
                  <div className="mb-2">
                    <span className="inline-flex items-center px-2 py-1 rounded-full text-xs font-medium bg-yellow-100 text-yellow-800">
                      😟 {call.emotion} ({Math.round(call.confidence * 100)}%)
                    </span>
                  </div>
                )}
                
                {call.transcript && (
                  <div className="text-sm text-gray-600 line-clamp-2">
                    &ldquo;{call.transcript.slice(-100)}&rdquo;
                  </div>
                )}
              </div>
            ))}
          </div>
        </div>
      )}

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
          
          {/* Show live call analysis or uploaded file analysis */}
          {selectedCall ? (
            <>
              <div className="bg-blue-50 border border-blue-200 rounded-lg p-4">
                <h3 className="text-lg font-medium text-blue-900 mb-2">
                  Live Call Analysis - {selectedCall.from_number}
                </h3>
                <div className="text-sm text-blue-700">
                  Call ID: {selectedCall.call_sid} | Started: {new Date(selectedCall.start_time).toLocaleString()}
                </div>
              </div>
              
              <EmotionAnalysis 
                emotion={selectedCall.emotion}
                confidence={selectedCall.confidence}
                emotionProbs={selectedCall.emotion_probs}
              />
            </>
          ) : analysisData && (
            <>
              <EmotionAnalysis
                emotion={analysisData.emotion}
                confidence={analysisData.emotion_confidence}
                emotionProbs={analysisData.emotion_probs}
              />
              <UrgencyAnalysis
                urgencyLevel={analysisData.urgency}
                category={analysisData.category}
                summary={analysisData.summary}
              />
            </>
          )}
        </div>

        <div>
          <TranscriptDisplay 
            transcript={
              selectedCall ? selectedCall.transcript : (analysisData?.transcript || '')
            } 
            isLoading={isProcessing}
            isLive={!!selectedCall}
          />
        </div>
      </div>
    </div>
  );
}
