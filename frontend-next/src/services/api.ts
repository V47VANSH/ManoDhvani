const API_BASE_URL = process.env.NEXT_PUBLIC_API_URL || 'http://localhost:8000';

class ApiService {
  private baseUrl: string;

  constructor(baseUrl: string = API_BASE_URL) {
    this.baseUrl = baseUrl;
  }

  async testConnection() {
    const response = await fetch(`${this.baseUrl}/test`);
    if (!response.ok) {
      throw new Error('Failed to connect to API');
    }
    return response.json();
  }

  async analyzeAudio(audioFile: File) {
    const formData = new FormData();
    formData.append('audio', audioFile);

    const response = await fetch(`${this.baseUrl}/analyze`, {
      method: 'POST',
      body: formData,
    });

    if (!response.ok) {
      const errorData = await response.json();
      throw new Error(errorData.detail || 'Failed to analyze audio');
    }

    return response.json();
  }

  async getLogs() {
    const response = await fetch(`${this.baseUrl}/logs`);
    if (!response.ok) {
      throw new Error('Failed to fetch logs');
    }
    
    const data = await response.json();
    return data.logs || [];
  }
}

export const apiService = new ApiService();
