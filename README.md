# 🚨 Emergency Call Analyzer (ManoDhvani)

[![Python](https://img.shields.io/badge/Python-3.12-blue.svg)](https://python.org)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.104-green.svg)](https://fastapi.tiangolo.com)
[![Next.js](https://img.shields.io/badge/Next.js-14-black.svg)](https://nextjs.org)
[![MongoDB](https://img.shields.io/badge/MongoDB-7.0-green.svg)](https://mongodb.com)
[![License](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

**AI-powered pipeline that transforms emergency call recordings/live calls into comprehensive incident reports with speaker identification, emotion analysis, background audio detection, and automated urgency type and level categorization.**

Built with **FastAPI** (Python) backend, **Next.js 14** frontend, and **MongoDB** for data persistence.

## 📋 Table of Contents

- [Features](#-features)
- [Architecture](#-architecture)
- [Tech Stack](#-tech-stack)
- [Quick Start](#-quick-start)
- [API Documentation](#-api-documentation)
- [Model Details](#-model-details)
- [Screenshots](#-screenshots)
- [Contributing](#-contributing)

## ✨ Features

| Feature | Description | Technology |
|---------|-------------|------------|
| **🎙️ Speaker Diarization** | Separates multiple speakers with timestamps | PyAnnote 3.1 |
| **😊 Emotion Detection** | Real-time emotion analysis per speaker chunk | Custom CNN + BiLSTM (RAVDESS) |
| **🔊 Background Event Detection** | Identifies sirens, gunshots, alarms, crying | YAMNet (TensorFlow Hub) |
| **🗣️ Speech-to-Text** | Multi-language transcription | Google Cloud Speech API |
| **🏷️ Incident Classification** | Automated categorization and urgency scoring | Gemma-3 4B (Ollama) |
| **📄 PDF Report Generation** | One-click comprehensive incident reports | WeasyPrint |
| **💾 Data Persistence** | Secure storage of calls and analysis | MongoDB |
| **🌐 Modern Web Interface** | Responsive upload and results dashboard | Next.js 14 + Tailwind CSS |

## 🏗 Architecture

```mermaid
flowchart TB
    subgraph "Frontend Layer"
        UI[Next.js 14 Interface]
        Upload[File Upload Component]
        Results[Results Dashboard]
        PDF[PDF Viewer]
    end
    
    subgraph "API Layer"
        FastAPI[FastAPI Backend]
        UploadEP[Upload Endpoint]
        ResultEP[Result Endpoint]
        PDFEP[PDF Endpoint]
    end
    
    subgraph "AI Processing Pipeline"
        Diarization[PyAnnote 3.1<br/>Speaker Separation]
        Emotion[Custom CNN+BiLSTM<br/>Emotion Analysis]
        Events[YAMNet<br/>Audio Event Detection]
        STT[Google Cloud STT<br/>Speech Recognition]
        LLM[Gemma-3 4B<br/>Incident Classification]
    end
    
    subgraph "Storage Layer"
        MongoDB[(MongoDB<br/>Call Records)]
        FileSystem[File System<br/>Audio & PDFs]
    end
    
    UI --> Upload_EP
    Upload_EP --> Diarization
    Upload_EP --> Emotion
    Upload_EP --> Events
    Upload_EP --> STT
    
    Diarization --> LLM
    Emotion --> LLM
    Events --> LLM
    STT --> LLM
    
    LLM --> MongoDB
    LLM --> FileSystem
    
    Results --> Result_EP
    PDF --> PDF_EP
    
    Result_EP --> MongoDB
    PDF_EP --> FileSystem
```

## 🛠 Tech Stack

### Backend
- **Framework**: FastAPI 0.104+
- **Language**: Python 3.12, JavaScript, TypeScript
- **AI/ML**: PyAnnote, TensorFlow, Custom Keras Models
- **LLM**: Ollama (Gemma-3 4B)
- **ASR**: Google Cloud Speech Recognition
- **PDF**: WeasyPrint
- **Database**: MongoDB

### Frontend
- **Framework**: Next.js 14
- **Language**: TypeScript
- **Styling**: Tailwind CSS
- **Components**: shadcn/ui
- **State Management**: React Hooks

### Infrastructure
- **Package Management**: npm
- **Development**: Hot reload, TypeScript

## 🚀 Quick Start

### Prerequisites

- Python 3.12+
- Node.js 18+
- MongoDB (local or Atlas)
- Ollama installed
- Google Cloud Speech API credentials

### 1. Clone Repository

```bash
git clone https://github.com/V47VANSH/ManoDhvani.git
cd ManoDhvani
```

### 2. Backend Setup

```bash

# Create virtual environment
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Environment variables
cp .env.example .env
# Edit .env with your configurations:
# HF_TOKEN=your_huggingface_token
# GOOGLE_APPLICATION_CREDENTIALS=path/to/credentials.json
# MONGODB_URI=mongodb://localhost:27017/manodhvani
# OLLAMA_BASE_URL=http://localhost:11434
```

### 3. Start Ollama with Gemma

```bash
# Install and start Ollama (if not already installed)
curl -fsSL https://ollama.ai/install.sh | sh

# Pull Gemma-3 4B model
ollama pull gemma3:4b

# Start Ollama server
ollama serve
```

### 4. Start Backend Server

```bash
uvicorn main:app --reload --port 8000
```

Backend will be available at `http://localhost:8000`

### 5. Frontend Setup

```bash
cd ../frontend-next

# Install dependencies
npm i

# Start development server
npm run dev
```

Frontend will be available at `http://localhost:3000`

### 6. Upload/Live record Your First Emergency Call

1. Navigate to `http://localhost:3000`
2. Upload a `.wav` audio file or start live recording, when finished press upload/analyze, stop recording (if live)
3. Wait for processing (1-3 minutes depending on file size)
4. View results and download PDF report


## 📚 API Documentation

### Endpoints

| Method | Endpoint | Description | Request | Response |
|--------|----------|-------------|---------|----------|
| `POST` | `/upload` | Upload audio file for analysis | `multipart/form-data` | `{"call_id": "uuid"}` |
| `GET` | `/result/{call_id}` | Get analysis results | - | Complete analysis JSON |
| `GET` | `/report/pdf/{call_id}` | Download PDF report | - | PDF file stream |
| `GET` | `/health` | Health check | - | `{"status": "healthy"}` |

### Sample Response (`/result/{call_id}`)

```json
{
  "call_id": "550e8400-e29b-41d4-a716-446655440000",
  "timestamp": "2024-01-15T10:30:00Z",
  "diarization": {
    "speakers": ["SPEAKER_00", "SPEAKER_01"],
    "segments": [
      {
        "speaker": "SPEAKER_00",
        "start": 0.0,
        "end": 3.5,
        "text": "Hello, this is emergency services"
      }
    ]
  },
  "emotions": {
    "SPEAKER_00": [
      {
        "start": 0.0,
        "end": 3.5,
        "emotion": "Neutral",
        "confidence": 0.85
      }
    ]
  },
  "audio_events": [
    {
      "event": "siren",
      "confidence": 0.92,
      "timestamp": 15.3
    }
  ],
  "incident_classification": {
    "category": "Medical Emergency",
    "urgency": "HIGH",
    "summary": "Cardiac arrest reported with ambulance dispatched",
    "details": "Caller reports unresponsive person, CPR in progress, at the location : xyz"
  }
}
```

## 🧠 Model Details

### Emotion Detection Model

- **Architecture**: CNN + BiLSTM
- **Input**: MFCC features (130 x 120)
- **Output Classes**: Angry, Disgust, Fear, Happy, Neutral, Sad, Surprise, Calm
- **Performance**: 85% macro-F1 on RAVDESS dataset
- **File**: `models/ravdess_final_model.h5`

### Background Event Detection

- **Model**: YAMNet (pre-trained on AudioSet)
- **Events Detected**: 
  - Emergency sounds: siren, gunshot, explosion, alarm
  - Human sounds: crying, screaming, shouting
  - Environmental: fire, breaking glass, car crash

### LLM Classification Prompt

The Gemma-3 4B model uses a structured prompt that:

1. **Analyzes** transcript content for emergency keywords
2. **Considers** emotional state progression
3. **Factors** background audio events
4. **Applies** urgency escalation rules:
   - High-confidence emergency sounds (≥0.7) → HIGH urgency
   - Sustained fear/panic emotions (≥2s) → MEDIUM+ urgency  
   - Explicit distress keywords → Immediate escalation

## 📸 Screenshots

### Upload Interface
![Upload Interface](assets/upload-interface.png)

### Analysis Results
![Analysis](assets/websiteHome.jpg)

### PDF Report Sample
![PDF Report](assets/pdf-report-sample.png)

## 🤝 Contributing

We welcome contributions! Please follow these steps:

1. **Fork** the repository
2. **Create** a feature branch (`git checkout -b feature/amazing-feature`)
3. **Commit** your changes (`git commit -m 'Add amazing feature'`)
4. **Push** to the branch (`git push origin feature/amazing-feature`)
5. **Open** a Pull Request

### Development Guidelines

- Run `black` and `ruff` for Python code formatting
- Use `prettier` for frontend code formatting
- Write tests for new features
- Update documentation as needed
- Follow conventional commit messages

### Setting up Development Environment

```bash
# Backend linting
cd ManoDhvani
uv run main.py

# Frontend linting  
cd frontend-next
npm run i && npm run dev
```

## 🙏 Acknowledgments

- **PyAnnote** team for speaker diarization
- **Google Cloud** for Speech-to-Text API
- **TensorFlow Hub** for YAMNet model
- **Ollama** for local LLM inference
- **RAVDESS** dataset for emotion model training


<div align="center">
  <strong>Built with ❤️ for emergency responders worldwide</strong>
</div>
