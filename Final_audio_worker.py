from whisper_transcriber import transcribe_audio
from whisper_transcriber import convert_audio_to_array
from emotion_classipfication import prediction_classification
from test_final import predict_emotion
from Audio_visualise import visualise_audio
# from background_form import detect_emergency_audio
# from test_final import predict_emotion  # no longer used
from diarization import run_diarization
from lang import classify_emergency
from datetime import datetime
from pymongo import MongoClient
from pydub import AudioSegment
import gridfs
from dotenv import load_dotenv
import os
from bson import ObjectId
import base64
import io
import librosa

load_dotenv(dotenv_path=".env.local")  # explicitly load from your file

mongo_uri = os.getenv("MONGO_URI")

client = MongoClient(mongo_uri)
db = client["emergency_calls"]
fs = gridfs.GridFS(db)
collection = db["call_reports"]

# def process_Completed_audio_file(audio_file_path: str, call_sid: str = None):
#     timestamp = datetime.now().strftime("%H-%M-%S / %d-%m-%y")
#     SID = call_sid
#     Name = SID + "-" + timestamp
#     y , sr = convert_audio_to_array(audio_file_path)
#     transcript_text = transcribe_audio(y , sr)
#     # transcript_text = transcribe_audio(audio_file_path)
#     emotion, confidence, emotion_probs = prediction_classification(y,sr)
#     result = classify_emergency(transcript_text)
#     Category: {result['category']}
#     Urgency: {result['urgency']}
#     Summery: {result['summery']}
#     Details: {result['details']}
#     y, sr = convert_audio_to_array(audio_file_path)
#     waveform_buf, spectrogram_buf = visualise_audio(y, sr)

#     # pending - Audio Recording , Status , Attended by , Spectrogram


curr = os.getcwd()
import io
from datetime import datetime

def fetch_from_gridfs(file_id: str, save_dir: str = "fetched_files") -> tuple[str, str]:
    """Read a GridFS file, save it locally, and return (base64, local_path)."""
    grid_out = fs.get(file_id)
    data = grid_out.read()

    # ensure output dir
    os.makedirs(save_dir, exist_ok=True)
    # derive extension from content_type or filename
    ext = (grid_out.content_type or "").split("/")[-1] or grid_out.filename.split(".")[-1]
    fname = f"{file_id}.{ext}"
    path = os.path.join(save_dir, fname)

    # write to disk
    with open(path, "wb") as f:
        f.write(data)

    return base64.b64encode(data).decode("utf-8"), path


    # Save the file to disk
    
def save_to_gridfs(binary_data: bytes, filename: str, content_type: str):
    return fs.put(binary_data, filename=filename, content_type=content_type)

def process_Completed_audio_file(audio_file_path: str, call_sid: str = None, from_no: str = None):
    print("started")
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    name = f"{call_sid}-{timestamp}"

    y, sr = convert_audio_to_array(audio_file_path)
    transcript_text = transcribe_audio(y, sr)
    # use predict_emotion (expects file path) instead of the other model
    emotion, confidence, emotion_probs = predict_emotion(audio_file_path)
    result = classify_emergency(transcript_text)
    Category: {result['category']}
    Urgency: {result['urgency']}
    Summery: {result['summery']}
    # Details: {result['details']}

    waveform_buf, spectrogram_buf = visualise_audio(y, sr)
    print("started-2")

    # Read audio file as binary
    with open(audio_file_path, "rb") as f:
        audio_bytes = f.read()
    print("started-3")

    # Save to GridFS
    audio_file_id = save_to_gridfs(audio_bytes, f"{name}.wav", "audio/wav")
    waveform_id = save_to_gridfs(waveform_buf.read(), f"{name}_waveform.png", "image/png")
    spectrogram_id = save_to_gridfs(spectrogram_buf.read(), f"{name}_spectrogram.png", "image/png")

    # Store metadata
    print("started-4")
    report = {
        "call_sid": call_sid,
        "timestamp": timestamp,
        "from_no": from_no,
        "name": name,
        "transcript": transcript_text,
        "Major emotion": emotion ,
        "emotion_probs": emotion_probs, 
        "confidence": confidence,
        "category": result['category'],
        "urgency": result['urgency'],
        "summery": result['summary'],
        # "details": result['details'],
        "status": "pending",  # default
        "audio": audio_file_id,
        "waveform": waveform_id,
        "spectrogram": spectrogram_id,
        "attended_by": None,  # to be filled later
    }

    collection.insert_one(report)
    print(report)
    return report

def convert_to_librosa(audio_segment: AudioSegment):
# Ensure mono
    audio_segment = audio_segment.set_channels(1).set_frame_rate(16000)
    buffer = io.BytesIO()
    audio_segment.export(buffer, format="wav")
    buffer.seek(0)
    y, sr = librosa.load(buffer, sr=None)
    return y, sr
def new_worker(audio_file_path: str, call_sid: str = None , from_no: str = None):
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    name = f"{call_sid}-{timestamp}"
    # y, sr = convert_to(audio_file_path)
    # events = detect_emergency_audio(audio_file_path)  
    y, sr = convert_audio_to_array(audio_file_path)
    transcript_text = transcribe_audio(y, sr)
    print("started-1, transcripted :", transcript_text)
    events = ["No emergency events detected"]  # Placeholder for now
    segments = run_diarization(audio_file_path)
    audio = AudioSegment.from_file(audio_file_path)
    # collect emotion→confidence per chunk
    chunk_emotion_confidences = []
    # transcript_text = transcribe_audio(y, sr)
    audio_data=[]
    for segment in segments:
         start_ms = int(segment["start"] * 1000)
         end_ms = int(segment["end"] * 1000)
         speaker = segment["speaker"]
         
 
         # Extract main chunk
         chunk = audio[start_ms:end_ms]
         y , sr = convert_to_librosa(chunk)
        #  transcript_text = transcribe_audio(y, sr)
         duration_sec = (end_ms - start_ms) / 1000
 
         print(f"\n🎤 Speaker: {speaker}, Segment: {segment['start']}s - {segment['end']}s")
 
         if duration_sec > 10:
             # Split into 5-second sub-chunks
             print(f"⛓️ Splitting long segment ({duration_sec}s) into 5s chunks...")
             
             subchunk_start = 0
             while subchunk_start < len(chunk):
                 subchunk = chunk[subchunk_start : subchunk_start + 5000]
                 y_sub, sr_sub = convert_to_librosa(subchunk)
                # still using classification model for chunks (or swap to predict_emotion on a temp file)
                 emotion, confidence, emotion_probs = prediction_classification(y_sub, sr_sub)
                # record this subchunk result
                 chunk_emotion_confidences.append({emotion: confidence})
                 subchunk_start += 5000
 
                 # sub_start_time = segment["start"] + (subchunk_start / 1000)
                 # sub_end_time = sub_start_time + len(subchunk) / 1000
                 # print(f"  ▶️ Subchunk: {round(sub_start_time,2)}s - {round(sub_end_time,2)}s")

                # Your custom processing here:
                # process_audio(subchunk)

              
         else:
             print(f"▶️ Processing full chunk: {segment['start']}s - {segment['end']}s")
            # process and record full chunk
             emotion, confidence, emotion_probs = prediction_classification(*convert_to_librosa(chunk))
             chunk_emotion_confidences.append({emotion: confidence})
         chunk_data = {speaker:[transcript_text,chunk_emotion_confidences]}
         audio_data.append(chunk_data)
    result = classify_emergency(transcript_text)
    Category: {result['category']}
    Urgency: {result['urgency']}
    Summery: {result['summary']}
    # Details: {result['details']}
    # emotion, confidence, emotion_probs = prediction_classification(y, sr)
    # if you need a global emotion for the full file, you can call:
    emotion, confidence, emotion_probs = predict_emotion(audio_file_path)


    waveform_buf, spectrogram_buf = visualise_audio(y, sr)
    print("started-2")

    # Read audio file as binary
    with open(audio_file_path, "rb") as f:
        audio_bytes = f.read()
    print("started-3")
    # transcript_text = transcribe_audio(y, sr)

    # Save to GridFS
    audio_file_id = save_to_gridfs(audio_bytes, f"{name}.wav", "audio/wav")
    waveform_id = save_to_gridfs(waveform_buf.read(), f"{name}_waveform.png", "image/png")
    spectrogram_id = save_to_gridfs(spectrogram_buf.read(), f"{name}_spectrogram.png", "image/png")

    # Store metadata
    print("started-4")
    report = {
        "call_sid": call_sid,
        "timestamp": timestamp,
        "from_no": from_no,
        "name": name,
        'audio_data': audio_data,
        "emotion_probs": emotion_probs, 
        "events": events,
        'transcript': transcript_text,
        "Major emotion": emotion,
        
        "category": result['category'],
        "urgency": result['urgency'],
        "summery": result['summary'],
        # "details": result['details'],
        "status": "pending",  # default
        "audio": audio_file_id,
        "waveform": waveform_id,
        "spectrogram": spectrogram_id,
        "attended_by": None,  # to be filled later
    }

    collection.insert_one(report)
    print(report)
    return report


    
        
 
    """
     Create a new worker instance to process audio files.
     This function can be extended to include more worker-specific logic.
     """
    print("New worker instance created.")
    return chunk_emotion_confidences


if __name__ == "__main__":
    # Example usage
    audio_file_path = "audio_files/sample_audio.mp4"  # Replace with your audio file path
    call_sid = "12345"  # Replace with actual call SID if available
    report = process_Completed_audio_file(audio_file_path, call_sid)
    print("Report saved:", report)