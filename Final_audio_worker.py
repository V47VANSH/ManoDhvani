from whisper_transcriber import transcribe_audio
from whisper_transcriber import convert_audio_to_array
from emotion_classipfication import prediction_classification
from Audio_visualise import visualise_audio
from lang import classify_emergency
from datetime import datetime
from pymongo import MongoClient
import gridfs
from dotenv import load_dotenv
import os
from bson import ObjectId
import base64
import io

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
    emotion, confidence, emotion_probs = prediction_classification(y, sr)
    result = classify_emergency(transcript_text)
    Category: {result['category']}
    Urgency: {result['urgency']}
    # Summery: {result['summery']}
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
        # "summery": result['summery'],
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


if __name__ == "__main__":
    # Example usage
    audio_file_path = "audio_files/sample_audio.mp4"  # Replace with your audio file path
    call_sid = "12345"  # Replace with actual call SID if available
    report = process_Completed_audio_file(audio_file_path, call_sid)
    print("Report saved:", report)