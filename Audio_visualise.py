import matplotlib.pyplot as plt
import librosa
import librosa.display
import numpy as np
import io

def visualise_audio(y, sr):
    # If stereo, convert to mono
    if y.ndim > 1:
        y = np.mean(y, axis=0)

    # --- Waveform Plot ---
    fig_waveform, ax_wave = plt.subplots(figsize=(10, 3))
    librosa.display.waveshow(y, sr=sr, ax=ax_wave)
    ax_wave.set_xlabel("Time (s)")
    ax_wave.set_ylabel("Amplitude")

    waveform_buf = io.BytesIO()
    fig_waveform.savefig(waveform_buf, format='png', bbox_inches='tight')
    plt.close(fig_waveform)
    waveform_buf.seek(0)

    # --- Spectrogram Plot ---
    X = librosa.stft(y)
    X_db = librosa.amplitude_to_db(np.abs(X))
    fig_spec, ax_spec = plt.subplots(figsize=(10, 3))
    img = librosa.display.specshow(X_db, sr=sr, x_axis='time', y_axis='hz', ax=ax_spec, cmap='magma')
    fig_spec.colorbar(img, ax=ax_spec, format="%+2.0f dB")

    spectrogram_buf = io.BytesIO()
    fig_spec.savefig(spectrogram_buf, format='png', bbox_inches='tight')
    plt.close(fig_spec)
    spectrogram_buf.seek(0)

    return waveform_buf, spectrogram_buf

if __name__ == "__main__":
    # Example usage
    y, sr = librosa.load("example.wav", sr=None)  # Load your audio file here
    waveform_buf, spectrogram_buf = visualise_audio(y, sr)

    # Save to files for testing
    with open("waveform.png", "wb") as f:
        f.write(waveform_buf.getvalue())
    with open("spectrogram.png", "wb") as f:
        f.write(spectrogram_buf.getvalue())