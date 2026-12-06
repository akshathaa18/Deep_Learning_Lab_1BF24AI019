
import os
import re
import json
import numpy as np
import librosa
import matplotlib.pyplot as plt

from pathlib import Path
from sklearn.model_selection import train_test_split

# --------------------------------------------------
# 1. PATHS AND CONFIGURATION
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parents[1]

DATASET_DIR = BASE_DIR / "dataset" / "spoken_digits" / "FSDD" / "recordings"
OUTPUT_DIR = BASE_DIR / "outputs" / "mfcc"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

SAMPLE_RATE = 16000
N_MFCC = 13
N_FFT = 512
HOP_LENGTH = 160

RANDOM_STATE = 42

print("=" * 55)
print("SPOKEN DIGIT MFCC FEATURE EXTRACTION")
print("=" * 55)

# --------------------------------------------------
# 2. FIND AUDIO FILES
# --------------------------------------------------

audio_files = sorted(DATASET_DIR.glob("*.wav"))

if not audio_files:
    raise FileNotFoundError(
        f"No WAV files found in: {DATASET_DIR}"
    )

print(f"\nTotal audio files found: {len(audio_files)}")

# --------------------------------------------------
# 3. EXTRACT MFCC FEATURES
# --------------------------------------------------

features = []
labels = []
speakers = []
filenames = []

failed_files = []

for index, file_path in enumerate(audio_files, start=1):

    try:
        # Filename format: digit_speaker_number.wav
        match = re.match(
            r"^([0-9])_(.+)_(\d+)\.wav$",
            file_path.name
        )

        if match is None:
            print(f"Skipping unexpected filename: {file_path.name}")
            continue

        digit = int(match.group(1))
        speaker = match.group(2)

        # Load audio
        audio, sr = librosa.load(
            str(file_path),
            sr=SAMPLE_RATE
        )

        # Extract 13 MFCC coefficients
        mfcc = librosa.feature.mfcc(
            y=audio,
            sr=sr,
            n_mfcc=N_MFCC,
            n_fft=N_FFT,
            hop_length=HOP_LENGTH,
            n_mels=40
        )

        # Convert shape from (13, time) to (time, 13)
        mfcc = mfcc.T.astype(np.float32)

        features.append(mfcc)
        labels.append(digit)
        speakers.append(speaker)
        filenames.append(file_path.name)

        if index % 100 == 0:
            print(
                f"Processed {index}/{len(audio_files)} recordings"
            )

    except Exception as error:
        failed_files.append({
            "file": file_path.name,
            "error": str(error)
        })

# --------------------------------------------------
# 4. PAD VARIABLE-LENGTH SEQUENCES
# --------------------------------------------------

if len(features) == 0:
    raise RuntimeError("No MFCC features were extracted.")

lengths = np.array(
    [len(sequence) for sequence in features],
    dtype=np.int32
)

max_length = int(np.max(lengths))

X = np.zeros(
    (len(features), max_length, N_MFCC),
    dtype=np.float32
)

for i, sequence in enumerate(features):
    X[i, :len(sequence), :] = sequence

y = np.array(labels, dtype=np.int64)
speaker_ids = np.array(speakers)
file_names = np.array(filenames)

print("\nMFCC extraction completed.")
print("Feature shape:", X.shape)
print("Labels shape:", y.shape)
print("Number of MFCC coefficients:", N_MFCC)
print("Maximum sequence length:", max_length)

# --------------------------------------------------
# 5. STRATIFIED TRAIN-TEST SPLIT
# --------------------------------------------------

indices = np.arange(len(y))

train_indices, test_indices = train_test_split(
    indices,
    test_size=0.20,
    random_state=RANDOM_STATE,
    stratify=y
)

# --------------------------------------------------
# 6. SAVE DATASET
# --------------------------------------------------

np.savez_compressed(
    OUTPUT_DIR / "spoken_digits_mfcc.npz",
    X=X,
    y=y,
    lengths=lengths,
    speakers=speaker_ids,
    filenames=file_names,
    train_indices=train_indices,
    test_indices=test_indices
)

# --------------------------------------------------
# 7. SAVE DATASET INFORMATION
# --------------------------------------------------

information = {
    "dataset": "Free Spoken Digit Dataset",
    "total_recordings": int(len(y)),
    "failed_recordings": len(failed_files),
    "number_of_classes": 10,
    "classes": list(range(10)),
    "sample_rate": SAMPLE_RATE,
    "mfcc_coefficients": N_MFCC,
    "maximum_sequence_length": max_length,
    "feature_shape": list(X.shape),
    "training_samples": int(len(train_indices)),
    "testing_samples": int(len(test_indices)),
    "split_method": "Stratified random 80/20 split",
    "failed_files": failed_files
}

with open(
    OUTPUT_DIR / "mfcc_dataset_info.json",
    "w"
) as file:
    json.dump(information, file, indent=4)

# --------------------------------------------------
# 8. PLOT SAMPLE MFCC FEATURES
# --------------------------------------------------

sample_index = 0

plt.figure(figsize=(10, 5))

plt.imshow(
    features[sample_index].T,
    aspect="auto",
    origin="lower",
    cmap="viridis"
)

plt.colorbar(label="MFCC Value")
plt.xlabel("Time Frames")
plt.ylabel("MFCC Coefficients")

plt.title(
    f"MFCC Features - Digit {y[sample_index]}"
)

plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "sample_mfcc.png",
    dpi=300
)

plt.close()

# --------------------------------------------------
# 9. DISPLAY CLASS DISTRIBUTION
# --------------------------------------------------

unique_digits, counts = np.unique(
    y,
    return_counts=True
)

print("\nDigit distribution:")

for digit, count in zip(unique_digits, counts):
    print(f"Digit {digit}: {count} recordings")

print("\nTraining samples:", len(train_indices))
print("Testing samples:", len(test_indices))

print("\nSaved files:")
print("1. spoken_digits_mfcc.npz")
print("2. mfcc_dataset_info.json")
print("3. sample_mfcc.png")

print("\n" + "=" * 55)
print("MFCC FEATURE EXTRACTION COMPLETED SUCCESSFULLY")
print("=" * 55)

