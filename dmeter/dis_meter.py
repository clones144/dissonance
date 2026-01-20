import numpy as np
import librosa
from scipy.stats import wasserstein_distance

# -----------------------------
# PARAMETERS
# -----------------------------
SR = 22050
HOP_LENGTH = 1024
FRAME_LENGTH = 2048
EPS = 1e-6
LAMBDA = 0.5

# Hanson-inspired interval consonance weights (heuristic)
# Interval class: 0=unison ... 6=tritone
INTERVAL_WEIGHTS = {
    0: 1.00,   # unison
    1: 0.15,   # minor 2nd
    2: 0.30,   # major 2nd
    3: 0.60,   # minor 3rd
    4: 0.75,   # major 3rd
    5: 0.85,   # perfect 4th
    6: 0.10    # tritone
}

# -----------------------------
# CONSONANCE FUNCTION
# -----------------------------
def consonance_from_chroma(chroma):
    chroma = chroma / (np.sum(chroma) + EPS)
    score = 0.0

    for i in range(12):
        for j in range(12):
            ic = abs(i - j) % 12
            ic = min(ic, 12 - ic)
            weight = INTERVAL_WEIGHTS.get(ic, 0.2)
            score += weight * chroma[i] * chroma[j]

    return score

# -----------------------------
# VOICE-LEADING COST
# -----------------------------
def voice_leading_cost(c1, c2):
    c1 = c1 / (np.sum(c1) + EPS)
    c2 = c2 / (np.sum(c2) + EPS)
    return wasserstein_distance(np.arange(12), np.arange(12), c1, c2)

# -----------------------------
# MAIN ANALYSIS
# -----------------------------
def analyze_waveform(y, sr=SR):
    chroma = librosa.feature.chroma_cqt(
        y=y,
        sr=sr,
        hop_length=HOP_LENGTH
    )

    consonance = []
    resolution = []

    prev_c = None
    prev_chroma = None

    for t in range(chroma.shape[1]):
        current_chroma = chroma[:, t]
        C = consonance_from_chroma(current_chroma)
        consonance.append(C)
        if prev_c is not None and prev_chroma is not None:
            dC = C - prev_c
            vl = voice_leading_cost(prev_chroma, current_chroma)
            R = max(0, dC) / (vl + LAMBDA)
            resolution.append(R)
        else:
            resolution.append(0.0)

        prev_c = C
        prev_chroma = current_chroma
    return np.array(consonance), np.array(resolution)

# -----------------------------
# EXAMPLE USAGE
# -----------------------------
if __name__ == "__main__":
    y, sr = librosa.load("input.wav", sr=SR)
    C, R = analyze_waveform(y, sr)

    print("Mean consonance:", np.mean(C))
    print("Mean resolution score:", np.mean(R))

    # --- plotting (must be inside __main__) ---
    import matplotlib.pyplot as plt

    plt.figure(figsize=(10, 4))
    plt.plot(C, label="Consonance", linewidth=2)
    plt.plot(R * 20, label="Resolution (scaled)", alpha=0.8)
    plt.legend()
    plt.title("Consonance and Resolution Over Time")
    plt.tight_layout()
    plt.show()

