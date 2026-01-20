python3 - <<'PY'
import numpy as np
import soundfile as sf

sr = 22050
dur = 2.0

def tone(freq, seconds, sr, amp=0.2):
    t = np.linspace(0, seconds, int(sr*seconds), endpoint=False)
    return amp*np.sin(2*np.pi*freq*t)

# C major triad (C4 E4 G4) -> G7-ish (G3 B3 D4 F4) -> C major
Cmaj = tone(261.63, dur, sr) + tone(329.63, dur, sr) + tone(392.00, dur, sr)
G7   = tone(196.00, dur, sr) + tone(246.94, dur, sr) + tone(293.66, dur, sr) + tone(349.23, dur, sr)
Cmaj2= Cmaj.copy()

y = np.concatenate([Cmaj, G7, Cmaj2]).astype(np.float32)
# gentle fade to avoid clicks
fade = int(0.01*sr)
y[:fade] *= np.linspace(0, 1, fade)
y[-fade:] *= np.linspace(1, 0, fade)

sf.write("input.wav", y, sr)
print("Wrote input.wav:", len(y)/sr, "seconds")
PY

