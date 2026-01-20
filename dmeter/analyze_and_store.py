import argparse
import os
import sqlite3
import time

import numpy as np
import librosa

# Import your functions from dis-meter.py (same directory)
from dmeter.dis_meter import analyze_waveform, SR, HOP_LENGTH, EPS



def r2_score(y, yhat):
    ss_res = float(np.sum((y - yhat) ** 2))
    ss_tot = float(np.sum((y - float(np.mean(y))) ** 2)) + 1e-12
    return 1.0 - (ss_res / ss_tot)


def least_squares_trend(y):
    """
    Fit y[t] ≈ a*t + b via least squares.
    Returns (slope_per_frame, intercept, r2).
    """
    t = np.arange(len(y), dtype=np.float64)
    A = np.column_stack([t, np.ones_like(t)])
    (a, b), *_ = np.linalg.lstsq(A, y.astype(np.float64), rcond=None)
    yhat = a * t + b
    return float(a), float(b), float(r2_score(y, yhat))


def sign_flip_count(dy, eps=1e-4):
    """
    Count meaningful sign flips in dy (with dead-zone eps).
    """
    s = np.zeros_like(dy, dtype=np.int8)
    s[dy > eps] = 1
    s[dy < -eps] = -1

    flips = 0
    prev = 0
    for v in s:
        if v == 0:
            continue
        if prev != 0 and v != prev:
            flips += 1
        prev = v
    return int(flips)


def tension_debt(C):
    """
    One simple "unresolved tension" proxy:
    accumulate only negative dC (moving toward less consonance).
    """
    dC = np.diff(C, prepend=C[0])
    return float(np.sum(np.maximum(0.0, -dC)))


def ensure_schema(conn):
    conn.execute("""
    CREATE TABLE IF NOT EXISTS dissonance_metrics (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        file_path TEXT NOT NULL,
        file_mtime REAL NOT NULL,
        created_at REAL NOT NULL,

        sr INTEGER NOT NULL,
        hop_length INTEGER NOT NULL,
        duration_sec REAL NOT NULL,
        frame_count INTEGER NOT NULL,

        mean_consonance REAL NOT NULL,
        mean_resolution REAL NOT NULL,

        tension_debt REAL NOT NULL,
        sign_flips INTEGER NOT NULL,

        c_slope_per_sec REAL NOT NULL,
        c_r2 REAL NOT NULL
    );
    """)
    conn.execute("CREATE INDEX IF NOT EXISTS idx_dissonance_file ON dissonance_metrics(file_path);")
    conn.commit()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("wav", help="Path to a WAV file")
    ap.add_argument("--db", default="dissonance.db", help="SQLite db path (default: dissonance.db)")
    args = ap.parse_args()

    wav_path = args.wav
    if not os.path.exists(wav_path):
        raise SystemExit(f"File not found: {wav_path}")

    y, sr = librosa.load(wav_path, sr=SR, mono=True)
    C, R = analyze_waveform(y, sr)

    duration_sec = float(len(y) / sr)
    frame_count = int(len(C))

    mean_C = float(np.mean(C))
    mean_R = float(np.mean(R))

    debt = tension_debt(C)
    dC = np.diff(C, prepend=C[0])
    flips = sign_flip_count(dC, eps=1e-4)

    a_frame, b, r2 = least_squares_trend(C)

    # Convert slope "per frame" to "per second"
    seconds_per_frame = float(HOP_LENGTH / sr)
    slope_per_sec = float(a_frame / seconds_per_frame)

    conn = sqlite3.connect(args.db)
    try:
        ensure_schema(conn)
        st = os.stat(wav_path)
        conn.execute("""
            INSERT INTO dissonance_metrics (
                file_path, file_mtime, created_at,
                sr, hop_length, duration_sec, frame_count,
                mean_consonance, mean_resolution,
                tension_debt, sign_flips,
                c_slope_per_sec, c_r2
            ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)
        """, (
            os.path.abspath(wav_path), float(st.st_mtime), time.time(),
            int(sr), int(HOP_LENGTH), duration_sec, frame_count,
            mean_C, mean_R,
            debt, flips,
            slope_per_sec, r2
        ))
        conn.commit()
    finally:
        conn.close()

    print("Stored metrics for:", wav_path)
    print("duration_sec:", duration_sec)
    print("mean_consonance:", mean_C)
    print("mean_resolution:", mean_R)
    print("tension_debt:", debt)
    print("sign_flips:", flips)
    print("c_slope_per_sec:", slope_per_sec)
    print("c_r2:", r2)


if __name__ == "__main__":
    main()

