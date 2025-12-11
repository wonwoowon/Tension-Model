"""
Tension model for triads with contour map visualization
Usage:
    python tension_model.py --notes C4 E4 G4 --key "C Maj"
    python tension_model.py --freqs 261.63 329.63 392.0 --key "A Min"
"""

import argparse
import math
from typing import List, Tuple

import numpy as np
import matplotlib.pyplot as plt

# -----------------------------
# Note / frequency util
# -----------------------------

NOTE_OFFSETS = {
    'C': 0, 'C#': 1, 'Db': 1,
    'D': 2, 'D#': 3, 'Eb': 3,
    'E': 4,
    'F': 5, 'F#': 6, 'Gb': 6,
    'G': 7, 'G#': 8, 'Ab': 8,
    'A': 9, 'A#': 10, 'Bb': 10,
    'B': 11
}

# Written pitch to int
def note_to_midi(note: str) -> int:
    # Split note name from octave
    note = note.strip()
    i = 0
    while i < len(note) and not note[i].isdigit() and note[i] not in ['-', '+']:
        i += 1
    name = note[:i]
    if i == len(note):
        octave = 4  # default if no octave given
    else:
        octave = int(note[i:])
    name = name.replace('♯', '#').replace('♭', 'b')
    if name not in NOTE_OFFSETS:
        raise ValueError(f"Bad note: {note}")
    semitone = NOTE_OFFSETS[name]
    return semitone + 12 * (octave + 1)

# int to freq and vice versa
def midi_to_freq(m: float) -> float:
    return 440.0 * 2 ** ((m - 69) / 12)

def freq_to_midi(f: float) -> float:
    return 69 + 12 * math.log2(f / 440.0)

# int to written pitch
def midi_to_note(midi: float) -> str:
    midi_int = int(round(midi))
    semitone = midi_int % 12
    octave = midi_int // 12 - 1
    SEMI = {
        0:'C',1:'C#',2:'D',3:'D#',
        4:'E',5:'F',6:'F#',7:'G',
        8:'G#',9:'A',10:'A#',11:'B'
    }
    return f"{SEMI[semitone]}{octave}"


# -----------------------------
# Key parsing
# -----------------------------

#Sets the tonic and mode 
def parse_key(key_str: str) -> Tuple[int, str]:
    parts = key_str.split()
    tonic = parts[0]
    mode = "maj" if (len(parts) == 1 or "maj" in parts[1].lower()) else "min"

    if any(d.isdigit() for d in tonic):
        tonic_midi = note_to_midi(tonic)
    else:
        tonic_midi = note_to_midi(tonic + "4")

    return tonic_midi, mode


# -----------------------------
# Roughness model (simplified Plomp–Levelt)
# -----------------------------

#get critical bandwidth through average freq
def critical_band(fbar: float) -> float:
    return 0.003 * (fbar ** 1.47) + 90.0

#models roughness as function normalized to freq distance
def g_plomp(z: float) -> float:
    z = abs(z)
    z_DL = 1.0 / 30.0
    if z <= 2*z_DL:
        return 0.761 * (1 - math.exp(-(z*z)/0.062))
    if z <= 1.2:
        return 4.906 * z * ((1.2 - z)**4)
    return 0.0

#finds roughness of a dyad
def dyad_roughness(f1: float, f2: float, n_max=6, alpha=1.0) -> float:
    total = 0.0
    for n1 in range(1, n_max+1):
        for n2 in range(1, n_max+1):
            w1 = 1/(n1**alpha)
            w2 = 1/(n2**alpha)
            f1h = n1*f1
            f2h = n2*f2
            fbar = (f1h + f2h)/2
            b = critical_band(fbar)
            z = abs(f1h - f2h)/b
            total += w1*w2*g_plomp(z)
    return total

#finds roughness of a triad
def triad_roughness(f1: float, f2: float, f3: float) -> float:
    return dyad_roughness(f1, f2) + dyad_roughness(f1, f3) + dyad_roughness(f2, f3)


# -----------------------------
# Tonal gravity
# -----------------------------

#find distance of each note in the triad is from tonic
def tonal_gravity(freqs: List[float], f_tonic: float,
                  weights=(1.0,1.3,1.0)) -> float:
    d = [abs(math.log2(f) - math.log2(f_tonic)) for f in freqs]
    w1,w2,w3 = weights
    return w1*d[0] + w2*d[1] + w3*d[2]


# -----------------------------
# Tension model
# -----------------------------

class TensionModel:
    def __init__(self, tonic_freq: float, lambda_mix: float=0.5):
        self.tonic_freq = tonic_freq
        self.lambda_mix = lambda_mix
        self.Rmin = None
        self.Rmax = None
        self.Gmin = None
        self.Gmax = None

    def compute_grid(self, midi_root: float,
                     semitone_range=12.0, N=41):
        xs = np.linspace(0, semitone_range, N)
        ys = np.linspace(0, semitone_range, N)
        X,Y = np.meshgrid(xs, ys)

        R = np.zeros_like(X)
        G = np.zeros_like(X)

        for i in range(N):
            for j in range(N):
                m1 = midi_root
                m2 = midi_root + X[i,j]
                m3 = midi_root + Y[i,j]
                f1,f2,f3 = midi_to_freq(m1), midi_to_freq(m2), midi_to_freq(m3)
                freqs = [f1,f2,f3]

                R[i,j] = triad_roughness(f1,f2,f3)
                G[i,j] = tonal_gravity(freqs, self.tonic_freq)

        self.Rmin, self.Rmax = float(R.min()), float(R.max())
        self.Gmin, self.Gmax = float(G.min()), float(G.max())

        Rn = (R - self.Rmin)/(self.Rmax - self.Rmin + 1e-9)
        Gn = (G - self.Gmin)/(self.Gmax - self.Gmin + 1e-9)

        T = self.lambda_mix * Rn + (1-self.lambda_mix)*Gn

        return X,Y,T

    def tension(self, freqs: List[float]) -> float:
        if self.Rmin is None:
            raise RuntimeError("Run compute_grid first.")
        f1,f2,f3 = freqs
        R = triad_roughness(f1,f2,f3)
        G = tonal_gravity(freqs, self.tonic_freq)
        Rn = (R - self.Rmin)/(self.Rmax - self.Rmin + 1e-9)
        Gn = (G - self.Gmin)/(self.Gmax - self.Gmin + 1e-9)
        return self.lambda_mix*Rn + (1-self.lambda_mix)*Gn


# -----------------------------
# Plotting
# -----------------------------

def chord_intervals(midi_chord: List[float]):
    s = sorted(midi_chord)
    return s[1]-s[0], s[2]-s[0]


def plot_map(X,Y,T,
             root_label: str,
             key_label: str,
             midi_chord: List[float]):
    plt.figure(figsize=(8,6))
    cs = plt.contourf(X,Y,T,levels=32)
    plt.colorbar(cs,label="Tension (0–1)")

    dx,dy = chord_intervals(midi_chord)
    plt.scatter([dx],[dy], c='k', marker='o', s=80, label="Input chord")
    plt.text(dx+0.3, dy+0.3, "Input", fontsize=9)

    plt.xlabel("2nd note interval from root (semitones)")
    plt.ylabel("3rd note interval from root (semitones)")
    plt.title(f"Tension map of Root {root_label} in {key_label}")
    plt.legend()
    plt.tight_layout()
    plt.show()


# -----------------------------
# CLI
# -----------------------------

def parse_args():
    p = argparse.ArgumentParser(description="Triad tension contour map.")
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--notes", nargs=3)
    g.add_argument("--freqs", nargs=3, type=float)
    p.add_argument("--key", type=str, default="C Maj")
    return p.parse_args()


def main():
    args = parse_args()

    # Parse chord
    if args.notes:
        midi_chord = [note_to_midi(n) for n in args.notes]
        freqs = [midi_to_freq(m) for m in midi_chord]
        root_label = args.notes[0]
    else:
        freqs = args.freqs
        midi_chord = [freq_to_midi(f) for f in freqs]
        root_label = f"{freqs[0]:.2f} Hz"

    # Parse key
    tonic_midi, mode = parse_key(args.key)
    tonic_freq = midi_to_freq(tonic_midi)

    # Build tension model and contour map
    midi_root = min(midi_chord)
    model = TensionModel(tonic_freq)
    X,Y,T = model.compute_grid(midi_root)

    # Plot
    plot_map(X,Y,T, root_label, args.key, midi_chord)


if __name__ == "__main__":
    main()
