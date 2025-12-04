import os
import wave
import struct
import json
import math
import random

# ===========================================================
# AUDIO RECORDING (uses system arecord, no external libs)
# ===========================================================

def record_wav(filename, seconds=1, rate=16000):
    cmd = f"arecord -q -f S16_LE -r {rate} -d {seconds} {filename}"
    os.system(cmd)


# ===========================================================
# BASIC DSP: extract simple MFCC-like log spectrum
# NO external libraries, pure Python FFT-like DFT
# ===========================================================

def hamming(n, N):
    return 0.54 - 0.46 * math.cos(2 * math.pi * n / (N - 1))

def dft(frame):
    N = len(frame)
    out = []
    for n in range(40):  # small spectrum slice
        real = 0.0
        imag = 0.0
        for k in range(N):
            angle = 2 * math.pi * n * k / N
            real += frame[k] * math.cos(angle)
            imag -= frame[k] * math.sin(angle)
        out.append(math.log(1 + math.sqrt(real*real + imag*imag)))
    return out

def extract_features(filename):
    wav = wave.open(filename, "rb")
    frames = wav.readframes(wav.getnframes())
    wav.close()

    samples = struct.unpack("<" + "h"*(len(frames)//2), frames)
    samples = list(samples)

    sr = 16000
    frame_size = int(0.025 * sr)
    step = int(0.010 * sr)

    features = []

    for start in range(0, len(samples)-frame_size, step):
        frame = samples[start:start+frame_size]
        frame = [frame[i] * hamming(i, frame_size) for i in range(frame_size)]
        features.append(dft(frame))

    return features


# ===========================================================
# BASIC NEURAL NETWORK FROM SCRATCH (multi-class)
# ===========================================================

def sigmoid(x):
    return 1.0 / (1.0 + math.exp(-x))

def dsigmoid(y):
    return y * (1 - y)

class NeuralNetwork:
    def __init__(self, sizes):
        self.sizes = sizes
        self.weights = []
        self.biases = []

        for i in range(len(sizes)-1):
            input_dim = sizes[i]
            output_dim = sizes[i+1]
            limit = math.sqrt(6 / (input_dim + output_dim))

            self.weights.append([
                [random.uniform(-limit, limit) for _ in range(input_dim)]
                for _ in range(output_dim)
            ])
            self.biases.append([0.0] * output_dim)

    def forward(self, x):
        a = x
        acts = [a]
        zs = []

        for W, b in zip(self.weights, self.biases):
            z = []
            for j in range(len(W)):
                z_j = sum(W[j][k] * a[k] for k in range(len(a))) + b[j]
                z.append(z_j)
            a = [sigmoid(v) for v in z]
            zs.append(z)
            acts.append(a)

        return acts, zs

    def backward(self, x, y, lr=0.1):
        acts, zs = self.forward(x)

        # convert y to list
        if isinstance(y, int):
            tgt = [0.0] * self.sizes[-1]
            tgt[y] = 1.0
        else:
            tgt = y

        delta = [(acts[-1][i] - tgt[i]) * dsigmoid(acts[-1][i]) for i in range(len(tgt))]

        nabla_w = [ [ [0]*len(W[0]) for _ in W ] for W in self.weights ]
        nabla_b = [ [0]*len(b) for b in self.biases ]

        nabla_b[-1] = delta[:]

        for j in range(len(self.weights[-1])):
            for k in range(len(self.weights[-1][0])):
                nabla_w[-1][j][k] = delta[j] * acts[-2][k]

        for L in range(2, len(self.sizes)):
            layer = -L
            next_delta = delta
            W_next = self.weights[layer+1]

            delta = []
            for j in range(len(self.weights[layer])):
                error = sum(W_next[k][j] * next_delta[k] for k in range(len(next_delta)))
                delta.append(error * dsigmoid(acts[layer+1][j]))

            nabla_b[layer] = delta[:]

            for j in range(len(self.weights[layer])):
                for k in range(len(self.weights[layer][0])):
                    nabla_w[layer][j][k] = delta[j] * acts[layer][k]

        for l in range(len(self.weights)):
            for j in range(len(self.weights[l])):
                for k in range(len(self.weights[l][0])):
                    self.weights[l][j][k] -= lr * nabla_w[l][j][k]
            for j in range(len(self.biases[l])):
                self.biases[l][j] -= lr * nabla_b[l][j]

    def predict(self, x):
        a, _ = self.forward(x)
        return a[-1]

    def save(self, filename):
        with open(filename, "w") as f:
            json.dump({"sizes": self.sizes,
                       "weights": self.weights,
                       "biases": self.biases}, f)


# ===========================================================
# TRAINER SCRIPT
# ===========================================================

WORDS = {
    "Hello bot": 100,
    "Stop": 100,
    "Play": 100,
    "Trick": 100
}

def collect_data():
    for word, count in WORDS.items():
        print(f"=== Say the word '{word}' {count} times ===")

        for i in range(1, count+1):
            filename = f"{word}{i}.wav"
            input(f"Press ENTER and say: {word} ({i}/{count})")
            record_wav(filename, seconds=1)
            print(f"Saved {filename}")

def train_model():
    dataset = []

    label_index = {word: idx for idx, word in enumerate(WORDS.keys())}

    print("\nExtracting features...")
    for word in WORDS:
        for i in range(1, WORDS[word]+1):
            fname = f"{word}{i}.wav"
            feats = extract_features(fname)

            if len(feats) > 0:
                dataset.append((feats[0], label_index[word]))

    input_dim = len(dataset[0][0])
    output_dim = len(WORDS)

    nn = NeuralNetwork([input_dim, 40, output_dim])

    print("\nTraining neural network...")
    for epoch in range(2000):
        x, y = random.choice(dataset)
        nn.backward(x, y, lr=0.15)

        if epoch % 200 == 0:
            print(f"Epoch {epoch}")

    print("Training complete. Saving model...")
    nn.save("model.json")
    print("Saved model.json")


# ===========================================================
# MAIN
# ===========================================================

if __name__ == "__main__":
    print("1) Collect audio")
    print("2) Train model")
    choice = input("Select: ")

    if choice == "1":
        collect_data()
    elif choice == "2":
        train_model()
