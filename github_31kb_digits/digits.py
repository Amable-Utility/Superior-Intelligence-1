"""Neurons with eyes: 314 clusters of 25 neurons vote on which digit an image shows.

Put mnist.zip, or the four files from it, in the mnist folder, then run:
    .venv\\Scripts\\python digits.py
Runs on the NVIDIA GPU through CuPy, which is installed in .venv. Without CuPy it runs on the
CPU instead, and says so. No window. EXPLANATION.md describes every rule.
"""

import argparse
import gzip
import time
import zipfile
from pathlib import Path

import numpy as np

try:
    import cupy as xp  # NumPy's commands, carried out by the GPU
    xp.zeros(1)
    DEVICE = "GPU: " + xp.cuda.runtime.getDeviceProperties(0)["name"].decode()
except Exception as problem:  # not installed, or no usable GPU
    xp = np
    DEVICE = f"CPU, because the GPU could not be used ({type(problem).__name__}: {problem})"

HERE = Path(__file__).parent

# --- Set by the user -------------------------------------------------------
CLUSTERS = 314
NEURONS = 25  # per cluster

# --- Chosen by Claude, not by the user. Change freely. ----------------------
LEVELS_PER_UNIT = 2.5   # version A: how finely a neuron's response is cut into 10 levels
ADJUST = 0.2            # version A: size of the random adjustment to a revived neuron
IMAGES_A = 1000         # version A: images shown, one at a time
BATCH = 1000            # version B: images shown before anyone is judged
PASSES = 3              # version B: times through the training images
REPLACED = 2            # version B: worst neurons replaced per cluster after each batch
COPY_CHANGE = 0.2       # version B: size of the random change made to a copy
HELD_BACK = 5000        # training images kept aside to follow progress
CHUNK = 2000            # clusters worked on at once, so that millions of neurons fit in 6 GB
TEXT_LIMIT = 100_000    # above this many neurons, records are compact .npz files, not text

FILES = {
    "train_images": "train-images-idx3-ubyte", "train_labels": "train-labels-idx1-ubyte",
    "test_images": "t10k-images-idx3-ubyte", "test_labels": "t10k-labels-idx1-ubyte",
}


# --- Loading ----------------------------------------------------------------
def read_file(folder, name):
    """Reads one MNIST file, loose (packed as .gz or not) or straight from mnist.zip, and
    checks that it is what it claims."""
    names = (name, name + ".gz", name.replace("-idx", ".idx"))
    path = next((folder / n for n in names if (folder / n).is_file()), None)
    archive = folder / "mnist.zip"
    if path:
        data = path.read_bytes()
    elif archive.is_file():
        with zipfile.ZipFile(archive) as packed:
            inside = next((n for n in packed.namelist() if n.split("/")[-1] in names), None)
            if inside is None:
                raise SystemExit(f"Missing {name} in {archive}")
            path, data = f"{archive}: {inside}", packed.read(inside)
    else:
        raise SystemExit(f"Missing mnist.zip or {name} in {folder}")
    if data[:2] == b"\x1f\x8b":  # packed with gzip
        data = gzip.decompress(data)
    dimensions = data[3]
    shape = tuple(int.from_bytes(data[4 + 4 * i:8 + 4 * i], "big") for i in range(dimensions))
    body = np.frombuffer(data, np.uint8, offset=4 + 4 * dimensions)
    expected = 3 if "images" in name else 1
    if data[:3] != b"\0\0\x08" or dimensions != expected or body.size != np.prod(shape):
        raise SystemExit(f"{path} is not a valid MNIST file")
    return body.reshape(shape)


def on_cpu(array):
    return array if isinstance(array, np.ndarray) else xp.asnumpy(array)


def load(folder):
    parts = {key: read_file(folder, name) for key, name in FILES.items()}
    for kind in ("train", "test"):
        images, labels = parts[kind + "_images"], parts[kind + "_labels"]
        if images.shape[1:] != (28, 28) or len(images) != len(labels) or labels.max() > 9:
            raise SystemExit(f"The {kind} images and labels do not fit together")
        parts[kind + "_images"] = xp.asarray(images.reshape(-1, 784).astype(np.float32) / 255)
        parts[kind + "_labels"] = xp.asarray(labels.astype(np.int64))
    return parts


# --- The eyes ---------------------------------------------------------------
def place_eyes(rng, clusters):
    """The corner (row, column) of each neuron's 3x3 patch. The image is divided into 5x5
    regions and each of a cluster's 25 neurons watches a patch in a different one."""
    bands = np.array_split(np.arange(26), 5)
    eyes = np.empty((clusters, NEURONS, 2), dtype=int)
    for n in range(NEURONS):
        rows, columns = bands[n // 5], bands[n % 5]
        spots = np.array([(r, c) for r in rows for c in columns])
        eyes[:, n] = spots[rng.permutation(clusters) % len(spots)]
    return eyes.reshape(-1, 2)


def pixels_of(eyes):
    offsets = np.array([r * 28 + c for r in range(3) for c in range(3)])
    return xp.asarray((eyes[:, 0] * 28 + eyes[:, 1])[:, None] + offsets)


def look(images, pixels, values):
    """Each neuron multiplies its 9 pixels by its 9 values and adds them up."""
    if len(images) < 20:  # quicker for a few images; the result is the same
        return xp.einsum("inp,np->in", images[:, pixels], values)
    weights = xp.zeros((784, len(values)), dtype=xp.float32)
    weights[pixels.T, xp.arange(len(values))] = values.T
    return images @ weights


def determinant(m):
    """Determinants of many 3x3 matrices, given as nine arrays in reading order."""
    a, b, c, d, e, f, g, h, i = m
    return a * (e * i - f * h) - b * (d * i - f * g) + c * (d * h - e * g)


def respond(images, pixels, values, method):
    """How a neuron turns its 3x3 patch into one number.
    sum:          pixels x values, added up
    det-times:    determinant of (each pixel x its value)
    det-plus:     determinant of (patch + values)
    det-matrix:   determinant of (patch matrix-multiplied by values)"""
    if method == "sum":
        return look(images, pixels, values)
    result = []
    for start in range(0, len(images), 250):
        patch = [images[start:start + 250][:, pixels[:, k]] for k in range(9)]
        own = [values[:, k] for k in range(9)]
        if method == "det-times":
            result.append(determinant([p * v for p, v in zip(patch, own)]))
        elif method == "det-plus":
            result.append(determinant([p + v for p, v in zip(patch, own)]))
        else:  # the determinant of a product is the product of the determinants
            result.append(determinant(patch) * determinant(own))
    return xp.concatenate(result)


def chunks(neurons):
    """Slices of whole clusters."""
    size = CHUNK * NEURONS
    return [slice(start, min(start + size, neurons)) for start in range(0, neurons, size)]


# --- The voice --------------------------------------------------------------
def count_votes(brain, images, random):
    """Each neuron votes for a digit, or -1 for silent. The most votes win within each
    cluster, then the most clusters win. Ties are broken at random. With brain.average, a
    cluster instead picks the digit with the highest average response behind it."""
    final = xp.zeros((len(images), 10), dtype=xp.float32)
    for part in chunks(len(brain.values)):
        votes = brain.vote(images, part).reshape(len(images), -1, NEURONS)
        if getattr(brain, "average", False):
            force = brain.response(images, part).reshape(votes.shape)
            tally = xp.stack([(force * (votes == d)).mean(axis=2) for d in range(10)], axis=2)
            winners = tally.argmax(axis=2)
        else:
            tally = xp.stack([(votes == d).sum(axis=2) for d in range(10)], axis=2)
            winners = (tally + random.random(tally.shape, dtype=xp.float32) * 0.5).argmax(axis=2)
        spoke = tally.any(axis=2)
        for d in range(10):
            final[:, d] += ((winners == d) & spoke).sum(axis=1)
    return (final + random.random(final.shape, dtype=xp.float32) * 0.5).argmax(axis=1)


def accuracy(brain, images, labels):
    random = xp.random.default_rng(0)
    right = 0
    for start in range(0, len(images), 1000):
        chunk = slice(start, start + 1000)
        right += int((count_votes(brain, images[chunk], random) == labels[chunk]).sum())
    return right / len(images)


# --- Version A: the user's kill and revive ----------------------------------
class KillAndRevive:
    """After every single image: everyone who guessed wrong dies, the survivors' values are
    saved into everyone's memory, and the dead are revived with them, slightly adjusted."""

    def __init__(self, rng, clusters=CLUSTERS):
        self.rng = rng
        self.eyes = place_eyes(rng, clusters)
        self.pixels = pixels_of(self.eyes)
        total = len(self.eyes)
        self.values = xp.asarray(rng.normal(size=(total, 9)).astype(np.float32))
        # The response is cut into 10 levels, and each level stands for a digit.
        self.table = xp.asarray(rng.permuted(np.tile(np.arange(10), (total, 1)), axis=1))
        self.memory = [(self.values.copy(), self.table.copy()) for _ in range(2)]

    def vote(self, images, part=slice(None)):
        response = look(images, self.pixels[part], self.values[part])
        level = xp.clip(xp.floor(response * LEVELS_PER_UNIT) + 5, 0, 9).astype(int)
        return self.table[part][xp.arange(response.shape[1]), level]

    def learn(self, image, label):
        survived = on_cpu(self.vote(image[None])[0] == label)
        alive = np.flatnonzero(survived)
        total = len(survived)
        if len(alive):
            source = np.where(survived, np.arange(total), self.rng.choice(alive, total))
            source = xp.asarray(source)
            self.values, self.table = self.values[source], self.table[source]
        else:  # nobody left to copy: everyone goes back to the older memory
            self.values, self.table = (part.copy() for part in self.memory[1])
        self.memory = [(self.values.copy(), self.table.copy()), self.memory[0]]
        # The memory holds what worked; the revived neurons start slightly different from it.
        change = self.rng.normal(size=(total, 9)) * ADJUST
        change[survived] = 0
        self.values += xp.asarray(change.astype(np.float32))
        return len(alive)

    def kinds(self):
        return len(np.unique(on_cpu(self.values), axis=0))

    def final_values(self):
        """A note for the top of the record, and the extra columns."""
        note = f"Different sets of values left: {self.kinds()} of {len(self.values)}"
        return note, {"level0-9": ["".join(map(str, row)) for row in on_cpu(self.table)]}


# --- Version B: judge on a mixed batch, replace the worst with changed copies ---
class MixedBatch:
    """A neuron is silent unless its pattern is present (response above 0). It counts which
    digits it saw its pattern in, and votes for the one it saw most."""

    def __init__(self, rng, replace=True, clusters=CLUSTERS, method="sum", average=False):
        self.rng, self.replace, self.method, self.average = rng, replace, method, average
        self.eyes = place_eyes(rng, clusters)
        self.pixels = pixels_of(self.eyes)
        self.patch = self.eyes[:, 0] * 26 + self.eyes[:, 1]
        total = len(self.eyes)
        self.values = xp.asarray(rng.normal(size=(total, 9)).astype(np.float32))
        self.counts = xp.zeros((total, 10), dtype=xp.float32)
        self.right = xp.zeros(total, dtype=xp.float32)
        self.spoken = xp.zeros(total, dtype=xp.float32)

    @property
    def score(self):
        """Share of right votes, starting from the 10% of pure guessing."""
        return (self.right + 1) / (self.spoken + 10)

    def response(self, images, part=slice(None)):
        return respond(images, self.pixels[part], self.values[part], self.method)

    def vote(self, images, part=slice(None)):
        present = self.response(images, part) > 0
        counts = self.counts[part]
        return xp.where(present & counts.any(axis=1), counts.argmax(axis=1), -1)

    def _seen(self, images, labels, pixels, values):
        """For each neuron, how many images of each digit had its pattern in them."""
        present = (respond(images, pixels, values, self.method) > 0).astype(xp.float32)
        return present.T @ xp.eye(10, dtype=xp.float32)[labels]

    def learn(self, images, labels):
        for part in chunks(len(self.values)):
            seen = self._seen(images, labels, self.pixels[part], self.values[part])
            # Judged on images it has not counted yet: right whenever its pattern was in an
            # image of the digit it votes for.
            counts = self.counts[part]
            knows, digit = counts.any(axis=1), counts.argmax(axis=1)
            self.right[part] += seen[xp.arange(len(seen)), digit] * knows
            self.spoken[part] += seen.sum(axis=1) * knows
            self.counts[part] += seen
        if self.replace and self.spoken.any():
            self._replace_worst(images, labels)

    def _replace_worst(self, images, labels):
        score = on_cpu(self.score)
        # The best neuron watching each patch. Values only make sense on the same patch.
        order = np.argsort(score, kind="stable")
        best = np.empty(676, dtype=int)
        best[self.patch[order]] = order
        table = score.reshape(-1, NEURONS)
        worst = np.argsort(table, axis=1, kind="stable")[:, :REPLACED]
        dead = (worst + np.arange(len(table))[:, None] * NEURONS).ravel()
        parent = best[self.patch[dead]]
        dead, parent = dead[parent != dead], parent[parent != dead]
        change = (self.rng.normal(size=(len(dead), 9)) * COPY_CHANGE).astype(np.float32)
        dead, parent = xp.asarray(dead), xp.asarray(parent)
        self.values[dead] = self.values[parent] + xp.asarray(change)
        # A copy starts its own counting, from the images its parent was just shown.
        for part in chunks(len(dead)):
            some = dead[part]
            self.counts[some] = self._seen(images, labels, self.pixels[some], self.values[some])
        self.right[dead] = self.spoken[dead] = 0

    def final_values(self):
        digit = on_cpu(self.counts.argmax(axis=1))
        note = f"Neurons voting for each digit 0-9: {np.bincount(digit, minlength=10).tolist()}"
        return note, {"votes": digit, "score": np.round(on_cpu(self.score), 3)}


# --- The standard model, for comparison only --------------------------------
def standard_model(images, labels, test_images, test_labels, rng, one_byte=False):
    """Ordinary 7,850-weight model trained with gradients (softmax regression). With one_byte,
    every number is rounded to 1 of 255 levels after training, so it fits in 7,850 bytes."""
    weights, bias = xp.zeros((784, 10), xp.float32), xp.zeros(10, xp.float32)
    answers = xp.eye(10, dtype=xp.float32)[labels]
    for turn in range(PASSES * 3):
        order = xp.asarray(rng.permutation(len(images)))
        for start in range(0, len(order), 100):
            pick = order[start:start + 100]
            raw = images[pick] @ weights + bias
            guess = xp.exp(raw - raw.max(axis=1, keepdims=True))
            error = guess / guess.sum(axis=1, keepdims=True) - answers[pick]
            rate = 0.5 / (1 + turn) / len(pick)
            weights -= rate * images[pick].T @ error
            bias -= rate * error.sum(axis=0)
    if one_byte:  # one shared step does not change which digit wins, so it is not stored
        step = max(float(abs(weights).max()), float(abs(bias).max())) / 127
        weights, bias = xp.round(weights / step), xp.round(bias / step)
    return float(((test_images @ weights + bias).argmax(axis=1) == test_labels).mean())


# --- Running and recording --------------------------------------------------
def record(brain, name, result, folder):
    folder.mkdir(parents=True, exist_ok=True)
    number = 1
    while list(folder.glob(f"digits_{name}_{number:03d}.*")):
        number += 1
    path = folder / f"digits_{name}_{number:03d}.txt"
    note, extra = brain.final_values()
    values, total = on_cpu(brain.values), len(brain.values)
    if total > TEXT_LIMIT:
        path = path.with_suffix(".npz")
        np.savez_compressed(path, result=result, note=note, eyes=brain.eyes, values=values, **extra)
        print("  final values saved to", path)
        return
    lines = [f"AMABLE SI - DIGITS, VERSION {name.upper()}", "", result, note, "",
             "r1c1 to r3c3 are the 9 values. row and column are the patch's top left corner.", "",
             " ".join(f"{t:>10}" for t in ["cluster", "neuron", "row", "column", *extra]) + " "
             + " ".join(f"   r{r}c{c}" for r in (1, 2, 3) for c in (1, 2, 3))]
    for i in range(total):
        cells = [i // NEURONS + 1, i % NEURONS + 1, *brain.eyes[i], *(e[i] for e in extra.values())]
        lines.append(" ".join(f"{cell:>10}" for cell in cells) + " "
                     + " ".join(f"{value:7.3f}" for value in values[i]))
    with open(path, "x", encoding="utf-8") as file:
        file.write("\n".join(lines) + "\n")
    print("  final values saved to", path)


def run_a(images, labels, check, test, record_folder, seed, clusters):
    print("\nVERSION A: kill everyone who is wrong, after every image")
    brain = KillAndRevive(np.random.default_rng(seed), clusters)
    total = len(brain.values)
    print(f"  before: {accuracy(brain, *check):.1%} right")
    wiped = 0
    for i in range(IMAGES_A):
        survivors = brain.learn(images[i], labels[i])
        wiped += survivors == 0
        if i < 10 or i + 1 in (20, 50, 100, 300, IMAGES_A):
            print(f"  image {i + 1:4} (a {labels[i]}): {survivors:4} of {total} were right, "
                  f"{brain.kinds():4} kinds of neuron left, {accuracy(brain, *check):.1%} right after")
    result = accuracy(brain, *test)
    print(f"  times nobody was right: {wiped}")
    record(brain, "a", f"Right on the final test: {result:.2%}", record_folder)
    return result


def run_b(images, labels, check, test, record_folder, seed, clusters, replace, method, average):
    started = time.time()
    rng = np.random.default_rng(seed)
    brain = MixedBatch(rng, replace, clusters, method, average)
    for turn in range(PASSES):
        order = xp.asarray(rng.permutation(len(images)))
        for step, start in enumerate(range(0, len(order), BATCH), 1):
            pick = order[start:start + BATCH]
            brain.learn(images[pick], labels[pick])
            if turn == 0 and step in (1, 5, 20):
                print(f"  after {step * BATCH:6} images: {accuracy(brain, *check):.1%} right")
        print(f"  after pass {turn + 1}: {accuracy(brain, *check):.1%} right, "
              f"average neuron alone {float(brain.score.mean()):.1%}")
    result = accuracy(brain, *test)
    print(f"  took {time.time() - started:.0f} s")
    if replace:
        how = f"Neurons read by {method}, clusters decide by {'average' if average else 'votes'}"
        record(brain, "b", f"Right on the final test: {result:.2%}. {how}", record_folder)
    return result


def main(data_folder, record_folder, clusters=CLUSTERS, only_b=False, method="sum",
         average=False, seed=1):
    print("Running on", DEVICE)
    data = load(data_folder)
    images, labels = data["train_images"][:-HELD_BACK], data["train_labels"][:-HELD_BACK]
    check = data["train_images"][-HELD_BACK:], data["train_labels"][-HELD_BACK:]
    test = data["test_images"], data["test_labels"]
    print(f"{clusters * NEURONS:,} neurons in {clusters:,} clusters. {len(images)} images to learn "
          f"from, {len(check[0])} to follow progress, {len(test[0])} for the final test")
    shared = images, labels, check, test, record_folder, seed, clusters
    results = {}
    if not only_b:
        results["A: kill and revive"] = run_a(*shared)
    print("\nVERSION B: mixed batch, worst replaced")
    results["B: mixed batch, worst replaced"] = run_b(*shared, True, method, average)
    if not only_b:
        print("\nVERSION B without any killing")
        results["B without any killing"] = run_b(*shared, False, method, average)
        results["Standard model, 7,850 weights"] = standard_model(
            images, labels, *test, np.random.default_rng(seed))
    print("\nFINAL TEST, on images none of them had seen")
    print(f"  {'Pure guessing':32} about 10%")
    for name, result in results.items():
        print(f"  {name:32} {result:.2%}")
    return results


if __name__ == "__main__":
    options = argparse.ArgumentParser(description="Neurons with eyes vote on digits.")
    options.add_argument("--clusters", type=int, default=CLUSTERS, help="25 neurons in each")
    options.add_argument("--only-b", action="store_true", help="run only the mixed batch version")
    options.add_argument("--method", default="sum", help="how version B's neurons read a patch",
                         choices=["sum", "det-times", "det-plus", "det-matrix"])
    options.add_argument("--average", action="store_true",
                         help="version B's clusters decide by average response, not by votes")
    options.add_argument("--data", type=Path, default=HERE / "mnist")
    options.add_argument("--records", type=Path, default=HERE / "records")
    chosen = options.parse_args()
    main(chosen.data, chosen.records, chosen.clusters, chosen.only_b, chosen.method, chosen.average)
