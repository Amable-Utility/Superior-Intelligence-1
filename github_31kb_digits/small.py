"""The team clusters squeezed into one small file: 0.25 MB, or --size 31 or --size 8 (KB).

Train and save:              .venv\\Scripts\\python small.py
Only test the saved file:    .venv\\Scripts\\python small.py --test

EXPLANATION.md, sections 15 to 19, describes every rule.
"""

import argparse
import time

import numpy as np

from digits import DEVICE, HELD_BACK, HERE, NEURONS, load, on_cpu, xp
from teams import SHARPNESS, Teams, train

# Bytes, sizes set by the user. The standard model takes 31,400, or 7,850 at 1 byte per number.
LIMITS = {250: 250_000, 31: 31_400, 8: 7_850}

# --- Chosen by Claude, not by the user. Change freely. ----------------------
SPLIT = {250: (25, 39), 31: (15, 7), 8: (6, 4)}  # clusters, and memories per digit in each
CANDIDATES = 196      # clusters that compete for the places: one on every possible spot
JUDGES = 5000         # training images used to judge the candidates
SMALL_PASSES = 8
PUSH = 0.1            # how far a mistake moves the two memories involved
VALUE_STEP = 1 / 127  # neuron values lie between -1 and 1
REPORT_STEP = 3 / 127  # reports lie between -3 and 3
HEADER = 8            # bytes: number of clusters, then memories per digit


class SmallTeams(Teams):
    """With few memories, each has to cover many ways of writing a digit. So a mistake does not
    replace a memory: it pulls the closest memory of the right digit nearer to the image, and
    pushes the wrong one that matched away from it."""

    push = PUSH

    def __init__(self, rng, clusters, memories, **options):
        super().__init__(rng, clusters, memories, renew=False, **options)

    def _update_memories(self, view, labels, group):
        if self.push:
            self._correct(view, labels, group)
        super()._update_memories(view, labels, group)

    def _correct(self, view, labels, group):
        memory = self.memory[group]
        gap = self._mismatch(self._report(view, self.team[group]),
                             self._report(memory, self.team[group]))
        slots = xp.arange(memory.shape[1])
        same = self.slot_digit == labels[:, None]
        matched = gap.argmin(axis=2)
        wanted = xp.where(same, gap, xp.inf).argmin(axis=2)
        wrong = matched != wanted
        wrong &= self.slot_digit[matched] != labels
        flat = view.reshape(*view.shape[:2], -1)
        for chosen, direction in ((wanted, 1), (matched, -1)):
            link = ((chosen[:, :, None] == slots) & wrong[:, :, None]).astype(xp.float32)
            count = link.sum(axis=1)[:, :, None]
            total = (link.transpose(0, 2, 1) @ flat)
            old = memory.reshape(*memory.shape[:2], -1)
            shift = (total - count * old) / xp.maximum(count, 1)
            memory = (old + direction * self.push * shift).reshape(memory.shape)
        self.memory[group] = memory

    def compete(self, images, labels, survivors):
        """Kills whole clusters one at a time: always the one whose loss leaves the others with
        the most right answers together."""
        beliefs = xp.concatenate([xp.concatenate(
            [self.confidence(images[i:i + 500], group) for i in range(0, len(images), 500)],
            axis=1) for group in self._groups()])
        alive, total = list(range(len(beliefs))), beliefs.sum(axis=0)
        while len(alive) > survivors:
            without = total - beliefs[xp.asarray(alive)]
            right = (without.argmax(axis=2) == labels).sum(axis=1)
            killed = alive.pop(int(right.argmax()))
            total = total - beliefs[killed]
        keep = xp.asarray(alive)
        for name in ("pixels", "team", "memory", "seen", "used", "right", "helps"):
            setattr(self, name, getattr(self, name)[keep])
        self.eyes = self.eyes.reshape(len(beliefs), -1, 2)[alive].reshape(-1, 2)
        self.survived = alive  # which of the candidates are left, by their old number
        self.corner = self.corner[alive]


def grow(rng, images, labels, clusters, memories, candidates=None, passes=SMALL_PASSES, check=None):
    """Trains a model. With candidates, that many clusters train for one pass, compete, and only
    the survivors carry on."""
    brain = SmallTeams(rng, candidates or clusters, memories)
    if candidates:
        train(brain, images, labels, 1)
        brain.compete(images[:JUDGES], labels[:JUDGES], clusters)
    train(brain, images, labels, passes, check)
    return brain


class Packed:
    """What is left after training: one byte per number, and reports instead of pixels."""

    def __init__(self, corner, team, reports, typical):
        self.corner, self.team, self.reports, self.typical = corner, team, reports, typical

    @classmethod
    def from_teams(cls, brain, images):
        def to_byte(array, step):
            return np.clip(np.round(on_cpu(array) / step), -127, 127).astype(np.int8)

        packed = cls(brain.corner.astype(np.uint8), to_byte(brain.team, VALUE_STEP), None, None)
        team = packed._team()
        reports, typical = [], []
        for c in range(len(team)):
            remembered = brain._report(brain.memory[c:c + 1], team[c:c + 1])[0]
            reports.append(to_byte(remembered, REPORT_STEP))
        packed.reports = np.stack(reports)
        for c in range(len(team)):  # how large a mismatch is normal for this cluster
            typical.append(float(packed._gaps(images, c).min(axis=1).mean()))
        packed.typical = np.array(typical, dtype=np.float32)
        return packed

    def _team(self):
        return xp.asarray(self.team, xp.float32) * VALUE_STEP

    def _gaps(self, images, c):
        """Image x digit: the mismatch with the closest memory of each digit."""
        row, column = (int(n) for n in self.corner[c])
        area = images.reshape(-1, 28, 28)[:, row:row + 15, column:column + 15]
        tiles = area.reshape(-1, 5, 3, 5, 3).transpose(0, 1, 3, 2, 4).reshape(-1, NEURONS, 9)
        seen = (tiles * self._team()[c]).sum(axis=2)
        known = xp.asarray(self.reports[c], xp.float32) * REPORT_STEP
        gap = (seen ** 2).sum(axis=1)[:, None] + (known ** 2).sum(axis=1) - 2 * seen @ known.T
        return gap.reshape(len(images), 10, -1).min(axis=2)

    def answer(self, images):
        total = xp.zeros((len(images), 10), xp.float32)
        for c in range(len(self.team)):
            gap = self._gaps(images, c)
            gap -= gap.min(axis=1, keepdims=True)
            belief = xp.exp(-SHARPNESS * gap / (float(self.typical[c]) + 1e-6))
            total += belief / belief.sum(axis=1, keepdims=True)
        return total.argmax(axis=1)

    def accuracy(self, images, labels):
        return float((self.answer(images) == labels).mean())

    def to_bytes(self):
        header = np.array([len(self.team), self.reports.shape[1] // 10], dtype=np.uint32)
        parts = (header, self.corner, self.team, self.reports, self.typical)
        return b"".join(part.tobytes() for part in parts)

    @classmethod
    def from_bytes(cls, data):
        clusters, memories = (int(n) for n in np.frombuffer(data, np.uint32, 2))
        shapes = [((clusters, 2), np.uint8), ((clusters, NEURONS, 9), np.int8),
                  ((clusters, 10 * memories, NEURONS), np.int8), ((clusters,), np.float32)]
        parts, at = [], HEADER
        for shape, kind in shapes:
            count = int(np.prod(shape))
            parts.append(np.frombuffer(data, kind, count, at).reshape(shape))
            at += parts[-1].nbytes
        if at != len(data):
            raise SystemExit("The saved file is damaged or incomplete")
        return cls(*parts)


def main():
    options = argparse.ArgumentParser(description="Team clusters in one small file.")
    options.add_argument("--test", action="store_true", help="only test the saved file")
    options.add_argument("--size", type=int, choices=sorted(SPLIT), default=250, help="in KB")
    chosen = options.parse_args()
    only_test, limit = chosen.test, LIMITS[chosen.size]
    clusters, memories = SPLIT[chosen.size]
    file = HERE / "brain" / ("digits_small.bin" if chosen.size == 250 else f"digits_{chosen.size}kb.bin")
    print("Running on", DEVICE)
    data = load(HERE / "mnist")
    if not only_test:
        images, labels = data["train_images"][:-HELD_BACK], data["train_labels"][:-HELD_BACK]
        check = data["train_images"][-HELD_BACK:], data["train_labels"][-HELD_BACK:]
        started = time.time()
        print(f"{clusters * NEURONS:,} neurons in {clusters} clusters, "
              f"{memories} memories per digit in each")
        brain = grow(np.random.default_rng(1), images, labels, clusters, memories,
                     CANDIDATES, check=check)
        saved = Packed.from_teams(brain, images[:2000]).to_bytes()
        if len(saved) > limit:
            raise SystemExit(f"{len(saved):,} bytes is over the limit of {limit:,}")
        file.parent.mkdir(exist_ok=True)
        file.write_bytes(saved)
        print(f"  took {time.time() - started:.0f} s, saved to {file}")
    if not file.is_file():
        raise SystemExit("Nothing saved yet. Run small.py without --test first.")
    saved = file.read_bytes()
    result = Packed.from_bytes(saved).accuracy(data["test_images"], data["test_labels"])
    print(f"\nFile size: {len(saved):,} bytes")
    print(f"FINAL TEST, read back from the file, on images it had not seen: {result:.2%}")


if __name__ == "__main__":
    main()
