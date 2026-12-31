"""Digit clusters that work as teams: 314 clusters of 25 neurons, on the GPU.

A cluster's 25 neurons sit side by side and watch one 15x15 area. Each only reports how
strongly it sees its own pattern. The cluster reads the 25 reports together, compares them with
combinations it remembers, and gives every digit a confidence.

Run: .venv\\Scripts\\python teams.py      EXPLANATION.md, section 14, describes every rule.
"""

import time

import numpy as np

from digits import (CLUSTERS, DEVICE, HELD_BACK, HERE, NEURONS, load, on_cpu, record, xp)

# --- Chosen by Claude, not by the user. Change freely. ----------------------
MEMORIES = 40       # combinations a cluster remembers for each digit
BATCH = 1000        # images shown before memories and neurons are updated
PASSES = 3          # times through the training images
CHANGE = 0.3        # size of the random change made to a copied neuron
JUDGED_ON = 300     # images used to judge how much each neuron helps
SHARPNESS = 8.0     # how strongly a cluster prefers its closest match
GROUP = 80          # clusters worked on at once, to limit GPU memory


class Teams:
    def __init__(self, rng, clusters=CLUSTERS, memories=MEMORIES, replace=True, renew=True):
        self.rng, self.memories, self.replace, self.renew = rng, memories, replace, renew
        # Each cluster's area: its top left corner, spread evenly over the 14x14 possible ones.
        spots = np.concatenate([rng.permutation(196) for _ in range(clusters // 196 + 1)])
        self.corner = np.stack(np.divmod(spots[:clusters], 14), axis=1)
        tiles = np.array([(3 * r, 3 * c) for r in range(5) for c in range(5)])
        self.eyes = (self.corner[:, None] + tiles).reshape(-1, 2)
        inside = np.array([r * 28 + c for r in range(3) for c in range(3)])
        starts = self.eyes[:, 0] * 28 + self.eyes[:, 1]
        # pixels[cluster, neuron, 9]
        self.pixels = xp.asarray((starts[:, None] + inside).reshape(clusters, NEURONS, 9))
        self.team = self._unit(xp.asarray(rng.normal(size=(clusters, NEURONS, 9)), xp.float32))
        slots = 10 * memories
        self.slot_digit = xp.arange(slots) // memories
        # A memory keeps the (averaged) pixels it came from, so that it can be read again
        # correctly after a neuron changes.
        self.memory = None
        self.seen = xp.zeros((clusters, slots), xp.float32)   # images averaged into it
        self.used = xp.zeros((clusters, slots), xp.float32)   # times it was the closest match
        self.right = xp.zeros((clusters, slots), xp.float32)  # ... and gave the right digit
        self.helps = xp.zeros((clusters, NEURONS), xp.float32)
        self.swaps = [0, 0]  # tried, kept
        self.random = xp.random.default_rng(int(rng.integers(2**31)))

    @staticmethod
    def _unit(values):
        """Every neuron's 9 values keep the same total size, so none wins by being huge."""
        return values / xp.sqrt((values ** 2).sum(axis=-1, keepdims=True))

    def _groups(self):
        return [slice(i, i + GROUP) for i in range(0, len(self.team), GROUP)]

    def _view(self, images, group):
        """What each cluster looks at: cluster x image x neuron x 9 pixels."""
        return images[:, self.pixels[group]].transpose(1, 0, 2, 3)

    @staticmethod
    def _report(view, team):
        """Each neuron's pixels times its values, added up: cluster x image x neuron."""
        return (view * team[:, None]).sum(axis=-1)

    @staticmethod
    def _mismatch(reports, remembered):
        """How different each image is from each memory: cluster x image x memory."""
        own = (reports ** 2).sum(axis=-1)[:, :, None]
        other = (remembered ** 2).sum(axis=-1)[:, None, :]
        return own + other - 2 * reports @ remembered.transpose(0, 2, 1)

    def confidence(self, images, group):
        """Cluster x image x digit, adding up to 1 over the digits."""
        reports = self._report(self._view(images, group), self.team[group])
        remembered = self._report(self.memory[group], self.team[group])
        gap = self._mismatch(reports, remembered)
        gap = gap.reshape(*gap.shape[:2], 10, self.memories).min(axis=3)
        closest = gap.min(axis=2, keepdims=True)
        typical = closest.mean(axis=1, keepdims=True) + 1e-6
        belief = xp.exp(-SHARPNESS * (gap - closest) / typical)
        return belief / belief.sum(axis=2, keepdims=True)

    def answer(self, images):
        total = xp.zeros((len(images), 10), xp.float32)
        for group in self._groups():
            total += self.confidence(images, group).sum(axis=0)
        return total.argmax(axis=1)

    def accuracy(self, images, labels):
        right = sum(int((self.answer(images[i:i + 500]) == labels[i:i + 500]).sum())
                    for i in range(0, len(images), 500))
        return right / len(images)

    def learn(self, images, labels):
        if self.memory is None:
            self._first_memories(images, labels)
            return
        for group in self._groups():
            view = self._view(images, group)
            if self.replace:
                self._improve_team(view[:, :JUDGED_ON], labels[:JUDGED_ON], group)
            self._update_memories(view, labels, group)

    def _first_memories(self, images, labels):
        cpu = on_cpu(labels)
        clusters, slots = self.seen.shape
        chosen = np.empty((clusters, slots), dtype=int)
        for d in range(10):
            options = np.flatnonzero(cpu == d)
            for c in range(clusters):
                chosen[c, d * self.memories:(d + 1) * self.memories] = self.rng.choice(
                    options, self.memories, replace=len(options) < self.memories)
        self.memory = xp.zeros((clusters, slots, self.pixels.shape[1], 9), xp.float32)
        for c in range(clusters):
            self.memory[c] = images[xp.asarray(chosen[c])][:, self.pixels[c]]
        self.seen[:] = 1

    def _improve_team(self, view, labels, group):
        """Finds the neuron that helps its cluster least, tries a changed copy of the most
        helpful one in its place, and switches back unless the cluster got better."""
        team, memory = self.team[group], self.memory[group]
        reports, remembered = self._report(view, team), self._report(memory, team)
        gap = self._mismatch(reports, remembered)

        def share_right(gaps):
            return (self.slot_digit[gaps.argmin(axis=2)] == labels).mean(axis=1)

        before = share_right(gap)
        helps = xp.empty(team.shape[:2], xp.float32)
        for n in range(team.shape[1]):  # how much worse is the cluster without this neuron?
            part = (reports[:, :, n, None] - remembered[:, None, :, n]) ** 2
            helps[:, n] = before - share_right(gap - part)
        self.helps[group] = 0.9 * self.helps[group] + 0.1 * helps
        every = xp.arange(len(team))
        worst, best = self.helps[group].argmin(axis=1), self.helps[group].argmax(axis=1)
        change = xp.asarray(self.rng.normal(size=(len(team), 9)) * CHANGE / 3, xp.float32)
        copy = self._unit(team[every, best] + change)
        new_report = (view[every, :, worst] * copy[:, None]).sum(axis=-1)
        new_memory = (memory[every, :, worst] * copy[:, None]).sum(axis=-1)
        old = (reports[every, :, worst][:, :, None] - remembered[every, :, worst][:, None]) ** 2
        new = (new_report[:, :, None] - new_memory[:, None]) ** 2
        better = share_right(gap - old + new) > before
        keep = xp.flatnonzero(better)
        first = group.start
        self.team[first + keep, worst[keep]] = copy[keep]
        self.helps[first + keep, worst[keep]] = 0
        self.swaps[0] += len(team)
        self.swaps[1] += int(len(keep))

    def _update_memories(self, view, labels, group):
        """Small mismatch: blend the image into the closest memory. Wrong digit: replace the
        least useful memory of the right digit with this image."""
        team, memory = self.team[group], self.memory[group]
        gap = self._mismatch(self._report(view, team), self._report(memory, team))
        closest = gap.argmin(axis=2)
        right = self.slot_digit[closest] == labels
        slots = memory.shape[1]
        match = (closest[:, :, None] == xp.arange(slots)).astype(xp.float32)
        self.used[group] += match.sum(axis=1)
        match *= right[:, :, None]
        joined = match.sum(axis=1)
        self.right[group] += joined
        clusters, shown = view.shape[:2]
        added = (match.transpose(0, 2, 1) @ view.reshape(clusters, shown, -1)).reshape(memory.shape)
        seen = self.seen[group] + joined
        memory += (added - joined[:, :, None, None] * memory) / seen[:, :, None, None]
        self.seen[group] = seen
        if self.renew:
            useful = (self.right[group] + 1) / (self.used[group] + 2)
            every = xp.arange(clusters)
            for d in range(10):
                missed = ~right & (labels == d)
                pick = (self.random.random(missed.shape) * missed).argmax(axis=1)
                span = slice(d * self.memories, (d + 1) * self.memories)
                slot = useful[:, span].argmin(axis=1) + span.start
                some = xp.flatnonzero(missed.any(axis=1))
                memory[some, slot[some]] = view[some, pick[some]]
                for table, start in ((self.seen, 1), (self.used, 0), (self.right, 0)):
                    table[group.start + every[some], slot[some]] = start
        self.memory[group] = memory

    # What the shared record function needs.
    @property
    def values(self):
        return self.team.reshape(-1, 9)

    def final_values(self):
        note = (f"Neuron swaps tried {self.swaps[0]}, kept {self.swaps[1]}. "
                "helps = how much its cluster gains from this neuron")
        return note, {"helps": np.round(on_cpu(self.helps).ravel().astype(float), 4)}


def train(brain, images, labels, passes=PASSES, check=None):
    for turn in range(passes):
        order = xp.asarray(brain.rng.permutation(len(images)))
        for step, start in enumerate(range(0, len(order), BATCH), 1):
            pick = order[start:start + BATCH]
            brain.learn(images[pick], labels[pick])
            if check and turn == 0 and step in (1, 5, 20):
                print(f"  after {step * BATCH:6} images: {brain.accuracy(*check):.1%} right")
        if check:
            print(f"  after pass {turn + 1}: {brain.accuracy(*check):.1%} right")


def main(seed=1):
    print("Running on", DEVICE)
    data = load(HERE / "mnist")
    images, labels = data["train_images"][:-HELD_BACK], data["train_labels"][:-HELD_BACK]
    check = data["train_images"][-HELD_BACK:], data["train_labels"][-HELD_BACK:]
    print(f"TEAMS: {CLUSTERS * NEURONS:,} neurons in {CLUSTERS} clusters, "
          f"{MEMORIES} memories per digit in each")
    started = time.time()
    brain = Teams(np.random.default_rng(seed))
    train(brain, images, labels, check=check)
    result = brain.accuracy(data["test_images"], data["test_labels"])
    print(f"  took {time.time() - started:.0f} s, neuron swaps kept: "
          f"{brain.swaps[1]} of {brain.swaps[0]}")
    print(f"\nFINAL TEST, on images it had not seen: {result:.2%}")
    record(brain, "teams", f"Right on the final test: {result:.2%}", HERE / "records")


if __name__ == "__main__":
    main()