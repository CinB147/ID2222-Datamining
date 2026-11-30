import random


class Reservoir: #reservoir sampling (Vitter's Algorithm R) for up to M stream items

    def __init__(self, M, seed=None):
        if M <= 0:
            raise ValueError("M must be a positive integer")
        self.M = M
        self.t = 0
        self.sample = []
        self.rng = random.Random(seed)

    def __len__(self):
        return len(self.sample)

    def add(self, item): #Process one item from the stream; returns (inserted, evicted)
        self.t += 1
        if self.t <= self.M:
            self.sample.append(item)
            return True, None

        if self.rng.random() < self.M / self.t:
            idx = self.rng.randrange(self.M)
            evicted = self.sample[idx]
            self.sample[idx] = item
            return True, evicted

        return False, None


def reservoir_sampling(stream, M, seed=None): #Select up to M items uniformly at random from a stream in one pass
    sampler = Reservoir(M, seed=seed)
    for item in stream:
        sampler.add(item)
    return sampler.sample
