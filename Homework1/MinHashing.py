import random


class MinHashing:
    def __init__(self, num_hashes, seed=42):
        if num_hashes < 1:
            raise ValueError("num_hashes must be positive")
        self.num_hashes = num_hashes
        self.prime = 4294967311  #Big prime larger than every 32-bit shingle hash
        rng = random.Random(seed)
        self.hash_functions = [
            (rng.randrange(1, self.prime), rng.randrange(self.prime))
            for _ in range(num_hashes)
        ]

    def compute_minhash_signature(self, shingles):
        shingles = set(shingles)

        # Use the same hash functions for every document being compared
        # The prime is an empty-set marker; real hash values are smaller
        if not shingles:
            return [self.prime] * self.num_hashes

        signature = []

        for a, b in self.hash_functions:
            hash_values = []

            for x in shingles:
                hash_value = (a * x + b) % self.prime
                hash_values.append(hash_value)

            minimum_hash = min(hash_values)
            signature.append(minimum_hash)

        return signature