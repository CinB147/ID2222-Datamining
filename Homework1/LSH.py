from itertools import combinations

class LSH:
    def __init__(self, num_bands):
        if num_bands < 1:
            raise ValueError("num_bands must be positive")
        self.num_bands = num_bands

    def get_candidate_pairs(self, signatures, split_index=None):
        if split_index is not None and not 0 <= split_index <= len(signatures):
            raise ValueError("split_index must be within the document list")
        if not signatures:
            return set()
        length = len(signatures[0])
        if length == 0 or length % self.num_bands != 0:
            raise ValueError("Signature length must be divisible by num_bands")
        if any(len(signature) != length for signature in signatures):
            raise ValueError("Signatures must have the same length")

        rows = length // self.num_bands
        candidates = set()
        for band in range(self.num_bands):
            buckets = {}
            start = band * rows
            for doc_id, signature in enumerate(signatures):
                #dictionaries hash these tuples and check equality on collisions
                key = tuple(signature[start:start + rows])
                buckets.setdefault(key, []).append(doc_id)
            for bucket in buckets.values():
                if split_index is None:
                    candidates.update(combinations(bucket, 2))
                else:
                    ai_documents = [i for i in bucket if i < split_index]
                    human_documents = [j for j in bucket if j >= split_index]
                    candidates.update((i, j) for i in ai_documents for j in human_documents)
        return candidates
