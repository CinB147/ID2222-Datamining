class Shingling:

    def __init__(self, k):
        if k < 1:
            raise ValueError("k must be positive")
        self.k = k

    def get_shingles(self, text):
        # Lowercase and replace repeated whitespace with one space
        text = " ".join(text.lower().split())
        
        shingles = set()
        #moves though the text and creates a shingle of length k at each position eg, len(text) = 10 and k = 3 them 6-3+1 = 4 start position
        for i in range(len(text) - self.k + 1):
            shingle = text[i:i + self.k]
            shingles.add(shingle)
            
        return shingles # returns set of shingles

    def hash_shingles(self, shingle):
        return abs(hash(shingle))

    def get_hashed_shingles(self, text):
        shingles = self.get_shingles(text)
        hashed_shingles = set()
        for shingle in shingles:
            hash_value = self.hash_shingles(shingle)
            hashed_shingles.add(hash_value)
            
        return sorted(hashed_shingles)
