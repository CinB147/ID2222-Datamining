class CompareSets:
    def __init__(self, set1, set2):
        self.set1 = set(set1)
        self.set2 = set(set2)

    def jaccard_similarity(self):
        union = self.set1 | self.set2
        # Define two empty sets as identical
        if not union:
            return 1.0
        return len(self.set1 & self.set2) / len(union)
