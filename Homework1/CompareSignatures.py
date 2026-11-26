class CompareSignatures:
    def similarity(signature1, signature2):
        if len(signature1) != len(signature2):
            raise ValueError("Signatures must have the same length")
        if not signature1:
            raise ValueError("Signatures must not be empty")
        matches = 0

        for a, b in zip(signature1, signature2):
            if a == b:
                matches += 1

        return matches / len(signature1)
