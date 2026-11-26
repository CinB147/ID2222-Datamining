import time
from collections import Counter
from itertools import combinations


def readfile(filename):
    transactions = []
    with open(filename, "r", encoding="utf-8") as f:
        for line in f:
            items = line.split()
            if items:
                transactions.append(tuple(sorted({int(x) for x in items})))
    return transactions

def sort_rules(rule):
    return (-rule[3], -rule[2], rule[0], rule[1])


def generate_candidates(prev_frequent, k):
    """Generate size-k candidate itemsets from frequent (k-1)-itemsets."""
    prev_set = set(prev_frequent)
    prev_list = sorted(prev_set)
    candidates = set()

    for i in range(len(prev_list)):
        for j in range(i + 1, len(prev_list)):
            # Join step: combine itemsets that share their first k - 2 items
            if prev_list[i][:-1] == prev_list[j][:-1]:
                candidate = prev_list[i] + (prev_list[j][-1],)
                # Prune step: keep only if every (k - 1)-subset is frequent
                if all(sub in prev_set for sub in combinations(candidate, k - 1)):
                    candidates.add(candidate)
            else:
                break

    return candidates


def apriori(transactions, min_support):
    transection_list = []
    for tx in transactions:
        unique_items = set(tx)
        sorted_items = sorted(unique_items)
        transection_list.append(tuple(sorted_items))

    counts = Counter() # count single items
    for tx in transection_list:
        for item in tx:
            counts[item] += 1

    frequent = {} 

    for item in sorted(counts): # keep items that meet the minimum support
        count = counts[item]
        if count >= min_support:
            frequent[(item,)] = count

    all_frequent = {}
    k = 1

    while frequent:
        all_frequent[k] = frequent

        valid_items = set()  # Keep only items that appear in frequent itemsets

        for itemset in frequent:
            for item in itemset:
                valid_items.add(item)
            
        new_transection_list = [] # Remove items that are not frequent
        
        for tx in transection_list:
            if len(tx) > k:
                new_tx = []
                for item in tx:
                    if item in valid_items:
                        new_tx.append(item)
                new_transection_list.append(tuple(new_tx))

        transection_list = new_transection_list

        k += 1
        counts = Counter()

        if k == 2: # Every pair of frequent 1-items is a candidate
            for tx in transection_list:
                for pair in combinations(tx, 2):
                    counts[pair] += 1
        else:
            candidates = generate_candidates(frequent.keys(), k)
            if not candidates:
                break
            cand_items = {item for cand in candidates for item in cand}
            for tx in transection_list:
                filtered = [item for item in tx if item in cand_items]
                if len(filtered) >= k:
                    for comb in combinations(filtered, k):
                        if comb in candidates:
                            counts[comb] += 1

        frequent = {
            itemset: count
            for itemset, count in sorted(counts.items())
            if count >= min_support
        }

    return all_frequent


def association_rules(frequent_itemsets, min_confidence):
    #flat lookup table: itemset -> support count
    support_lookup = {}
    for level in frequent_itemsets.values():
        support_lookup.update(level)
        print(f"Level {len(level)}: {len(level)} itemsets")

    rules = []

    for k, level in frequent_itemsets.items():
        if k < 2:
            continue

        for itemset, itemset_support in level.items():
            # Start with 1-item RHS candidates H_1
            rhs_candidates = [(item,) for item in itemset]
            m = 1

            while rhs_candidates and m < k:
                valid_rhs = []
                for rhs_j in sorted(rhs_candidates):
                    rhs_j_set = set(rhs_j)
                    lhs_I = tuple(x for x in itemset if x not in rhs_j_set)
                    confidence = itemset_support / support_lookup[lhs_I]

                    if confidence >= min_confidence:
                        rules.append((lhs_I, rhs_j, itemset_support, confidence))
                        valid_rhs.append(rhs_j)

                m += 1
                if m < k and len(valid_rhs) >= 2:
                    rhs_candidates = generate_candidates(valid_rhs, m)
                else:
                    break

    rules.sort(key=sort_rules) # sort list of association rules, strongest rule first
    return rules


if __name__ == "__main__":
    DATASET = "data/T10I4D100K.dat"
    MIN_SUPPORT = 2000  # minimum support count s 
    MIN_CONFIDENCE = 0.7  # minimum confidence c

    start = time.time()
    transactions = readfile(DATASET)
    frequent_itemsets = apriori(transactions, MIN_SUPPORT)
    rules = association_rules(frequent_itemsets, MIN_CONFIDENCE)
    elapsed = time.time() - start

    total_itemsets = sum(len(level) for level in frequent_itemsets.values())
    print(f"Dataset: {DATASET} ({len(transactions)} transactions)")
    print(f"Minimum support s = {MIN_SUPPORT}, minimum confidence c = {MIN_CONFIDENCE}")
    print(f"Frequent itemsets: {total_itemsets}, Association rules: {len(rules)} (in {elapsed:.2f} s)\n")

    for k, itemsets in frequent_itemsets.items():
        print(f"Frequent {k}-itemsets ({len(itemsets)}):")
        sorted_items = sorted(itemsets.items(), key=lambda x: (-x[1], x[0]))
        for itemset, support in sorted_items[:10]:
            print(f"  {set(itemset)} -> support: {support}")
        if len(sorted_items) > 10:
            print(f"  ... ({len(sorted_items) - 10} more)")
        print()

    print(f"Association rules with support >= {MIN_SUPPORT} and confidence >= {MIN_CONFIDENCE} ({len(rules)}):")
    for lhs_I, rhs_j, support, confidence in rules:
        print(
            f"  {set(lhs_I)} -> {set(rhs_j)} "
            f"(support: {support}, confidence: {confidence:.4f})"
        )
