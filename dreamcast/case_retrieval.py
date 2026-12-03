"""Rank stored cases by Pearson similarity of observed target sequences."""
from math import sqrt
from statistics import fmean


def resample(values, length):
    if len(values) == length:
        return values
    result = []
    for index in range(length):
        position = index * (len(values) - 1) / (length - 1)
        left = int(position)
        right = min(left + 1, len(values) - 1)
        result.append(values[left] + (position - left) * (values[right] - values[left]))
    return result


def pearson(left, right):
    if min(len(left), len(right)) < 2:
        return None
    length = max(len(left), len(right))
    left, right = resample(left, length), resample(right, length)
    mx, my = fmean(left), fmean(right)
    x, y = [value - mx for value in left], [value - my for value in right]
    norm = sqrt(sum(value*value for value in x)) * sqrt(sum(value*value for value in y))
    return max(-1.0, min(1.0, sum(a*b for a, b in zip(x, y)) / norm)) if norm else None


def top_cases(cases, scores, case_key, recent_key):
    available = [(scores[case_key(case)], recent_key(case), case)
                 for case in cases if scores.get(case_key(case)) is not None]
    available.sort(key=lambda item: item[:2], reverse=True)
    return [case for _, _, case in available[:2]]
