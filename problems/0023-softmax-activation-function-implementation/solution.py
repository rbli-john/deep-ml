import math
from functools import reduce

def softmax(scores: list[float]) -> list[float]:
    # Your code here
    max_s = max(scores)
    
    den = reduce(lambda acc, s: acc + math.exp(s-max_s), scores, 0)
    sf_max = map(lambda s: math.exp(s-max_s) / den, scores)
    return sf_max

    