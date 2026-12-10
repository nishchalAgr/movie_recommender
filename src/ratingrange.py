from dataclasses import dataclass

@dataclass(frozen=True)
class RatingRange:
    weight: float = 1.0
    low: float = 0.0
    high: float = 5.0
    max_count: int = 25