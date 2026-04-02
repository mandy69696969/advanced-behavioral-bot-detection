import time
from collections import defaultdict, deque

class RateMonitor:
    def __init__(self, window_size=60, threshold=100):
        self.window_size = window_size
        self.threshold = threshold
        self.traffic = defaultdict(deque) # ip -> history

    def log_request(self, identifier: str) -> bool:
        """
        Log a request and return True if it exceeds threshold.
        """
        now = time.time()
        history = self.traffic[identifier]
        
        # Clean old requests
        while history and history[0] < now - self.window_size:
            history.popleft()
            
        history.append(now)
        return len(history) > self.threshold

    def get_rps(self, identifier: str) -> float:
        history = self.traffic[identifier]
        if not history: return 0.0
        return len(history) / self.window_size
