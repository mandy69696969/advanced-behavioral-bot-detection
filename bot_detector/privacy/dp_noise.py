import numpy as np

class DifferentialPrivacy:
    def __init__(self, epsilon=0.1):
        self.epsilon = epsilon

    def add_noise(self, value: float, sensitivity: float = 1.0) -> float:
        """
        Add Laplacian noise to a value.
        """
        beta = sensitivity / self.epsilon
        noise = np.random.laplace(0, beta)
        return value + noise

    def perturb_coords(self, events: list) -> list:
        """
        Minimally perturb mouse coordinates to prevent pixel-perfect re-identification.
        """
        for e in events:
            if 'x' in e and 'y' in e:
                e['x'] += np.random.normal(0, 0.5)
                e['y'] += np.random.normal(0, 0.5)
        return events
