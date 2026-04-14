import numpy as np

class MapManager:
    # Constants for terrain types
    FLAT = 0
    HILL = 1
    MOUNTAIN = 2

    def __init__(self, size):
        self.size = size
        self.grid = {}
        self._generate_map()

    def _generate_map(self):
        """Randomly populates the hex grid with terrain types."""
        for q in range(-self.size, self.size + 1):
            for r in range(-self.size, self.size + 1):
                if abs(q + r) <= self.size:
                    val = np.random.random()
                    if val < 0.12:    # 12% Mountains
                        t_type = self.MOUNTAIN
                    elif val < 0.30:  # 18% Hills
                        t_type = self.HILL
                    else:
                        t_type = self.FLAT
                    self.grid[(q, r)] = t_type

    def get_terrain(self, pos):
        """Returns terrain type at [q, r]. Defaults to FLAT if off-map."""
        return self.grid.get(tuple(pos), self.FLAT)

    def is_passable(self, pos):
        """Mountains block movement."""
        return self.get_terrain(pos) != self.MOUNTAIN

    def get_combat_multiplier(self, pos):
        """Hills provide a defensive bonus (incoming damage * 0.5)."""
        return 0.5 if self.get_terrain(pos) == self.HILL else 1.0

    def get_color(self, t_type):
        """Colors for the Pygame renderer."""
        if t_type == self.MOUNTAIN: return (80, 80, 80)    # Dark Grey
        if t_type == self.HILL: return (101, 67, 33)      # Dark Brown
        return (34, 139, 34)                             # Forest Green