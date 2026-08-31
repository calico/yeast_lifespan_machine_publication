import matplotlib.pyplot as plt
import matplotlib.colors as mp_colors
import matplotlib.cm as cm
import numpy as np

# Color maps
class Number2Color:
    """ Utility for converting an number into a matplotlib color."""
    def __init__(self, min_val=0, max_val=100, color_map="viridis"):
        self.min = min_val
        self.max = max_val
        self.color_map_name = color_map
        self.color_map = [
            mp_colors.to_rgb(c)
            for c in plt.get_cmap(self.color_map_name)(np.linspace(0, 1, 100))
        ]
        self.mappable = cm.ScalarMappable(
            cmap=self.color_map_name, norm=mp_colors.Normalize(min_val, max_val)
        )

    def get_color(self, rdnacn):
        """ Provide a number and get a color """
        idx = int(round(100 * (rdnacn - self.min) / (self.max - self.min)))
        idx = max(0, idx)
        idx = min(99, idx)
        return self.color_map[idx]

    def __call__(self, val):
        return self.get_color(val)
    
def add_on_color_bar(cax, val_lim=None, c_lim=None, cmap="viridis"):
    data = np.tile(np.linspace(*val_lim, 1000), [1, 1]).transpose()
    cax.pcolormesh(data, cmap=cmap, vmin=c_lim[0], vmax=c_lim[1])
    cax.axis("off")
    ax2 = cax.twinx()
    ax2.set_ylim()
    ax2.set_ylim(*val_lim)
    ax2.yaxis.tick_left()
    return ax2


# Create universal color generators
percentile2c_viridis = Number2Color()
percentile2c = percentile2c_viridis  # default
percentile2c_magma = Number2Color(color_map="magma")