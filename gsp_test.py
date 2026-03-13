import numpy as np
import matplotlib.pyplot as plt
from pygsp import graphs, filters, plotting, utils

G = graphs.Bunny()
k = filters.me
g = filters.Gabor(G, np.ones([5, 5]))
s = np.zeros(G.N)
DELTA = 20
s[DELTA] = 1
s = g.filter(s, method = 'chebyshev')
fig = plt.figure(figsize=(10, 3))
for i in range(g.Nf):
    ax = fig.add_subplot(1, g.Nf, i+1, projection='3d')
    _ = G.plot(s[:, i], colorbar=False, ax=ax)
    ax.set_axis_off()
fig.tight_layout()
plt.show()