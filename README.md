# JamPack

Tools for building **disordered elastic (spring) networks from jammed sphere packings** and setting them up for **allostery-inspired tuning**: a strain applied across a *source* pair of nodes should produce a desired strain across a distant *target* pair.

The code has three layers, each building on the one before:

| File | Class | What it does |
|---|---|---|
| `packing_utils.py` | `Packing` | Simulates a bidisperse soft-sphere packing in 2D or 3D and extracts its contact network |
| `ENM_utils.py` | `ENM` | Turns a contact network into an elastic network model (stiffnesses `k`, rest lengths `l0`), with optional random rest-length disorder, saving to file and interactive 3D plotting |
| `Allostery_utils.py` | `AlloNet` | Adds source (input) and target (output) bonds, builds the Hessian and rigidity matrix, and saves the task to file |

## Installation

No package setup yet. Clone the repo and put it on your Python path:

```bash
git clone https://github.com/Yue-Sh-ang/JamPack.git
cd JamPack
pip install numpy scipy networkx numba tqdm poisson_disc plotly
```

## Quick start

```python
import numpy as np
from packing_utils import Packing
from Allostery_utils import AlloNet

# 1. Jam 200 bidisperse spheres in 3D and read off the contact network
net = Packing(n=200, dim=3, seed=1)
net.generate(duration=1000., frames=50)
nc, Ziso, Z, dZ = net.coordination()   # connected nodes, isostatic Z, mean Z, excess ΔZ
net.save("net.txt")

# 2. Build an elastic network with one source and one target bond on the boundary
allo = AlloNet(net, input=(0.2,), output=(0.2,))
e_in,  eps_in,  l0_in  = allo.input[0]    # [bond index, strain, rest length]
e_out, eps_out, l0_out = allo.output[0]

# 3. Linear response to a strain on the source bond: u = H^+ R^T k δl
kin = 1.0
H = allo.jacobian_matrix(kin=kin)          # target bond stiffness is zeroed by default
R = allo.rigidity_matrix()
f = R.T[:, e_in] * kin * eps_in * l0_in
u = np.linalg.lstsq(H, f, rcond=None)[0]   # H is singular (rigid-body modes, free boundaries)
print("target strain:", (R @ u)[e_out] / l0_out)

# 4. Inspect the network: source nodes in red, target nodes in blue
fig = allo.plot_interactive(nodes_a=list(allo.edges[e_in]),
                            nodes_b=list(allo.edges[e_out]))
fig.show()

# 5. Save the network and the task (e.g. for the Julia code)
allo.save_task("task")         # task/input.txt and task/output.txt (creates task/)
allo.save("task/enm.txt")      # network: positions, bonds, k, l0
```

To start from a stressed network, give the rest lengths random disorder:

```python
from ENM_utils import ENM
np.random.seed(0)
enm = ENM(net, delta=0.05)     # each l0 = contact length × (1 + U[-0.05, 0.05])
```

## How it works

### `Packing`: generating the network
- Starting positions come from Poisson-disc (Bridson) sampling in a unit box. The `n` points closest to the center of mass are kept.
- Each sphere is randomly labeled large (`0`) or small (`1`). The small radius is `rfac × radius`, with `rfac = 0.8` by default. If `radius=0`, a suitable value is chosen automatically.
- The dynamics combine a weak central force toward the origin, isotropic drag, and harmonic contact repulsion between overlapping spheres. The ODEs are integrated with SciPy's `LSODA` using an analytic Jacobian, with the force kernels compiled by Numba.
- You set the strengths through `params = {'central': 5e-4, 'drag': 0.05, 'contact': 0.1}`.
- There is no box confinement, so the packing is a **free cluster with open boundaries**, not a periodic packing.
- The final contact graph is stored in `net.graph` as a `networkx.Graph`. The trajectory is in `net.traj`.
- Positions are always stored with 3 components. In 2D, `z = 0`.

`save(filename)` writes a plain-text file:
```
dim
n
x y z          # n lines
n_edges
i j            # n_edges lines
```

### `ENM`: the elastic network
`ENM(net, k=None, l0=None, delta=0)` places a central-force spring on every contact.
- **Stiffnesses:** default to 1.
- **Rest lengths:** default to the contact distances, so the starting network is **unstressed**. You can pass your own `k` and `l0` to model a prestressed or tuned network.
- **Rest-length disorder:** if `delta` is nonzero and `l0` is not given, each bond's rest length is set to its contact distance × (1 + r), with a separate r drawn uniformly from [−delta, delta] for each bond. The network then starts **prestressed**. The draws use NumPy's global random state, so call `np.random.seed(...)` first for reproducible networks. `delta` is ignored when you pass `l0`.
- **Saving:** `save(filename, current=True)` writes the network to a text file. Positions are `pts` by default, or the reference positions `pts0` when `current=False`. Each position line has exactly `dim` coordinates, so 2D networks are written without the padding `z = 0`:
  ```
  dim
  n
  x y (z)          # n lines
  n_edges
  i j k l0         # n_edges lines: node pair (0-based), stiffness, rest length
  ```
- **Plotting:** `plot_interactive(edges_a, nodes_a, nodes_b)` returns a Plotly 3D figure. It highlights the bonds in `edges_a` and two node groups.

### `AlloNet`: sources and targets
`AlloNet(net, k, l0, inid=None, outid=None, input=(0.2,), output=(0.2,))`

- **Choosing source and target pairs:**
  - **Automatic (default):** If `inid`/`outid` are not given, one pair is chosen per entry in `input`/`output`.
  - **Where pairs come from:** Candidates are boundary pairs, found from Voronoi ridges that cross the convex hull, and both nodes must be well coordinated (degree ≥ 4).
  - **Order of choice:** The first pair is picked at random. Each later pair is the candidate farthest, along the network, from the pairs already chosen.
  - **Adding bonds:** If a chosen pair isn't already bonded, a new bond is added with `k = 1` and its current length as `l0`.
  - **Manual:** To choose bonds yourself, pass their indices as `inid`/`outid`.
- **Stored format:** `allo.input` and `allo.output` are lists of `[bond_index, strain, l0]`.
- **Hessian:** `jacobian_matrix(kin=None, kout=None, l0in=None, l0out=None)` returns the `dim·n × dim·n` Hessian at the current positions `allo.pts`. It includes the tension term, so it is correct for prestressed states too.
  - Source and target bonds are given stiffness 0 by default, or `kin`/`kout` if set.
  - Their rest lengths can be overridden with `l0in`/`l0out`.
- **Rigidity matrix:** `rigidity_matrix(current=False)` returns the `n_edges × dim·n` compatibility matrix. Rows are unit bond vectors. It uses the reference positions `pts0`, or `pts` when `current=True`.
- **Saving the task:** `save_task(dir, one_based=True)` writes `dir/input.txt` and `dir/output.txt`, creating `dir` if needed. This is the format read by `load_task` in the Julia code:
  ```
  n
  bond_index strain l0     # n lines
  ```
  By default, bond indices are written **1-based** so they can index the bond list directly in Julia. Use `one_based=False` to keep Python's 0-based indices.
- **Saving the network:** `AlloNet` inherits `save` from `ENM`. Call it *after* building the `AlloNet`: any source or target bonds it added are only in the network from then on, and the task file refers to them. Bonds are written with their stored `k`, not with the zeroed or `kin`/`kout` stiffness that `jacobian_matrix` uses.
- **No `delta` option yet:** `AlloNet` passes only `(net, k, l0)` to `ENM`, so rest-length disorder can't be set from `AlloNet` at the moment.

## Notes
- `_edge_edge_distance` calls `nx.shortest_path_length(..., weight='length')`. Contact bonds have no `length` attribute, so NetworkX counts each of them as 1. In practice, pairs are spaced by **hop count**, except where a newly added bond (which does have a length) lies on the path.
- `_choose_pairs_by_distance` prints the candidate distances. This is debug output.
- The `current` argument of `jacobian_matrix` is not used yet. The Hessian is always evaluated at `self.pts`.

## License
MIT. See [LICENSE](LICENSE).
