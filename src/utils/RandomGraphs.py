import numpy as np
import networkx as nx
from scipy.spatial import cKDTree

def sample_configuration(n, deg_dist, seed=None):
    """
    Sample configuration model with n nodes and degrees sampled froma given distribution. 
    Format of a multigraph to allow for invalid degree distributions.
    """
    rng = np.random.default_rng(seed=seed)
    deg_dist_CDF = np.cumsum(deg_dist)
    deg_dist_CDF/= deg_dist_CDF[-1]
    degrees = np.searchsorted(deg_dist_CDF, rng.random(n))
    G = nx.from_edgelist(_edges_from_stubs(degrees))
    G.add_nodes_from(np.arange(n))
    return G


def site_percolation(G, p, seed=None):
    """Sample a random fraction p of the graph G to form a subgraph."""
    rng = np.random.default_rng(seed=seed)
    nodes = [u for u in G if rng.random()<=p]
    return G.subgraph(nodes).copy()

def sample_geometric(n, z, dim=3, periodic=True, seed=None):
    """
    Sample a random geometric graph with n nodes and mean degree z in the unit box of 
    dimension dim. Periodic boundary conditions are enabled by default for edges.
    """
    rng = np.random.default_rng(seed=seed)
    # mean degree sphere radius r
    if dim == 1:
        r = z/(2*n)
    elif dim == 2:
        r = np.sqrt(z/(n*np.pi))
    elif dim == 3:
        r = np.cbrt(3*z/(n*4*np.pi))
    pts = rng.random((n, dim))
    box = [1.0]*dim if periodic else None
    tree = cKDTree(pts, boxsize=box)
    edges = tree.query_pairs(r)
    G = nx.from_edgelist(edges)
    G.add_nodes_from(range(n))
    for u in G: 
        G.nodes[u]['pos'] = pts[u]
    return G

# disjoint loop model without assortativity correction
def disjoint_loop_model(n, deg_dist, rrdist, seed=None, NRewire=0, verbose=False):
    rng = np.random.default_rng(seed=seed)
    # empty graph initialized
    G = nx.Graph()
    G.add_nodes_from(range(n))
    # sample degrees
    deg_dist_CDF = np.cumsum(deg_dist)
    deg_dist_CDF/= deg_dist_CDF[-1]
    degrees = np.searchsorted(deg_dist_CDF, rng.random(n))
    # sample loop lengths
    deg2nodes = np.arange(n)[degrees>=2]
    rng.shuffle(deg2nodes)
    ring_lengths = _sample_rings(rrdist, n, seed=rng)
    num_ring_nodes = 0
    loop_edges = []
    for i, L in enumerate(ring_lengths):
        if num_ring_nodes+L > len(deg2nodes):
            if verbose: 
                print(f'warning using only {i} of {len(ring_lengths)} cycles')
            break
        cycle = deg2nodes[num_ring_nodes : num_ring_nodes + L]
        nx.add_cycle(G, cycle)
        loop_edges.extend([(cycle[-i-1],cycle[-i]) for i in range(L)])
        num_ring_nodes += L
    # update stubs and sample regular edges
    reg_degrees = degrees.copy()
    reg_degrees[deg2nodes[:num_ring_nodes]] -= 2
    reg_edges = _edges_from_stubs(reg_degrees, seed=rng)
    # rewire if true
    if NRewire:
        # obtain excess degree distribution
        sample_deg_dist = np.bincount(degrees).astype(float)
        sample_deg_dist = deg_dist
        excess_deg_dist = sample_deg_dist[1:] * np.arange(1, len(sample_deg_dist))
        excess_deg_dist/= sum(excess_deg_dist)
        # expected number of edges between nodes by ex. degree (probability matrix)*(edge count)
        EEdges = np.outer(excess_deg_dist,excess_deg_dist)*(sum(degrees)//2)
        # desired # of reg edges
        for (u,v) in loop_edges:
            EEdges[degrees[u]-1,degrees[v]-1] -= 1
        EEdges = (EEdges+EEdges.T)/2 # make symmetric
        # run rewiring
        reg_edges = _rewire(reg_edges, degrees, EEdges, NRewire, verbose=verbose)
    G.add_edges_from(reg_edges)
    return G


# create stubs from degrees and randomize into edges
def _edges_from_stubs(degrees, seed=None):
    rng = np.random.default_rng(seed=seed)
    stubs = np.repeat(np.arange(len(degrees)),degrees)
    rng.shuffle(stubs)
    m = len(stubs)//2 # number of edges
    edges = list(zip(stubs[:m],stubs[m:2*m]))
    return edges

def _rewire(Edges, degrees, EEdges, NRewire, seed=None, verbose=False):
    """
    Rewire a set of edges to have assortive mixing. Averages near a desired fraction of edges
    connect nodes of certain degrees. This is simply the algorithm in:
        Newman, M. E. J. (2002). "Assortative mixing in networks". Physical review letters.
    Inputs:
        Edges   = list of edges to be rewired (need not be all edges)
        degrees = degree sequence
        EEdges  = matrix E where E_{ij} = frac. of Edges between node ex. deg i - j (up to a constant)
        NRewire = # rewire steps
    Output
        Edges (but rewired to be like EEdges)
    """
    rng = np.random.default_rng(seed=seed)
    Edges = np.asarray(Edges).astype(int)

    if verbose:
        SEdges = np.zeros_like(EEdges)
        for xxx in range(len(Edges)):
            d1,d2 = degrees[Edges[xxx,:]]
            SEdges[d1-1,d2-1] += 1
        SEdges = (SEdges+SEdges.T)/2
        print('Initial Rewire Error:', np.sum(np.abs(EEdges-SEdges)))

    # Rewiring scheme
    for _ in range(NRewire):
        # two random edge indices
        i1,i2 = rng.integers(0, len(Edges), 2)
        if i1 == i2: continue
        b = rng.integers(2)                                 # boolean to flip edge order
        u1,v1   = Edges[i1]                                 # nodes in edge 1
        du1,dv1 = degrees[u1]-1, degrees[v1]-1              # excess degrees
        u2,v2   = Edges[i2,b],   Edges[i2,1-b]
        du2,dv2 = degrees[u2]-1, degrees[v2]-1
        # Metropolis Hastings probability - Add epsilon to denominator for divide by zero error
        if rng.random() < EEdges[du1,du2]*EEdges[dv1,dv2]/(EEdges[du1,dv1]*EEdges[du2,dv2]+1e-100): 
            Edges[i1,:] = np.array([u1,u2])
            Edges[i2,:] = np.array([v1,v2])

    # print final error
    if verbose:
        SEdges = np.zeros_like(EEdges)
        for xxx in range(len(Edges)):
            d1,d2 = degrees[Edges[xxx,:]]
            SEdges[d1-1,d2-1] += 1
        SEdges = (SEdges+SEdges.T)/2
        print('Final Rewire Error:', np.sum(np.abs(EEdges-SEdges)))
    
    return Edges

# sample ring lengths from ring rate distribution
def _sample_rings(rrdist, n, seed=None):
    rng = np.random.default_rng(seed=seed)
    rrdist = np.asarray(rrdist)
    CDF = np.cumsum(rrdist)
    CDF/= CDF[-1]
    nu = rng.poisson(sum(rrdist)*n) # num rings
    return np.searchsorted(CDF, rng.random(nu))