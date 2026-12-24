"""Pulse and Spoke. Build a protected trunk, bend it, then feed the gaps."""
import json
import sys
import numpy as np
from scipy.sparse.csgraph import minimum_spanning_tree, shortest_path
from scipy.spatial.distance import cdist
from scipy.spatial import cKDTree
import networkx as nx


def trunk(hubs):
    dist = cdist(hubs, hubs)
    tree = minimum_spanning_tree(dist).toarray()
    net = tree + tree.T
    m = len(hubs)
    u, v = np.triu_indices(m, 1)
    while True:
        g = nx.from_numpy_array(net)
        cut = np.zeros_like(net)
        for i, j in nx.bridges(g):
            g.remove_edge(i, j)
            side = np.zeros(m, bool)
            side[list(nx.node_connected_component(g, i))] = True
            cut[side[:, None] != side] += dist[i, j]
            g.add_edge(i, j)
        d = shortest_path(net, directed=False)
        if cut.max() == 0 and np.mean(d[u,v]/dist[u,v]) < 1.29:
            break
        useful = (net[u, v] == 0) & (dist[u, v] < 20)
        if cut.max() > 0:
            useful = (net[u, v] == 0) & (cut[u, v] > 0)
        ii, jj = u[useful], v[useful]
        if not len(ii):
            break
        # Only one new link is needed in any newly shortened path.
        merit = []
        for a, b in zip(ii, jj):
            via = d[:, a, None] + dist[a, b] + d[None, b, :]
            change = (d - np.minimum(via, via.T))[u, v].clip(0)
            gain = (change / dist[u, v]).mean()
            merit.append((cut[a,b] + 165 * gain) / dist[a,b]**1.24)
        h = int(np.argmax(merit))
        a, b = ii[h], jj[h]
        net[a,b] = net[b,a] = dist[a,b]
    return [(int(i), int(j)) for i,j in zip(u,v) if net[i,j]]



def refine(peaks, initial):
    """Trade redundant links against detour. Forbid bridges at all times."""
    from scipy.sparse.csgraph import floyd_warshall
    rng = np.random.default_rng(96)
    dist = cdist(peaks, peaks)
    n = len(peaks)
    near = np.argsort(dist,axis=1)[:,1:9]
    a,b = np.triu_indices(n,1)
    direct = dist[a,b]

    def evaluate(edges):
        adj = [[] for _ in range(n)]
        net = np.zeros((n,n))
        for i,j in edges:
            adj[i].append(j)
            adj[j].append(i)
            net[i,j] = net[j,i] = dist[i,j]
        if any(len(s)<2 for s in adj):
            return 1.e8
        depth = [-1]*n
        def walk(i, parent, level):
            depth[i] = low = level
            for j in adj[i]:
                if j == parent:
                    continue
                if depth[j] == -1:
                    q = walk(j,i,level+1)
                    if q > level:
                        return n
                    low = min(low,q)
                else:
                    low = min(low,depth[j])
            return low
        if walk(0,-1,0)>0 or -1 in depth:
            return 1.e8
        ratio = floyd_warshall(net, directed=False)[a,b]/direct
        return net.sum()*.5 + 1350*max(0,ratio.mean()-1.30) + 35*ratio.mean() + 170*np.maximum(ratio-1.6,0).mean()

    best = state = initial
    lowest = score = evaluate(state)
    for t in range(31000):
        prop = state.copy()
        i = int(rng.integers(len(prop)))
        u,v = prop[i]
        r = rng.random()
        if r<.11:
            del prop[i]
        elif r<.21:
            u = int(rng.integers(n))
            prop.append((u,int(rng.choice(near[u]))))
        elif r<.70:
            if rng.integers(2):
                u,v = v,u
            prop[i] = (u,int(rng.choice(near[v if rng.integers(2) else u])))
        else:
            j = int(rng.integers(len(prop)))
            k,l = prop[j]
            if len({u,v,k,l}) < 4:
                continue
            if rng.integers(2):
                u,v = v,u
            prop[i],prop[j] = (u,k),(v,l)
        if any(x==y for x,y in prop) or len(set((min(x,y),max(x,y)) for x,y in prop))!=len(prop):
            continue
        value = evaluate(prop)
        temp = 1.45*(1-t/31000)**2+.008
        if value < score or rng.random()<np.exp((score-value)/temp):
            state,score = prop,value
            if score < lowest:
                best,lowest = state,score
    return best

def design(city):
    pts = np.array(city['people'], float)
    xy = pts[:, :2]
    w = pts[:, 2] / pts[:, 2].sum()
    peaks = np.array(city['peaks'], float)
    count = len(peaks)
    edges = refine(peaks,trunk(peaks))
    nodes = peaks.tolist()
    tree = cKDTree(xy)

    def cover(a,b):
        d = b-a
        near = np.asarray(tree.query_ball_point((a+b)/2, np.linalg.norm(d)/2+1), int)
        off = xy[near]-a
        t = (off @ d / max(d@d, 1.e-10)).clip(0,1)
        return near[np.sum((off-t[:,None]*d)**2,axis=1) < .9992]

    times = np.zeros(len(w), int)
    for i,j in edges:
        times[cover(peaks[i],peaks[j])] += 1
    # Price small lateral changes against the extra length. Keep the
    # detour budget local so the sum over any path is bounded too.
    lines = []
    for i,j in sorted(edges,key=lambda e:-np.linalg.norm(peaks[e[0]]-peaks[e[1]])):
        a,b = peaks[i],peaks[j]
        length = np.linalg.norm(b-a)
        old = cover(a,b)
        times[old] -= 1
        prize = w * (times == 0)
        best = prize[old].sum()
        chosen = None
        tangent = (b-a)/length
        normal = np.array([-tangent[1], tangent[0]])
        for frac in [.25,.375,.5,.625,.75]:
            for ratio in np.linspace(-.195,.195,17):
                q = a + (b-a)*frac + normal*length*ratio
                if abs(q).max()>30.45:
                    continue
                cost = np.linalg.norm(q-a)+np.linalg.norm(q-b)-length
                if cost>.065*length:
                    continue
                reached = np.union1d(cover(a,q),cover(q,b))
                value = prize[reached].sum() - cost*.0011
                if value>best+1.e-10:
                    best,chosen,old = value,q,reached
        times[old] += 1
        if chosen is None:
            lines.append([i,j])
        else:
            k = len(nodes)
            nodes.append(chosen.tolist())
            lines.extend([[i,k],[k,j]])

    # Use a continuous stopping distance rather than snapping every
    # line end to a cell centre. Each candidate ends just inside the
    # last catchment disk it visits. The heap holds upper bounds:
    # coverage can only grow as we add lines.
    import heapq
    queue = []
    finished = []
    mass = pts[:,2].sum()/1e6
    # A denser city can support more branches for a given length.
    target = .70 + .06 * min(1.,max(0.,(mass-3)/3))
    phi = np.arange(60) * (2*np.pi/60)
    dirs = np.column_stack((np.cos(phi),np.sin(phi)))
    def bid(i):
        p = np.array(nodes[i])
        local = np.asarray(tree.query_ball_point(p,9),int)
        local = local[times[local]==0]
        if not len(local):
            return
        delta = xy[local]-p
        along = dirs @ delta.T
        across2 = np.sum(delta**2,axis=1)-along**2
        good = (across2<.998) & (along>0)
        angle, point = np.nonzero(good)
        if not len(point):
            return
        stop = along[angle,point] - np.sqrt(.998-across2[angle,point]) + .003
        order = np.lexsort((stop,angle))
        angle, point, stop = angle[order],point[order],stop[order]
        total = np.cumsum(w[local[point]])
        start = np.r_[0,np.flatnonzero(np.diff(angle))+1]
        gain = total - np.repeat(np.r_[0.,total[start[1:]-1]],np.diff(np.r_[start,len(total)]))
        quality = gain/(stop+.30)
        quality[(np.abs(p+dirs[angle]*stop[:,None])>30.45).any(axis=1)] = 0.
        j = int(np.argmax(quality))
        if quality[j]>1.e-10:
            heapq.heappush(queue,(-quality[j],i,int(angle[j]),float(stop[j])))
    def attach(i,j):
        a,b = np.array(nodes[i]),np.array(nodes[j])
        last = i
        for q in np.linspace(a,b,1+int(np.ceil(np.linalg.norm(b-a)/.64)))[1:-1]:
            k = len(nodes)
            nodes.append(q.tolist())
            finished.append([last,k])
            last = k
            bid(k)
        finished.append([last,j])
    for i in range(len(nodes)):
        bid(i)
    for i,j in lines:
        attach(i,j)
    while w[times>0].sum()<target and queue:
        neg,i,d,s = heapq.heappop(queue)
        b = np.array(nodes[i])+dirs[d]*s
        covered = cover(np.array(nodes[i]),b)
        gain = w[covered[times[covered]==0]].sum()
        if gain/(s+.30) < -neg - 1.e-10:
            bid(i)
            continue
        if gain < 1.e-10:
            continue
        times[covered] += 1
        j = len(nodes)
        nodes.append(b.tolist())
        bid(i)
        bid(j)
        attach(i,j)
    lines = finished
    return dict(nodes=nodes,links=lines,peaks=list(range(count)))


if __name__ == '__main__':
    with open(sys.argv[1]) as src:
        data = json.load(src)
    result = design(data)
    with open(sys.argv[2], 'w') as dst:
        json.dump(result, dst, separators=(',',':'))
