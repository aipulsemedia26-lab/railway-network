"""Pulse and Spoke II. Adapt loops to demand, bend the trunk, trim the surplus."""
import json
import sys
import os
for var in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[var] = '1'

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



def refine(peaks, initial, fringe):
    """Trade redundant links against detour. Limit exposed mileage in proportion to the sparse fringe."""
    from scipy.sparse.csgraph import floyd_warshall
    rng = np.random.default_rng(2026)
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
        if any(not s for s in adj):
            return 1.e8
        depth = [-1]*n
        exposed = 0.0
        def walk(i, parent, level):
            nonlocal exposed
            depth[i] = low = level
            for j in adj[i]:
                if j == parent:
                    continue
                if depth[j] == -1:
                    q = walk(j,i,level+1)
                    if q > level:
                        exposed += dist[i,j]
                    low = min(low,q)
                else:
                    low = min(low,depth[j])
            return low
        if walk(0,-1,0)>0 or -1 in depth:
            return 1.e8
        length = net.sum()*.5
        over = max(0, exposed - length*(.024 + .19*fringe))
        if over>9:
            return 1.e8
        ratio = floyd_warshall(net, directed=False)[a,b]/direct
        return length + 4*over + .09*exposed + 1400*max(0,ratio.mean()-1.342-.106*fringe) + 35*ratio.mean() + 170*np.maximum(ratio-1.6,0).mean()

    best = state = initial
    lowest = score = evaluate(state)
    cache = {}
    for t in range(43000):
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
        if any(x==y for x,y in prop):
            continue
        normalized = frozenset((min(u,v),max(u,v)) for u,v in prop)
        if len(normalized)!=len(prop):
            continue
        if normalized not in cache:
            if len(cache)>=800:
                cache.clear()
            cache[normalized] = evaluate(prop)
        value = cache[normalized]
        temp = 2.1*(1-t/43000)**2+.008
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
    # Low-demand outlying settlements may use radial service. Keep
    # denser systems looped and prefer more direct cross-town routes.
    catchment = (cdist(peaks,xy) <= 1.8) @ pts[:,2]
    fringe = min(1., max(0., (np.mean(catchment < 14000)-.15)/.4))
    edges = refine(peaks,trunk(peaks),fringe)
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
        # Compare hundreds of possible elbows on the same set of residents.
        # Coordinates in the frame of the link keep the distance tests small.
        close = np.array(tree.query_ball_point((a+b)/2, length/2+1), int)
        x = (xy[close]-a) @ tangent
        y = (xy[close]-a) @ normal
        use = (prize[close]>0) & (x>0) & (x<length) & (abs(y)<length*.2+1.)
        if use.any():
            x,y,weights = x[use],y[use],prize[close[use]]
            f,h = np.mgrid[.10:.91:.04,-.18:.181:.009]
            f,h = f.ravel()*length,h.ravel()*length
            cost = np.hypot(f,h)+np.hypot(length-f,h)-length
            options = a + f[:,None]*tangent + h[:,None]*normal
            ok = (cost<.055*length) & (np.max(abs(options),axis=1)<=30.45)
            def inside(xx,xx_end):
                u,v = xx_end[ok,None],h[ok,None]
                t = np.clip((xx*u+y*v)/(u*u+v*v),0,1)
                return (xx-t*u)**2 + (y-t*v)**2 < .9992
            both = inside(x,f) | inside(length-x,length-f)
            price = .002 + .003*fringe
            idx = np.argmax(both @ weights - cost[ok]*price)
            q = options[ok][idx]
            reached = np.union1d(cover(a,q),cover(q,b))
            if prize[reached].sum()-cost[ok][idx]*price>best+1.e-9:
                chosen,old = q,reached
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
    # A denser city can support more branches for a given length.
    local_pop = np.array([pts[group,2].sum() for group in tree.query_ball_tree(tree,1.8)])
    dense = w[local_pop>=30000].sum()
    target = np.clip(.13+.87*dense, .56, .748)
    phi = np.arange(120) * (2*np.pi/120)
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
        quality = gain/(stop+.085)
        quality[(np.abs(p+dirs[angle]*stop[:,None])>30.45).any(axis=1)] = 0.
        j = int(np.argmax(quality))
        if quality[j]>1.e-10:
            heapq.heappush(queue,(-quality[j],i,int(angle[j]),float(stop[j])))
    def attach(i,j):
        a,b = np.array(nodes[i]),np.array(nodes[j])
        last = i
        for q in np.linspace(a,b,1+int(np.ceil(np.linalg.norm(b-a)/.47)))[1:-1]:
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
        if gain/(s+.085) < -neg - 1.e-10:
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
    # Erase redundant subdivision vertices. Only the actual corners,
    # terminals, branch points and original population peaks are needed.
    pts2 = np.array(nodes)
    adj = [set() for _ in nodes]
    for i,j in finished:
        adj[i].add(j)
        adj[j].add(i)

    def remove(i,j,k):
        adj[i].clear()
        adj[j].remove(i)
        adj[k].remove(i)
        adj[j].add(k)
        adj[k].add(j)

    for i in range(count,len(nodes)):
        if len(adj[i])==2:
            j,k = sorted(adj[i])
            u,v = pts2[j]-pts2[i],pts2[k]-pts2[i]
            if j not in adj[k] and u@v < 0 and abs(u[0]*v[1]-u[1]*v[0])<1.e-10:
                remove(i,j,k)

    # Slide elbows toward the chord while preserving service. Shortening
    # both legs together never increases a shortest route between peaks.
    times.fill(0)
    for i,nb in enumerate(adj):
        for j in sorted(nb):
            if j<i:
                times[cover(pts2[i],pts2[j])] += 1
    def saving(i):
        j,k=sorted(adj[i])
        a,b,c=pts2[[j,i,k]]
        return np.linalg.norm(a-b)+np.linalg.norm(b-c)-np.linalg.norm(a-c)
    def order():
        return sorted((i for i in range(count,len(nodes)) if len(adj[i])==2),key=lambda i:-saving(i))
    for i in order():
        j,k = sorted(adj[i])
        if j in adj[k]:
            continue
        a,b,c = pts2[[j,i,k]]
        times[cover(a,b)] -= 1
        times[cover(b,c)] -= 1
        ab,bc=np.linalg.norm(a-b),np.linalg.norm(b-c)
        straight = a+(c-a)*ab/max(ab+bc,1.e-12)
        for step in range(17):
            q = straight+(b-straight)*(step/16) if step<16 else b
            left,right=cover(a,q),cover(q,c)
            times[left] += 1
            times[right] += 1
            if step==16 or w[times>0].sum()>=target:
                pts2[i]=q
                break
            times[left] -= 1
            times[right] -= 1
    keep = [i for i,nb in enumerate(adj) if nb]
    relabel = {i:j for j,i in enumerate(keep)}
    lines = [[relabel[i],relabel[j]] for i in keep for j in sorted(adj[i]) if i<j]
    return dict(nodes=pts2[keep].tolist(),links=lines,peaks=list(range(count)))


if __name__ == '__main__':
    with open(sys.argv[1]) as src:
        data = json.load(src)
    result = design(data)
    with open(sys.argv[2], 'w') as dst:
        json.dump(result, dst, separators=(',',':'))
