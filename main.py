# -*- coding: utf-8 -*-
# Projeto ROTAS: K-Means + Grafo em grade + A* + 2-opt + métricas
# Saídas: outputs/rotas.json, outputs/rotas_resumo.csv, outputs/rotas.png

import os
os.environ["OMP_NUM_THREADS"] = "1"  # evita warning do KMeans no Windows
import math, heapq, json, random
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
import networkx as nx

# Reprodutibilidade
random.seed(42); np.random.seed(42)

def haversine(a, b):
    """Distância em metros entre (lat,lon) a e b."""
    R=6371e3
    lat1, lon1, lat2, lon2 = map(math.radians, [a[0],a[1],b[0],b[1]])
    dlat, dlon = lat2-lat1, lon2-lon1
    h = math.sin(dlat/2)**2 + math.cos(lat1)*math.cos(lat2)*math.sin(dlon/2)**2
    return 2*R*math.asin(math.sqrt(h))

# ------------------------------------------------------------------
# 1) Dados
# ------------------------------------------------------------------
os.makedirs("data", exist_ok=True)
csv_path = "data/points.csv"
if not os.path.exists(csv_path):
    raise FileNotFoundError("Arquivo data/points.csv não encontrado.")

df = pd.read_csv(csv_path)

# ------------------------------------------------------------------
# 2) Clustering (K-Means)
# ------------------------------------------------------------------
depot_id = "DEPOT"
k = 3  # ajuste: nº de entregadores/rotas
deliveries = df[df["id"]!=depot_id].copy()
X = deliveries[["lat","lon"]].to_numpy()

kmeans = KMeans(n_clusters=k, n_init="auto", random_state=42)
labels = kmeans.fit_predict(X)
deliveries["cluster"] = labels
sil = silhouette_score(X, labels) if k>1 else np.nan

# ------------------------------------------------------------------
# 3) Grafo em grade + A* + BFS
# ------------------------------------------------------------------
def build_grid_graph(points, step_m=200):
    lats = points['lat']; lons = points['lon']
    lat_min, lat_max = lats.min(), lats.max()
    lon_min, lon_max = lons.min(), lons.max()
    step_deg = step_m/111000
    glats = np.arange(lat_min-step_deg, lat_max+step_deg, step_deg)
    glons = np.arange(lon_min-step_deg, lon_max+step_deg, step_deg)
    G = nx.Graph()
    for i,la in enumerate(glats):
        for j,lo in enumerate(glons):
            G.add_node((i,j), lat=la, lon=lo)
    for i in range(len(glats)):
        for j in range(len(glons)):
            for di,dj in [(1,0),(0,1),(1,1),(1,-1),(-1,1),(-1,0),(0,-1),(-1,-1)]:
                ii, jj = i+di, j+dj
                if 0<=ii<len(glats) and 0<=jj<len(glons):
                    a=(i,j); b=(ii,jj)
                    A=(G.nodes[a]['lat'],G.nodes[a]['lon'])
                    B=(G.nodes[b]['lat'],G.nodes[b]['lon'])
                    dist_km = haversine(A,B)/1000.0
                    time_min = dist_km/30.0*60.0  # 30 km/h
                    G.add_edge(a,b, w=time_min)
    return G

def nearest_grid_node(G, lat, lon):
    best, bestd = None, float('inf')
    for n,data in G.nodes(data=True):
        d = haversine((lat,lon),(data['lat'],data['lon']))
        if d<bestd: best, bestd = n, d
    return best

def astar(G, s, t):
    def h(n):
        A=(G.nodes[n]['lat'],G.nodes[n]['lon'])
        B=(G.nodes[t]['lat'],G.nodes[t]['lon'])
        return (haversine(A,B)/1000.0)/60.0*60.0
    openq=[(0,s)]; g={s:0}; parent={s:None}
    f={s:h(s)}; visited=set()
    while openq:
        _, u = heapq.heappop(openq)
        if u in visited: continue
        visited.add(u)
        if u==t: break
        for v,edata in G[u].items():
            w=edata['w']; cand=g[u]+w
            if cand < g.get(v, float('inf')):
                g[v]=cand; parent[v]=u; f[v]=cand+h(v)
                heapq.heappush(openq, (f[v], v))
    if t not in parent: return [], float('inf')
    path=[]; cur=t
    while cur is not None:
        path.append(cur); cur=parent[cur]
    path.reverse()
    return path, g[t]

def bfs_connected(G, s, t):
    from collections import deque
    q=deque([s]); seen={s}
    while q:
        u=q.popleft()
        if u==t: return True
        for v in G[u]:
            if v not in seen:
                seen.add(v); q.append(v)
    return False

G = build_grid_graph(df[["lat","lon"]])

def cost_matrix_astar(G, coords):
    nodes=[nearest_grid_node(G,lat,lon) for (lat,lon) in coords]
    n=len(coords); C=np.zeros((n,n))
    for i in range(n):
        for j in range(n):
            if i==j: C[i,j]=0.0
            else:
                if not bfs_connected(G, nodes[i], nodes[j]):
                    C[i,j]=np.inf
                else:
                    _, t = astar(G, nodes[i], nodes[j])
                    C[i,j]=t
    return C

# ------------------------------------------------------------------
# 4) Heurística de roteamento (TSP: NN + 2-opt)
# ------------------------------------------------------------------
def two_opt(route, C):
    improved=True
    while improved:
        improved=False
        for i in range(1,len(route)-2):
            for j in range(i+1,len(route)-1):
                a,b=route[i-1], route[i]
                c,d=route[j], route[j+1]
                if C[a,c]+C[b,d] < C[a,b]+C[c,d]:
                    route[i:j+1]=reversed(route[i:j+1])
                    improved=True
    return route

def tsp_nn_twoopt(C):
    n=len(C); unvisited=set(range(1,n))
    route=[0]; curr=0
    while unvisited:
        nxt=min(unvisited, key=lambda j:C[curr,j])
        route.append(nxt); unvisited.remove(nxt); curr=nxt
    route.append(0)
    return two_opt(route, C)

def route_cost(route, C):
    return float(sum(C[route[i], route[i+1]] for i in range(len(route)-1)))

# ------------------------------------------------------------------
# 5) Pipeline: cluster → rota por cluster → métricas → export
# ------------------------------------------------------------------
depot = df[df["id"]==depot_id].iloc[0]
results = []

for c in sorted(deliveries["cluster"].unique()):
    group = deliveries[deliveries["cluster"]==c].copy()
    coords=[(depot["lat"],depot["lon"])] + list(zip(group["lat"], group["lon"]))
    C = cost_matrix_astar(G, coords)
    route = tsp_nn_twoopt(C)
    idx_to_id = [depot_id] + group["id"].tolist()
    route_ids = [idx_to_id[i] for i in route]
    cost_min = route_cost(route, C)
    results.append({"cluster": int(c), "stops": route_ids, "time_min": cost_min})

# Métricas globais
tempos = [r["time_min"] for r in results]
tempo_total = float(np.nansum(tempos))
balanceamento = float(np.nanstd(tempos))

print(json.dumps(results, indent=2, ensure_ascii=False))
print(f"Silhouette (clusters): {round(sil,3)}")
print(f"Tempo total (min): {round(tempo_total,1)}")
print(f"Balanceamento (desvio-padrão, min): {round(balanceamento,1)}")

# Export
os.makedirs("outputs", exist_ok=True)
with open("outputs/rotas.json","w",encoding="utf-8") as f:
    f.write(json.dumps(results, indent=2, ensure_ascii=False))
pd.DataFrame(results).to_csv("outputs/rotas_resumo.csv", index=False, encoding="utf-8")
print("Arquivos salvos em ./outputs/")

# ------------------------------------------------------------------
# 6) Plot das rotas
# ------------------------------------------------------------------
try:
    fig = plt.figure(figsize=(6,5))
    for r in results:
        ids = r["stops"]
        sub = df.set_index("id").loc[ids][["lat","lon"]].to_numpy()
        plt.plot(sub[:,1], sub[:,0], marker="o", linewidth=2, label=f"cluster {r['cluster']}")
    plt.title("Rotas por cluster (ordem da visita)")
    plt.xlabel("lon"); plt.ylabel("lat")
    plt.legend()
    plt.tight_layout()
    plt.savefig("outputs/rotas.png", dpi=160)
    plt.close(fig)
    print("Figura salva em outputs/rotas.png")
except Exception as e:
    print("Aviso: não foi possível salvar o plot:", e)
