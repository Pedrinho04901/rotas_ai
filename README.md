\# Rota Inteligente: Otimização de Entregas com Algoritmos de IA



\## 1. Problema

A empresa local de delivery \*\*Sabor Express\*\*, que atua no centro da cidade, sofre com rotas ineficientes nos horários de pico, gerando atrasos, custos de combustível e insatisfação dos clientes.  

Atualmente, os percursos são definidos de forma manual, baseados apenas na experiência dos entregadores, sem apoio tecnológico.  



\*\*Objetivo:\*\* desenvolver uma solução de Inteligência Artificial capaz de sugerir rotas mais rápidas, eficientes e equilibradas.



---



\## 2. Abordagem

A solução foi implementada em Python, atendendo aos requisitos da disciplina:



\- \*\*Clustering (K-Means):\*\* divide as entregas em zonas (cada zona ≈ uma rota/entregador).  

\- \*\*Grafo em grade:\*\* representa a cidade; nós = pontos da malha; arestas = conexões com pesos ≈ tempo (30 km/h).  

\- \*\*Busca heurística (A\\\*):\*\* encontra o menor tempo entre pares de pontos.  

\- \*\*BFS (Busca em Largura):\*\* garante conectividade entre pontos.  

\- \*\*Roteamento por zona (TSP heurístico):\*\* Nearest Neighbor + \*\*2-opt\*\* para fechar a rota no depósito.  

\- \*\*Métricas:\*\*  

&nbsp; - \*Silhouette\* (qualidade dos clusters),  

&nbsp; - \*Tempo total\* (min),  

&nbsp; - \*Balanceamento\* (desvio-padrão do tempo por rota).  



---



## 3. Estrutura do projeto
```text
rotas_ai/
├─ data/
│  └─ points.csv           # pontos de exemplo (DEPOT + entregas)
├─ outputs/
│  ├─ rotas.json           # rotas por cluster (ordem das paradas e tempo)
│  ├─ rotas_resumo.csv     # resumo por rota (cluster, tempo)
│  └─ rotas.png            # figura com as rotas (gerada pelo script)
├─ main.py                 # código principal
└─ requirements.txt        # bibliotecas necessárias



