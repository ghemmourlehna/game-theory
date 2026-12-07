# AMA-DCG-Final
Version figée après tuning, candidat Old Scale (rang 2,5 ex aequo avec Nash V1). Aucun résultat final n'est présumé.

## Windows PowerShell
```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m unittest test_project -v
.\.venv\Scripts\python.exe verify_game.py
.\.venv\Scripts\python.exe final.py --stage validation
.\.venv\Scripts\python.exe Analyse.py --out final_out/validation
.\.venv\Scripts\python.exe final.py --stage sensitivity
.\.venv\Scripts\python.exe Analyse.py --out final_out/sensitivity
```
Validation: 14 méthodes × 4 instances × 30 graines (1000–1029) = 1680 runs. Sensibilité: 10 configurations × 4 instances × 30 graines (2000–2029) = 1200 runs. Budget commun 100000 évaluations, population 50, bloc 8, 12 agents, fenêtre 30. Reprise avec exactement la même commande; ne pas modifier le manifeste. Historique complet: plusieurs Go possibles. Pour un essai technique, utiliser `--runs 1 --budget 253 --out smoke` (pas pour le rapport). Option `--stage training-check` : mêmes 14 méthodes sur les quatre instances de tuning, nouvelles graines 3000–3029; résultats secondaires, pas validation indépendante.

## Protocole
Validation: eil76, berlin52, schwefel, levy. Ackley et Griewank sont écartées par prudence car le code historique les mentionne comme instances de réglage. Vérifier qu'aucune des quatre instances retenues n'a servi à des réglages antérieurs non archivés. Sensibilité sur eil51, eil101, rastrigin, rosenbrock, sans modifier la méthode après lecture des résultats. Seuils inchangés: TSP optimum × 1,05; continu optimum + 0,001. Les échecs sont censurés au budget pour la mesure de temps d'atteinte; moyenne conditionnelle sur succès également fournie.

## Modèle
Joueurs: blocs d'évaluations, stratégies: exploration, mixte, locale. Récompense par bloc I=clip((f_initial-f_final)/(échelle commune × évaluations),-1,1), R=(1-w)I+w D max(0,I), D distance normalisée à la population, w=min(0,5;0,15(1+stagnation/10)). Q=0,8 moyenne + 0,2 quantile 90% des 30 dernières récompenses par stratégie. Coût c_j(k)=1-Q_j+beta*k/n; beta=max(Q)-min(Q). Potentiel de Rosenthal somme des coûts marginaux. Un bloc réservé par stratégie si n>=3, puis minimisation gloutonne des coûts marginaux; équilibre de Nash pour les agents libres seulement. Dernier lot court: stratégies distinctes si n<3. Les opérateurs anciens sont conservés. Les parts mesurent les blocs, pas exactement les évaluations du dernier lot.

Comparaisons: GA original, Nash V1, uniforme, UCB, pursuit, réplicateur, trois stratégies fixes; ablations sans congestion, sans diversité, sans plancher (remplacé par exploration aléatoire 6%, donc pas une suppression pure), ancienne récompense. Les contrôles mémétiques partagent les opérateurs et, sauf ablation explicite, la récompense. Le GA historique n'isole pas la contribution du jeu. Sensibilité un facteur à la fois: multiplicateur beta, diversité, fenêtre mémoire. Analyse: summary.csv, wilcoxon.csv (Holm global par campagne), courbes moyennes, parts de stratégies. NumPy pour calcul, SciPy pour tests, pandas pour agrégation, matplotlib pour figures. Python 3.10 recommandé (syntaxe des versions précédentes).

Le rapport et l'état de l'art avec sources restent à rédiger. Ne pas revendiquer une nouveauté ou une supériorité statistique sans preuve. Les tests courts vérifient le fonctionnement, pas la performance.
