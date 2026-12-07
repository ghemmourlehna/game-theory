# AMA-DCG — Théorie des jeux dans une métaheuristique

## Informations générales

- Université : USTHB
- Faculté : Informatique
- Formation : Master 2 Informatique Visuelle
- Année universitaire : 2026–2027
- Enseignante : Dr Djamila Dahmani

### Réalisé par

- GHEMMOUR Lehna
- CHALLAL Saloua
- REHAL Amel

## Description du projet

AMA-DCG (Adaptive Memetic Algorithm with Dynamic Congestion Games) est un algorithme mémétique adaptatif intégrant un jeu de congestion dynamique pour répartir le budget de recherche entre trois stratégies : exploration, recherche intermédiaire et exploitation.

L'approche repose sur une estimation dynamique des performances, une mémoire glissante, une récompense normalisée et un mécanisme d'allocation garantissant un équilibre de Nash contraint lorsque le nombre de joueurs permet la réservation minimale.

## Organisation du projet

- `Rapport_AMA_DCG.pdf` : rapport scientifique.
- `Presentation_AMA_DCG.pdf` : support de présentation.
- `01_Code_source/` : implémentation Python et instances.
- `02_Resultats/validation/` : résultats de validation finale.
- `02_Resultats/sensitivity/` : résultats de l'étude de sensibilité.

## Installation

Python 3.9 ou supérieur est nécessaire.

Depuis le dossier principal :

```bash
cd 01_Code_source
python -m pip install -r requirements.txt
```

## Exécution de la validation

```bash
python final.py --stage validation
```

La campagne comprend 14 configurations, quatre instances et 30 répétitions par configuration et par instance, avec un budget de 100 000 évaluations par exécution.

## Exécution de l'étude de sensibilité

```bash
python final.py --stage sensitivity
```

Cette campagne comprend 10 configurations, quatre instances et 30 répétitions.

## Analyse des résultats

Validation :

```bash
python Analyse.py --out final_out/validation
```

Sensibilité :

```bash
python Analyse.py --out final_out/sensitivity
```

## Résultats expérimentaux

Les campagnes finales totalisent 2 880 exécutions.

Les tableaux statistiques, les tests de Wilcoxon avec correction de Holm, les manifestes expérimentaux et les courbes sont fournis dans le dossier des résultats.

Les résultats bruts volumineux sont conservés séparément.

## Remarque

Les campagnes complètes peuvent nécessiter un temps de calcul important ainsi qu'un espace de stockage conséquent. Les résultats déjà obtenus sont fournis afin de permettre leur consultation sans relancer l'ensemble des expérimentations.
