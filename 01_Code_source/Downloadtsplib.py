"""Télécharge les 8 instances TSPLIB (EUC_2D) dans le dossier data/.

    python download_tsplib.py

Source : copie GitHub des fichiers TSPLIB95 (pdrozdowski/TSPLib.Net). Si le téléchargement échoue,
récupérer les fichiers .tsp sur le site officiel de TSPLIB95 et les placer dans data/.
"""
import os
import urllib.request

NAMES = ["eil51", "berlin52", "st70", "eil76", "kroA100", "kroB100", "eil101", "lin105"]
URL = "https://raw.githubusercontent.com/pdrozdowski/TSPLib.Net/master/TSPLIB95/tsp/{}.tsp"

os.makedirs("data", exist_ok=True)
for name in NAMES:
    path = os.path.join("data", name + ".tsp")
    if os.path.exists(path):
        print(f"{name}: déjà présent")
        continue
    try:
        urllib.request.urlretrieve(URL.format(name), path)
        print(f"{name}: téléchargé")
    except Exception as exc:                       # réseau, proxy, etc.
        print(f"{name}: ÉCHEC ({exc})")