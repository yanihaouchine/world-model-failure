# Notes de travail

Journal du projet, étape par étape : ce qu'on a fait, pourquoi, ce que ça donne (vrais chiffres seulement).

## Étape 0 — Squelette (17 déc. 2026)

- **Fait** : dépôt créé, structure `wmf/` (bibliothèque) et `scripts/` (points d'entrée), environnement Python sur la machine de calcul de l'école (RTX 3060).
- **Pourquoi** : tout tourne sur la machine de l'école ; le portable ne sert qu'à écrire le code et à versionner les petits résultats.
- **Environnement** : Python 3.12 (venv créé avec `uv`), torch 2.14 + CUDA 12.6, gymnasium-robotics 1.4.2, **mujoco 3.3.7**. Piège rencontré : avec Python 3.14 et mujoco 4.x / 3.17, `FetchPickAndPlace-v4` plante au `reset` (vérification du type d'articulation dans gymnasium-robotics) ; on a donc figé mujoco 3.3.7, qui n'a pas de paquet pour Python 3.14, d'où le Python 3.12.
- **Vérifié** : un épisode aléatoire tourne (50 pas, vecteur d'état de 28 = état 25 + cible 3) et le rendu hors écran en EGL donne une image du bras, du cube et de la cible.
