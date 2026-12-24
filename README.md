# Smart Email Filter — TREC 2007

Détection chronologique de spam, triage sélectif à trois voies (*Boîte de réception / Spam / À vérifier*), clustering non supervisé et audit d'un agent LLM sur le corpus **TREC 2007** (75 419 e-mails).

**Équipe :** Bachir T. G. M. Kassimoune, Sayouba Ouedraogo, Ouafa Mouman  
**Cadre :** FST Marrakech — IRSI 3, NLP & Web Analytics (2026–2027) · Encadrement : Dr. Zineb Bousbaa

---

## Livrables principaux

- **Article scientifique officiel (IEEE, Anglais — PDF, 11 pages) :** [paper/Article_Smart_Email_Filter.pdf](paper/Article_Smart_Email_Filter.pdf)
- **Références bibliographiques (28 entrées BibTeX) :** [paper/references.bib](paper/references.bib)
- **Grille d'extraction des 20 articles Q1/Q2 + requête booléenne :** [paper/Smart_Email_Filter_Grille_collective_20_articles.xlsx](paper/Smart_Email_Filter_Grille_collective_20_articles.xlsx)
- **Tableau comparatif des performances des modèles (Excel, 4 onglets) :** [experiments/results/tableau_comparatif_modeles.xlsx](experiments/results/tableau_comparatif_modeles.xlsx)

---

## Structure du dépôt

```text
.
├── paper/
│   ├── Article_Smart_Email_Filter.pdf                           # Article scientifique officiel (EN, IEEE)
│   ├── Smart_Email_Filter_Grille_collective_20_articles.xlsx    # Grille des 20 articles Q1/Q2 + requête de recherche
│   └── references.bib                                           # 28 références vérifiées
├── src/
│   ├── streamlit_app.py                             # Interface web style Gmail (SmartMail) + audit métadonnées + tableau de bord SQLite
│   ├── trec07_data.py                               # Parseur MIME et chargement chronologique
│   ├── trec07_word2vec.py                           # Word2Vec CBOW (Numba)
│   ├── trec07_triage_knn.py                         # Classifieur TriageKNN à 3 voies
│   ├── trec07_triage_agent.py                       # Orchestrateur local / OpenAI gpt-5.4-mini
│   ├── trec07_train_app.py                          # Entraînement du modèle local (.joblib)
│   └── trec07_web_db.py                             # Journal SQLite sans contenu d'e-mail
├── notebooks/                                       # Notebooks Jupyter exécutés et commentés (01 à 05)
├── experiments/
│   ├── run_paper_experiments.py                     # Benchmark complet (10 modèles, McNemar, triage, clustering)
│   ├── generate_paper_figures.py                    # Génération des figures expérimentales
│   └── results/                                     # Résultats agrégés (JSON, NPZ, tableau_comparatif_modeles.xlsx)
├── .streamlit/config.toml                           # Configuration du thème clair Streamlit
└── requirements-app.txt
```

---

## Résultats clés

1. **Classification supervisée (12 544 e-mails de test chronologiques sans doublons) :**
   - `Word2Vec (64D)` fait passer `KNN` de **95,60 %** (TF-IDF) à **98,02 %** de macro-F1 (3,6× plus rapide), mais dégrade les modèles linéaires (~96,3 %).
   - `LinearSVC + TF-IDF` domine l'ensemble : **99,23 %** d'accuracy, **99,18 %** de macro-F1, **1,12 %** de faux positifs (53 FP, 44 FN) en **9,2 ms**.
2. **Triage à 3 voies (« À vérifier ») :**
   - `TriageKNN` envoie **2,98 %** des e-mails (374) en relecture humaine et intercepte **42,3 %** de ses erreurs.
   - L'abstention par marge sur `LinearSVC` (`|f| ≥ 0,50`) n'envoie que **4,07 %** en relecture tout en interceptant **74,2 %** des erreurs (`0,21 %` d'erreur automatique).
3. **Clustering non supervisé :** `Ward + Word2Vec` multiplie l'ARI par **3,5×** par rapport à `TF-IDF + SVD` (`0,421` vs `0,120`). Le cluster « pur » de 472 ham trouvé en TF-IDF+SVD correspond au pied de page de la liste `R-help` (ETH Zurich).
4. **Agent LLM (`gpt-5.4-mini`) :** décisions identiques au mode local sur les 12 scénarios (`9/12`), mais **207× plus lent** (`3,125 s` vs `15,1 ms`) et sujet à un biais de déférence à l'outil sur `H4`.

---

## Exécution locale

> **Dataset TREC 2007 (`trec07p.zip`, 276 Mo) :** L'archive dépassant la limite GitHub de 100 Mo par fichier Git, elle est hébergée dans la **Release privée** [`dataset-trec07p`](https://github.com/sayouba2/smart-email-filter/releases/tag/dataset-trec07p) (réservée aux collaborateurs du dépôt ; ne pas redistribuer publiquement). Les clés `.env.local`, le modèle `.joblib` et la base `.triage/` restent exclus via `.gitignore`.

```bash
# 1. Installer les dépendances
pip install -r requirements-app.txt

# 2. Télécharger et décompresser le dataset à la racine (ou via l'onglet Releases)
gh release download dataset-trec07p -p trec07p.zip
unzip trec07p.zip

# 3. Réentraîner le modèle et lancer l'application Streamlit
python src/trec07_train_app.py
streamlit run src/streamlit_app.py

# 4. Reproduire le benchmark
python experiments/run_paper_experiments.py
```

Pour exécuter les notebooks dans `notebooks/`, lancer Jupyter depuis la racine du dépôt avec `PYTHONPATH=src`.
