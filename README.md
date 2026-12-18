# 🌍 Anthem Clustering — NLP, TF-IDF & Unsupervised Learning

Regrouper **190 hymnes nationaux** par la similarité de leur discours : nettoyage linguistique, *feature engineering*, réduction de dimension, clustering non supervisé — et lecture critique des résultats.

> **Le résultat honnête de ce projet** : les hymnes ne forment pas des familles étanches, mais un **continuum de registres** (combat libérateur, bénédiction divine, panafricanisme, allégeance monarchique…). Le notebook le démontre, le mesure et l'interprète.

---

## 📌 Aperçu

| | |
|---|---|
| **Données** | `anthems.csv` — 190 hymnes, 6 continents, codes ISO alpha-2 / alpha-3 |
| **Problème** | apprentissage **non supervisé** : aucune étiquette de « type d'hymne » |
| **Représentations** | TF-IDF (uni + bi-grammes) · **21 features interprétables** (stylométrie + lexiques thématiques) |
| **Algorithmes** | K-Means · CAH (Ward, average/cosinus) · clustering thématique |
| **Évaluation** | silhouette, Calinski-Harabasz, Davies-Bouldin, ARI, corrélation cophénétique |
| **Modèle retenu** | K-Means, **k = 12** clusters de 8 à 22 pays (silhouette 0,064) |
| **Livrables** | notebook exécuté, 20 figures, 3 jeux de données exportés |

**Trois résultats marquants**

1. **Les clusters sont des registres de discours, pas des voisinages géographiques** : 5 clusters sur 12 seulement ont un continent majoritaire > 40 %.
2. **Forme ≠ contenu** : ARI ≈ 0 entre le clustering lexical (TF-IDF) et le clustering thématique (lexiques) — les deux vues sont complémentaires.
3. **Trois doublons historiques** faussent les métriques s'ils ne sont pas traités : Grèce = Chypre, Chine = Macao, RDC ≈ Congo (Jaccard 0,98).

---

## 📂 Dataset

`anthems.csv` — hymnes nationaux (traductions anglaises) + métadonnées pays.

| Colonne | Description |
|---|---|
| `Country` | Nom du pays |
| `Anthem` | Texte de l'hymne |
| `Alpha-2` / `Alpha-3` | Codes ISO |
| `Continent` | Continent d'appartenance (utilisé **uniquement** en validation externe) |

**Répartition** — Afrique 56 · Europe 44 · Asie 44 · Amérique du Nord 24 · Amérique du Sud 12 · Océanie 10.

Le déséquilibre (Afrique 5,6× l'Océanie) interdit d'utiliser le continent comme variable d'entrée : les clusters sont lus en **proportions intra-cluster**, jamais en effectifs bruts.

---

## 🧹 Pipeline de prétraitement

```
anthems.csv
   │
   ├─ 1. Réparation d'encodage      ftfy  (11 hymnes en mojibake : weÃ¢â‚¬â„¢ll)
   ├─ 2. Normalisation              minuscules, accents, HTML, ponctuation, clitiques (we'll → we)
   ├─ 3. Filtrage                   stopwords EN + archaïsmes (thee, hast, unto) + mots grammaticaux
   ├─ 4. Lemmatisation POS-aware    pos_tag + WordNetLemmatizer  → 2 951 lemmes
   ├─ 5. Feature engineering        21 features (13 structurelles + 6 lexiques + 2 indices)
   ├─ 6. TF-IDF                     uni+bi-grammes, min_df=2, max_df=0.85, sublinear, L2 → 1 742 features
   ├─ 7. Réduction de dimension     TruncatedSVD 50 comp. (42,7 % de variance) → espace LSA normalisé
   └─ 8. Clustering + évaluation    K-Means / CAH / thématique + métriques internes + ARI
```

**Choix techniques justifiés dans le notebook**

* **`(1, 2)`-grammes** : les hymnes sont formulaïques (`god bless`, `long live`, `native land`) ; les bi-grammes captent ces formules que les uni-grammes diluent (1 222 → 1 742 features).
* **`sublinear_tf`** : les hymnes sont très répétitifs ; sans `1 + log(tf)`, les refrains écrasent tout le reste.
* **L2 + cosinus** : neutralise la longueur (de 21 à 603 mots selon les pays) et rend Ward utilisable sur du TF-IDF.
* **Clustering dans l'espace LSA** : dans les 1 742 dimensions brutes, la similarité cosinus moyenne est de 0,047 (documents quasi orthogonaux) et aucune partition équilibrée n'existe ; après SVD, elle passe à 0,114 et les clusters deviennent exploitables.
* **Règle de choix de `k`** : maximiser la silhouette **sous contrainte d'un effectif minimal de 5 pays** — garde-fou contre les micro-clusters de doublons dont la silhouette est artificiellement parfaite.

---

## 🔧 Feature engineering

### Features structurelles (13)

| Feature | Ce qu'elle mesure |
|---|---|
| `n_words`, `n_unique_words`, `n_sentences` | taille, découpage |
| `ttr`, `hapax_ratio` | richesse lexicale (attention : le TTR baisse mécaniquement avec la longueur, ρ = −0,59) |
| `avg_word_len`, `long_word_ratio` | registre |
| `top_word_share` | répétitivité (refrains, anaphores) |
| `exclam_rate`, `question_rate` | intensité rhétorique |
| `collective_rate`, `individual_rate`, `collective_bias` | « we/our » vs « I/my » — **81,6 % des hymnes n'emploient aucun « je »** |
| `archaic_rate` | densité archaïque (Canada 17,2 · Chypre/Grèce 15,8 · Tonga 15,6 pour 100 mots) |

### Lexiques thématiques (6)

Densité mesurée **pour 100 mots** (formes lemmatisées, 25,6 % des lemmes couverts) :

| Lexique | Exemples de formes |
|---|---|
| **Liberté** | freedom, free, liberty, liberate, independent, right |
| **Patrie** | fatherland, motherland, homeland, nation, native, land, ancestor |
| **Foi** | god, lord, heaven, faith, sacred, divine, pray, bless, soul |
| **Combat** | war, fight, battle, blood, die, martyr, sword, enemy, victory, glory |
| **Nature** | mountain, river, sea, ocean, sky, sun, star, forest, valley |
| **Unité** | unity, unite, brother, sister, people, heart, voice, hymn, peace |

Deux indices composites : `indice_sacre_martial` (z Foi + z Combat) et `indice_pastoral` (z Nature + z Patrie − z Combat).

---

## 🤖 Clustering & évaluation

| Modèle | k | Silhouette | Plus petit cluster | Verdict |
|---|---|---|---|---|
| **K-Means (LSA)** | **12** | **0,064** | 8 | ✅ retenu |
| CAH — Ward | 11 | 0,062 | 6 | quasi équivalent (écart dans le bruit) |
| CAH — average / cosinus | 2 | 0,106 | **2** | ❌ disqualifié : partition 188 + 2 (chaînage) |

* **ARI K-Means ↔ Ward = 0,15** — les deux algorithmes ne partagent que ~15 % de structure : les frontières dépendent de l'algorithme, donc les conclusions restent au niveau des registres, pas des affectations individuelles.
* **Corrélation cophénétique = 0,30** — le dendrogramme déforme les distances : la CAH impose une hiérarchie que les données n'ont pas.
* **Silhouette moyenne 0,064 et 21,6 % de silhouettes négatives** — structure *molle*, assumée et commentée plutôt que masquée.

### Clustering thématique (features interprétables)

| | Silhouette | Segments |
|---|---|---|
| k = 2 (optimal) | **0,201** | 38 « patrie + combat » vs 152 « unité + patrie » |
| k = 4 (lecture opérationnelle) | 0,113 | 69 · 59 · 34 · 28 pays |

**ARI avec le clustering lexical ≈ 0 (−0,003)** : le TF-IDF regroupe des **manières de dire**, les lexiques regroupent des **thèmes**.

---

## 📊 Résultats — 12 registres d'hymnes

| # | n | Registre | Pays centraux |
|---|---|---|---|
| C0 | 22 | Patrie en armes (sol, drapeau, défense) | Guatemala, États-Unis, Tchéquie |
| C1 | 18 | Lutte anti-coloniale (marche, indépendance) | Burkina Faso, Sahara occidental, Kirghizistan |
| C2 | 8 | Bénédiction divine (hymne-prière bref) | Lettonie, Tanzanie, Grenade |
| C3 | 14 | Territoire sacré (géographie, patrie charnelle) | Liban, Russie, Kazakhstan |
| C4 | 22 | Combat libérateur (chaînes, serment, gloire) | Argentine, Équateur, Chili, France |
| C5 | 19 | Salut civique (mère-patrie, paix) | Soudan du Sud, Namibie, Myanmar |
| C6 | 14 | Paysage & sphère germanique | Guinée-Bissau, Brésil, Luxembourg |
| C7 | 17 | Allégeance monarchique | Espagne, Jordanie, Arabie saoudite |
| C8 | 16 | Unité nationale | Nigeria, Kenya, Gambie, Sierra Leone |
| C9 | 11 | Panafricanisme | Guinée, Mali, Sénégal, Angola |
| C10 | 11 | Îles et royaumes (Commonwealth, Golfe) | Salomon, Royaume-Uni, Brunei, Tonga |
| C11 | 18 | Fierté du renouveau (avenir, prospérité) | Bénin, Guyana, Hongrie, Autriche |

Chaque cluster est documenté dans le notebook par : **termes spécifiques** (poids dans le cluster moins hors cluster), **pays les plus proches du centroïde**, **profil thématique en z-scores**, **composition complète**, **extrait d'hymne** et **nuage de mots**.

![Carte des clusters](figures/19_carte_clusters.png)

---

## 📈 Visualisations (20 figures, toutes interprétées)

| Bloc | Figures |
|---|---|
| **EDA** | longueurs par continent · vocabulaire et concentration (927 lemmes = 80 % des occurrences) · distribution des similarités de Jaccard |
| **Features** | nuages de features structurelles · thèmes par continent · matrice de corrélations (Spearman) · radar par continent |
| **TF-IDF / SVD** | termes les plus pondérés · variance expliquée · projection 2D des hymnes |
| **Choix de k** | tableau de bord 4 critères · diagramme de silhouette · silhouette selon le linkage |
| **Structure** | dendrogramme étiqueté (+ vue contractée) · matrice ARI entre partitions |
| **Clusters** | profils thématiques · signature stylistique · heatmap clusters × continents · nuages de mots · carte du monde |

![Signature des clusters](figures/17_profils_clusters.png)

---

## 🗃️ Arborescence

```
national-anthem-clustering/
├── LICENSE
├── README.md
├── data/
│   ├── anthems.csv
│   ├── anthems_features.csv
│   └── anthems_with_clusters.csv
├── figures/
│   ├── 01_longueur_hymnes.png
│   ├── 02_vocabulaire.png
│   ├── 03_features_structurelles.png
│   ├── 03_jaccard_paires.png
│   ├── 04_themes_par_continent.png
│   ├── 05_correlations.png
│   ├── 06_radar_continents.png
│   ├── 07_tfidf_termes.png
│   ├── 08_svd_variance.png
│   ├── 09_svd_plan.png
│   ├── 10_choix_k.png
│   ├── 11_silhouette_kmeans.png
│   ├── 12_dendrogramme.png
│   ├── 13_silhouette_linkages.png
│   ├── 14_ari_modeles.png
│   ├── 15_profils_thematiques.png
│   ├── 16_clusters_continents.png
│   ├── 17_profils_clusters.png
│   ├── 18_wordclouds.png
│   └── 19_carte_clusters.png
├── model/
│   └── anthems_vectorized.pkl
├── national-anthem-clustering.ipynb
├── national-anthem-clustering.pdf
└── original/
    ├── app.py
    ├── national-anthem-clustering.ipynb
    └── requirements.txt

```

> Les fichiers `anthems_with_clusters_hierarchical.csv` et `national-anthem-clustering.pdf` proviennent de la **v1** et ne correspondent plus au pipeline actuel.

---

## ▶️ Exécution

### 1. Dépendances

```bash
pip install pandas numpy scikit-learn scipy matplotlib seaborn nltk wordcloud geopandas ftfy jupyter
```

Testé avec Python 3.12 · scikit-learn 1.9 · pandas 3.1 · GeoPandas 1.2.

### 2. Lancer le notebook

```bash
jupyter lab national-anthem-clustering.ipynb
```

Puis *Run All*. Le notebook est **autonome** :

* téléchargement silencieux des ressources NLTK (`stopwords`, `wordnet`, `punkt`, tagger) ;
* fond de carte **local** (`data/world_countries.geojson`) — aucun accès réseau nécessaire pour la carte ;
* graine fixée (`SEED = 42`) sur K-Means, la SVD et les nuages de mots : les résultats sont **reproductibles**.

L'exécution complète prend quelques minutes (essentiellement la CAH, les ~18 000 paires de Jaccard et les nuages de mots).

---

## 🚀 Technologies

Python 3 · pandas / numpy · scikit-learn · SciPy (linkage, dendrogramme, cophenetic) · NLTK (tokenisation, POS, WordNet) · ftfy (réparation d'encodage) · matplotlib / seaborn · GeoPandas · WordCloud

---

## ⚠️ Limites

* **Corpus traduit** : une proximité lexicale peut refléter une tradition de traduction commune plutôt qu'une proximité culturelle (cas du terme `german` dans C6).
* **Lexiques manuels** : 25,6 % des lemmes couverts ; « land » ou « free » restent ambigus, le contexte n'est pas pris en compte.
* **Structure faible** : silhouette 0,064, ARI de 0,15 entre algorithmes → frontières instables, affectations individuelles non fiables.
* **`k` conventionnel** : plateau entre k = 9 et 12 ; k = 12 est un choix argumenté, pas une vérité.
* **Couverture cartographique** : 22 îles et micro-États absents du fond 110m — dont l'essentiel du cluster C10, sous-représenté visuellement.
* **Pas encore de stabilité (bootstrap)** ni de validation externe (dates d'adoption, familles linguistiques).

---

## ✨ Pistes

1. **Embeddings contextuels** (sentence-transformers multilingues) sur les textes **originaux** : captent la paraphrase là où le TF-IDF ne voit que le mot.
2. **Consensus clustering** : re-clustériser sur 100 échantillons bootstrap et ne conserver que les clusters récurrents.
3. **Topic modelling** (NMF / LDA) : mieux adapté qu'un partitionnement dur à un continuum — chaque hymne reçoit un *mélange* de thèmes.
4. **Validation externe** : croiser les clusters avec l'année d'adoption, la famille linguistique, le régime politique.
5. **Comparaison original / traduction** : séparer l'effet de traduction de l'effet culturel.
6. **Application interactive** (Streamlit) pour explorer les clusters et les hymnes.

---

## 👤 Auteur

**Alex Alkhatib**
Projet NLP — Clustering des Hymnes Nationaux

---

## 📄 Licence

MIT License
Copyright (c) 2025 Alex Alkhatib
