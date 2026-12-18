import io
import re
import warnings

import matplotlib.pyplot as plt
import nltk
import pandas as pd
import plotly.express as px
import seaborn as sns
import streamlit as st

from nltk.stem import WordNetLemmatizer
from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer, ENGLISH_STOP_WORDS
from sklearn.metrics import silhouette_score
from scipy.cluster.hierarchy import linkage, dendrogram
from wordcloud import WordCloud

warnings.filterwarnings("ignore")

# --------------------------------------------------
# 1. CONFIGURATION DE L'APPLICATION
# --------------------------------------------------

st.set_page_config(
    page_title="Anthem Clustering",
    page_icon="🌍",
    layout="wide"
)

st.title("🌍 Anthem Clustering")
st.write("Analyse et regroupement des hymnes nationaux.")

# --------------------------------------------------
# 2. NETTOYAGE DES TEXTES
# --------------------------------------------------

@st.cache_resource
def load_lemmatizer():
    """Charge WordNet pour la lemmatisation."""
    try:
        nltk.download("wordnet", quiet=True)
        return WordNetLemmatizer()
    except Exception:
        return None


lemmatizer = load_lemmatizer()
stop_words = set(ENGLISH_STOP_WORDS)


def clean_text(text):
    """Nettoie et prépare le texte d'un hymne."""

    text = str(text).lower()

    # Supprimer les balises HTML et les URL
    text = re.sub(r"<.*?>", " ", text)
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)

    # Garder uniquement les lettres
    words = re.findall(r"[a-z]+", text)

    cleaned_words = []

    for word in words:

        # Supprimer les mots vides
        if word in stop_words:
            continue

        # Lemmatisation
        if lemmatizer is not None:
            try:
                word = lemmatizer.lemmatize(word)
            except Exception:
                pass

        cleaned_words.append(word)

    return " ".join(cleaned_words)


# --------------------------------------------------
# 3. CHARGEMENT ET CLUSTERING
# --------------------------------------------------

@st.cache_data(show_spinner=False)
def analyze_data(file_bytes, kmeans_k, hierarchical_k):

    # Charger le CSV
    df = pd.read_csv(io.BytesIO(file_bytes))

    # Vérifier les colonnes nécessaires
    required_columns = {"Country", "Anthem"}

    if not required_columns.issubset(df.columns):
        raise ValueError(
            "Le fichier doit contenir les colonnes Country et Anthem."
        )

    # Supprimer les hymnes manquants
    df = df.dropna(subset=["Anthem"]).copy()

    df["Anthem"] = df["Anthem"].astype(str)

    df = df[df["Anthem"].str.strip() != ""].reset_index(drop=True)

    if len(df) < 3:
        raise ValueError("Le dataset doit contenir au moins 3 hymnes.")

    # Le clustering hiérarchique demande beaucoup de mémoire.
    if len(df) > 1000:
        raise ValueError(
            "Pour cette application, utilise un dataset de 1 000 lignes maximum."
        )

    # Nettoyage des textes
    df["Cleaned_Anthem"] = df["Anthem"].apply(clean_text)

    # Vectorisation TF-IDF
    vectorizer = TfidfVectorizer(
        stop_words="english",
        max_features=5000
    )

    X = vectorizer.fit_transform(df["Cleaned_Anthem"])

    if X.shape[1] == 0:
        raise ValueError("Aucun mot exploitable trouvé dans les hymnes.")

    # ----------------------------------------------
    # K-MEANS
    # ----------------------------------------------

    kmeans_k = min(max(2, kmeans_k), len(df) - 1)

    kmeans = KMeans(
        n_clusters=kmeans_k,
        random_state=42,
        n_init=10
    )

    df["KMeans_Cluster"] = kmeans.fit_predict(X)

    # ----------------------------------------------
    # CLUSTERING HIÉRARCHIQUE
    # ----------------------------------------------

    hierarchical_k = min(max(2, hierarchical_k), len(df) - 1)

    # Conversion en matrice dense pour Ward
    X_dense = X.toarray()

    hierarchical = AgglomerativeClustering(
        n_clusters=hierarchical_k
    )

    df["Hierarchical_Cluster"] = hierarchical.fit_predict(X_dense)

    # ----------------------------------------------
    # RÉDUCTION DE DIMENSION EN 2D
    # ----------------------------------------------

    svd = TruncatedSVD(
        n_components=2,
        random_state=42
    )

    components = svd.fit_transform(X)

    df["SVD1"] = components[:, 0]
    df["SVD2"] = components[:, 1]

    # ----------------------------------------------
    # SCORES SILHOUETTE
    # ----------------------------------------------

    km_score = silhouette_score(
        X,
        df["KMeans_Cluster"]
    )

    hierarchical_score = silhouette_score(
        X,
        df["Hierarchical_Cluster"]
    )

    # ----------------------------------------------
    # MÉTHODE DU COUDE
    # ----------------------------------------------

    ks = range(2, min(20, len(df) - 1) + 1)

    inertias = []

    for k in ks:

        model = KMeans(
            n_clusters=k,
            random_state=42,
            n_init=10
        )

        model.fit(X)

        inertias.append(model.inertia_)

    # ----------------------------------------------
    # MÉTHODE SILHOUETTE POUR K-MEANS
    # ----------------------------------------------

    silhouette_ks = range(2, min(10, len(df) - 1) + 1)

    silhouette_values = []

    for k in silhouette_ks:

        model = KMeans(
            n_clusters=k,
            random_state=42,
            n_init=10
        )

        labels = model.fit_predict(X)

        score = silhouette_score(X, labels)

        silhouette_values.append(score)

    # ----------------------------------------------
    # DENDROGRAMME
    # ----------------------------------------------

    tree = linkage(X_dense, method="ward")

    return (
        df,
        X,
        km_score,
        hierarchical_score,
        list(ks),
        inertias,
        list(silhouette_ks),
        silhouette_values,
        tree
    )


# --------------------------------------------------
# 4. BARRE LATÉRALE
# --------------------------------------------------

st.sidebar.header("📁 Importer les données")

uploaded_file = st.sidebar.file_uploader(
    "Importer anthems.csv",
    type=["csv"]
)

st.sidebar.markdown("---")

st.sidebar.header("⚙️ Paramètres")

kmeans_k = st.sidebar.slider(
    "Nombre de clusters K-Means",
    2, 20, 17
)

hierarchical_k = st.sidebar.slider(
    "Nombre de clusters hiérarchiques",
    2, 20, 10
)

if uploaded_file is None:

    st.info("Importe ton fichier anthems.csv pour commencer.")

    st.markdown("""
    ### Fonctionnalités

    - Nettoyage des hymnes
    - Vectorisation TF-IDF
    - Clustering K-Means
    - Clustering hiérarchique
    - Méthode du coude
    - Méthode silhouette
    - Visualisation 2D
    - Carte géographique
    - Nuages de mots
    """)

    st.stop()


# --------------------------------------------------
# 5. EXÉCUTION DE L'ANALYSE
# --------------------------------------------------

try:

    with st.spinner("Analyse des hymnes en cours..."):

        results = analyze_data(
            uploaded_file.getvalue(),
            kmeans_k,
            hierarchical_k
        )

    (
        df,
        X,
        km_score,
        hierarchical_score,
        ks,
        inertias,
        silhouette_ks,
        silhouette_values,
        tree
    ) = results

except Exception as error:

    st.error(f"Erreur : {error}")

    st.stop()


# --------------------------------------------------
# 6. INDICATEURS PRINCIPAUX
# --------------------------------------------------

col1, col2, col3, col4 = st.columns(4)

col1.metric("Nombre de pays", len(df))

col2.metric("Variables TF-IDF", X.shape[1])

col3.metric("Silhouette K-Means", f"{km_score:.3f}")

col4.metric("Silhouette hiérarchique", f"{hierarchical_score:.3f}")


# --------------------------------------------------
# 7. ONGLETS DE L'APPLICATION
# --------------------------------------------------

tabs = st.tabs([
    "📊 Données",
    "📉 Méthode du coude",
    "🎯 Silhouette",
    "🧩 Visualisation 2D",
    "🗺️ Carte",
    "☁️ Nuages de mots"
])


# --------------------------------------------------
# ONGLET 1 : EXPLORATION DES DONNÉES
# --------------------------------------------------

with tabs[0]:

    st.subheader("Aperçu du dataset")

    st.dataframe(df, use_container_width=True)

    method = st.selectbox(
        "Choisir la méthode",
        ["K-Means", "Hiérarchique"]
    )

    column = (
        "KMeans_Cluster"
        if method == "K-Means"
        else "Hierarchical_Cluster"
    )

    counts = df[column].value_counts().sort_index()

    fig, ax = plt.subplots(figsize=(9, 4))

    sns.barplot(
        x=counts.index.astype(str),
        y=counts.values,
        ax=ax
    )

    ax.set_xlabel("Cluster")
    ax.set_ylabel("Nombre de pays")
    ax.set_title(f"Répartition des pays — {method}")

    st.pyplot(fig)

    plt.close(fig)

    cluster_choice = st.selectbox(
        "Afficher les pays d'un cluster",
        sorted(df[column].unique())
    )

    st.dataframe(
        df.loc[
            df[column] == cluster_choice,
            ["Country", "Anthem"]
        ],
        use_container_width=True
    )


# --------------------------------------------------
# ONGLET 2 : MÉTHODE DU COUDE
# --------------------------------------------------

with tabs[1]:

    st.subheader("Méthode du coude — K-Means")

    fig, ax = plt.subplots(figsize=(9, 5))

    ax.plot(ks, inertias, marker="o")

    ax.set_xlabel("Nombre de clusters")
    ax.set_ylabel("Inertie")
    ax.set_title("Méthode du coude")

    ax.grid(alpha=0.3)

    st.pyplot(fig)

    plt.close(fig)

    st.caption(
        "Le coude donne une indication du nombre de clusters pertinent."
    )


# --------------------------------------------------
# ONGLET 3 : SILHOUETTE ET DENDROGRAMME
# --------------------------------------------------

with tabs[2]:

    st.subheader("Comparaison des scores silhouette")

    score_df = pd.DataFrame({
        "Méthode": ["K-Means", "Hiérarchique"],
        "Score silhouette": [km_score, hierarchical_score]
    })

    st.dataframe(score_df, use_container_width=True)

    fig, ax = plt.subplots(figsize=(9, 5))

    ax.plot(
        silhouette_ks,
        silhouette_values,
        marker="o"
    )

    ax.set_xlabel("Nombre de clusters")
    ax.set_ylabel("Score silhouette")
    ax.set_title("Silhouette pour K-Means")

    ax.grid(alpha=0.3)

    st.pyplot(fig)

    plt.close(fig)

    st.subheader("Dendrogramme hiérarchique")

    fig, ax = plt.subplots(figsize=(12, 6))

    dendrogram(
        tree,
        truncate_mode="lastp",
        p=30,
        ax=ax
    )

    ax.set_title("Dendrogramme")
    ax.set_xlabel("Groupes de pays")
    ax.set_ylabel("Distance")

    st.pyplot(fig)

    plt.close(fig)


# --------------------------------------------------
# ONGLET 4 : VISUALISATION 2D
# --------------------------------------------------

with tabs[3]:

    st.subheader("Visualisation des clusters en 2D")

    method = st.radio(
        "Méthode de clustering",
        ["K-Means", "Hiérarchique"],
        horizontal=True,
        key="visualisation_2d_method"
    )

    column = (
        "KMeans_Cluster"
        if method == "K-Means"
        else "Hierarchical_Cluster"
    )

    fig, ax = plt.subplots(figsize=(10, 7))

    sns.scatterplot(
        data=df,
        x="SVD1",
        y="SVD2",
        hue=column,
        palette="viridis",
        s=90,
        ax=ax
    )

    ax.set_title(f"Clusters des pays — {method}")

    ax.legend(
        title="Cluster",
        bbox_to_anchor=(1.02, 1),
        loc="upper left"
    )

    st.pyplot(fig)

    plt.close(fig)


# --------------------------------------------------
# ONGLET 5 : CARTE GÉOGRAPHIQUE
# --------------------------------------------------

with tabs[4]:

    st.subheader("Répartition des clusters dans le monde")

    method = st.radio(
        "Méthode pour la carte",
        ["K-Means", "Hiérarchique"],
        horizontal=True,
        key="carte_method"
    )

    column = (
        "KMeans_Cluster"
        if method == "K-Means"
        else "Hierarchical_Cluster"
    )

    map_df = df[["Country", column]].dropna().copy()

    map_df[column] = map_df[column].astype(str)

    fig = px.choropleth(
        map_df,
        locations="Country",
        locationmode="country names",
        color=column,
        hover_name="Country",
        title=f"Clusters des pays — {method}"
    )

    fig.update_layout(
        geo=dict(
            showcoastlines=True,
            projection_type="natural earth"
        )
    )

    st.plotly_chart(fig, use_container_width=True)

    st.caption(
        "Certains pays peuvent ne pas apparaître si leur nom "
        "n'est pas reconnu par la carte."
    )


# --------------------------------------------------
# ONGLET 6 : NUAGES DE MOTS
# --------------------------------------------------

with tabs[5]:

    st.subheader("Nuages de mots par cluster")

    method = st.radio(
        "Méthode de clustering",
        ["K-Means", "Hiérarchique"],
        horizontal=True,
        key="nuages_mots_method"
    )

    column = (
        "KMeans_Cluster"
        if method == "K-Means"
        else "Hierarchical_Cluster"
    )

    cluster_choice = st.selectbox(
        "Choisir un cluster",
        sorted(df[column].unique())
    )

    cluster_text = " ".join(
        df.loc[
            df[column] == cluster_choice,
            "Cleaned_Anthem"
        ]
    )

    if cluster_text.strip():

        wordcloud = WordCloud(
            width=1000,
            height=500,
            background_color="white",
            collocations=False
        ).generate(cluster_text)

        fig, ax = plt.subplots(figsize=(12, 6))

        ax.imshow(wordcloud, interpolation="bilinear")
        ax.axis("off")

        ax.set_title(f"Nuage de mots — Cluster {cluster_choice}")

        st.pyplot(fig)

        plt.close(fig)

    else:

        st.warning("Aucun texte disponible pour ce cluster.")


# --------------------------------------------------
# 8. TÉLÉCHARGEMENT DES RÉSULTATS
# --------------------------------------------------

st.sidebar.markdown("---")

st.sidebar.subheader("⬇️ Télécharger les résultats")

csv = df.to_csv(index=False).encode("utf-8-sig")

st.sidebar.download_button(
    label="Télécharger les clusters CSV",
    data=csv,
    file_name="anthems_with_clusters.csv",
    mime="text/csv"
)