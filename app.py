import os
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st

# Configuration générale de la page
st.set_page_config(
    page_title="Détecteur de commandes à perte",
    page_icon="📉",
    layout="wide",
)

# Chemins robustes (fonctionne quel que soit le dossier de lancement)
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "modele_risque_perte.joblib")


@st.cache_resource
def charger_modele():
    return joblib.load(MODEL_PATH)


def format_usd(valeur):
    return f"{valeur:,.2f} $".replace(",", " ")


def ratio_pour_proba(modele, p):
    """Calcule le ratio 'reste après remise & livraison' correspondant à une probabilité p."""
    coef = float(modele.named_steps["modele"].coef_[0][0])
    intercept = float(modele.named_steps["modele"].intercept_[0])
    moy = float(modele.named_steps["scaler"].mean_[0])
    ecart = float(modele.named_steps["scaler"].scale_[0])
    logit = np.log(p / (1.0 - p))
    return float(moy + ((logit - intercept) / coef) * ecart)


# Chargement du modèle entraîné
if not os.path.exists(MODEL_PATH):
    st.error("Fichier `modele_risque_perte.joblib` introuvable à côté de `app.py`.")
    st.stop()

modele = charger_modele()

# En-tête
st.title("📉 Simulateur de risque de commandes à perte (E-commerce)")
st.markdown(
    "Estimez **avant la validation du panier** la probabilité qu'une commande fasse perdre de l'argent "
    "à l'entreprise, même lorsque le coût exact du produit n'est pas encore connu."
)
st.caption(
    "Projet Data Science / Machine Learning • Modèle : Régression Logistique parcimonieuse (1 variable clé) "
    "• ROC-AUC sur produits jamais vus : **0.960** • Données d'entraînement synthétiques (200 000 commandes)."
)

tab_sim, tab_analyse = st.tabs(["🎛️ Simulateur interactif", "📊 Analyses & Performance du modèle"])

# ==============================================================================
# ONGLET 1 : SIMULATEUR INTERACTIF
# ==============================================================================
with tab_sim:
    with st.sidebar:
        st.header("🧾 Paramètres de la commande")
        prix_unitaire = st.number_input(
            "Prix unitaire ($)", min_value=0.01, max_value=10000.0, value=80.0, step=5.0
        )
        quantite = st.number_input(
            "Quantité", min_value=1, max_value=100, value=1, step=1
        )
        taux_remise = st.slider(
            "Taux de remise (%)", min_value=0.0, max_value=50.0, value=15.0, step=0.5
        )
        cout_livraison = st.number_input(
            "Coût de livraison ($)", min_value=0.0, max_value=500.0, value=18.0, step=1.0
        )

        st.divider()
        st.header("⚙️ Politique d'alerte")
        options_seuils = {
            "50% — Gain net optimal (+93,5 k$ sur le test)": 0.50,
            "40% — Alerte prudente (+92,5 k$ sur le test)": 0.40,
            "30% — Meilleur F1-Score (0.787)": 0.30,
        }
        choix_seuil = st.selectbox("Seuil de déclenchement", list(options_seuils.keys()), index=0)
        seuil_proba = options_seuils[choix_seuil]
        seuil_ratio = ratio_pour_proba(modele, seuil_proba)

        st.caption(
            f"À ce seuil, une alerte se déclenche dès qu'il reste moins de "
            f"**{seuil_ratio * 100:.1f} %** du prix catalogue après remise et livraison."
        )

    # Calculs métier & prédiction
    prix_brut = prix_unitaire * quantite
    montant_remise = prix_brut * (taux_remise / 100.0)
    montant_net = prix_brut - montant_remise
    ratio = (montant_net - cout_livraison) / prix_brut
    ratio_clip = float(np.clip(ratio, -1.0, 1.0))

    X_new = pd.DataFrame({"ratio_reste_apres_livraison": [ratio_clip]})
    proba_perte = float(modele.predict_proba(X_new)[0, 1])
    proba_pct = proba_perte * 100.0

    remise_max = (1.0 - seuil_ratio - (cout_livraison / prix_brut)) * 100.0
    port_max = prix_brut * (1.0 - (taux_remise / 100.0) - seuil_ratio)
    prix_min_sans_remise = cout_livraison / max(1.0 - seuil_ratio, 1e-6)

    # 3 indicateurs clés en haut
    col1, col2, col3 = st.columns(3)
    col1.metric(
        "Panier après remise",
        format_usd(montant_net),
        delta=f"Remise : -{format_usd(montant_remise)}" if montant_remise > 0 else "Aucune remise",
        delta_color="off",
    )
    col2.metric(
        "Reste après remise & livraison",
        f"{ratio * 100:.1f} %",
        delta=f"Seuil d'alerte : {seuil_ratio * 100:.1f} %",
        delta_color="normal" if ratio >= seuil_ratio else "inverse",
    )
    col3.metric(
        "Risque de perte estimé",
        f"{proba_pct:.1f} %",
        delta="Au-dessus du seuil" if proba_perte >= seuil_proba else "Sous le seuil",
        delta_color="inverse" if proba_perte >= seuil_proba else "normal",
    )

    # Bandeau d'alerte + recommandation commerciale
    if proba_pct < 20:
        st.success(f"**Risque FAIBLE ({proba_pct:.1f} %) — Feu vert.** Cette commande présente une marge confortable.")
    elif proba_perte < seuil_proba:
        st.info(f"**Risque MODÉRÉ ({proba_pct:.1f} %) — Sous le seuil d'alerte ({int(seuil_proba * 100)} %).** Commande acceptable, à surveiller.")
    elif proba_pct < 70:
        st.warning(f"**Risque ÉLEVÉ ({proba_pct:.1f} %) — Alerte marge.** La commande dépasse le seuil de {int(seuil_proba * 100)} %.")
    else:
        st.error(f"**Risque CRITIQUE ({proba_pct:.1f} %) — Perte quasi certaine.** Action recommandée avant validation.")

    st.subheader("💡 Recommandation commerciale")
    if proba_perte >= seuil_proba:
        if remise_max >= 0:
            st.markdown(
                f"- **Option 1 (remise)** : plafonner la remise à **{remise_max:.1f} % maximum** "
                f"(au lieu de {taux_remise:.1f} %).\n"
                f"- **Option 2 (livraison)** : ramener le coût de livraison pris en charge à "
                f"**{format_usd(max(port_max, 0.0))} maximum** (au lieu de {format_usd(cout_livraison)})."
            )
        else:
            st.markdown(
                f"- Même **sans aucune remise**, les frais de livraison (**{format_usd(cout_livraison)}**) "
                f"sont trop élevés pour un panier de **{format_usd(prix_brut)}**.\n"
                f"- **Pistes** : facturer une partie du port au client, ou fixer un panier minimum "
                f"d'environ **{format_usd(prix_min_sans_remise)}**."
            )
    else:
        st.markdown(
            f"- La commande reste sous le seuil de risque de **{int(seuil_proba * 100)} %**.\n"
            f"- Marge de manœuvre disponible : vous pouvez accorder jusqu'à **{max(remise_max, 0.0):.1f} %** "
            f"de remise totale avec ce coût de livraison avant de franchir le seuil d'alerte."
        )

    # Graphique de positionnement sur la courbe de risque
    st.subheader("📈 Où se situe cette commande sur la courbe de risque ?")
    ratios_grid = np.linspace(0.20, 1.00, 250)
    X_grid = pd.DataFrame({"ratio_reste_apres_livraison": ratios_grid})
    probas_grid = modele.predict_proba(X_grid)[:, 1] * 100.0

    fig, ax = plt.subplots(figsize=(9, 4.2))
    ax.axvspan(40, 80, color="#f39c12", alpha=0.14, label="Zone du coût produit (40 % à 80 %)")
    ax.plot(ratios_grid * 100.0, probas_grid, color="#2c3e50", lw=2.5, label="Probabilité de perte (modèle)")
    ax.axvline(
        seuil_ratio * 100.0, color="#e74c3c", linestyle="--", lw=1.8,
        label=f"Seuil d'alerte {int(seuil_proba * 100)} % ({seuil_ratio * 100:.1f} %)"
    )

    x_pct = ratio * 100.0
    if x_pct < 20:
        ax.scatter([20.5], [proba_pct], color="#e74c3c", s=160, zorder=5, edgecolor="white", linewidth=1.8)
        ax.annotate(
            f"Cette commande\n({x_pct:.1f} %, hors échelle)",
            xy=(20.5, proba_pct), xytext=(28, max(proba_pct - 22, 12)),
            arrowprops=dict(arrowstyle="->", color="#e74c3c", lw=1.5),
            fontsize=9.5, fontweight="bold", color="#c0392b",
            bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#e74c3c", alpha=0.9),
        )
    else:
        x_plot = min(x_pct, 100.0)
        couleur_pt = "#e74c3c" if proba_perte >= seuil_proba else "#2ecc71"
        ax.scatter([x_plot], [proba_pct], color=couleur_pt, s=160, zorder=5, edgecolor="white", linewidth=1.8)
        offset_x = -18 if x_plot > 75 else 4
        offset_y = -18 if proba_pct > 70 else 10
        ax.annotate(
            f"Cette commande\n({x_pct:.1f} % → {proba_pct:.1f} %)",
            xy=(x_plot, proba_pct), xytext=(x_plot + offset_x, np.clip(proba_pct + offset_y, 5, 88)),
            arrowprops=dict(arrowstyle="->", color=couleur_pt, lw=1.5),
            fontsize=9.5, fontweight="bold", color=couleur_pt,
            bbox=dict(boxstyle="round,pad=0.3", fc="white", ec=couleur_pt, alpha=0.9),
        )

    ax.set_xlim(20, 100)
    ax.set_ylim(-4, 106)
    ax.set_xlabel("Reste après remise & livraison (% du prix catalogue)")
    ax.set_ylabel("Risque de perte estimé (%)")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper right", fontsize=8.5)
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

    with st.expander("ℹ️ Comment fonctionne ce modèle ? (Méthodologie & limites)"):
        st.markdown(
            """
            - **Variable clé** : `ratio_reste_apres_livraison = (Montant net - Coût de livraison) / Prix catalogue`.
            - **Validation rigoureuse** : séparation *train/test* par produit (`GroupShuffleSplit` sur 10 000 produits)
              afin d'évaluer le modèle uniquement sur des produits **jamais vus** pendant l'entraînement, sans fuite de données.
            - **Pourquoi un modèle simple à 1 variable ?** Après *feature engineering*, une simple Régression Logistique
              a fait aussi bien que Random Forest et Gradient Boosting (**ROC-AUC = 0.960**), tout en étant plus rapide,
              plus stable et directement traduisible en règle métier.
            - **Limites honnêtes** :
              1. Le jeu de données Kaggle utilisé est **synthétique** (commandes simulées sur 2026).
              2. Le modèle est pertinent pour estimer le risque **lorsque le coût produit est inconnu**
                 (ex. nouveau produit ou simulation rapide). Si le coût exact figure déjà dans l'ERP/comptabilité,
                 un calcul direct `Montant net - Livraison - Coût produit` reste évidemment exact.
              3. Les gains financiers simulés (**+93 463 $** sur 40 115 commandes test au seuil de 50 %) reposent sur
                 une hypothèse prudente de blocage des commandes alertées ; une alerte douce préserve davantage de ventes.
            """
        )

# ==============================================================================
# ONGLET 2 : ANALYSES & PERFORMANCE
# ==============================================================================
with tab_analyse:
    st.subheader("Comparaison des modèles (sur 40 115 commandes — produits jamais vus)")
    df_resume = pd.DataFrame([
        {"Modèle": "0. Baseline naïve (toujours rentable)", "Accuracy": 0.7631, "Précision": 0.0000, "Rappel": 0.0000, "F1-Score": 0.0000, "ROC-AUC": 0.5000},
        {"Modèle": "1. Régression Logistique (V1 - données brutes)", "Accuracy": 0.8652, "Précision": 0.7704, "Rappel": 0.6140, "F1-Score": 0.6833, "ROC-AUC": 0.9208},
        {"Modèle": "2. Random Forest (V1 - données brutes)", "Accuracy": 0.8922, "Précision": 0.8664, "Rappel": 0.6441, "F1-Score": 0.7389, "ROC-AUC": 0.9534},
        {"Modèle": "3. Gradient Boosting (V1 - données brutes)", "Accuracy": 0.8991, "Précision": 0.8400, "Rappel": 0.7093, "F1-Score": 0.7691, "ROC-AUC": 0.9586},
        {"Modèle": "4. Régression Logistique (V2 - avec ratios)", "Accuracy": 0.8999, "Précision": 0.8410, "Rappel": 0.7119, "F1-Score": 0.7711, "ROC-AUC": 0.9593},
        {"Modèle": "5. Champion ultra-léger (1 seule variable)", "Accuracy": 0.8998, "Précision": 0.8441, "Rappel": 0.7076, "F1-Score": 0.7698, "ROC-AUC": 0.9598},
    ])
    st.dataframe(df_resume, hide_index=True)

    st.subheader("Optimisation business du seuil (impact financier sur le jeu de test)")
    df_biz = pd.DataFrame([
        {"Seuil proba": "20 %", "Règle (< ratio)": "69.0 %", "Pertes évitées": "160 704 $", "Gains touchés": "140 966 $", "Gain net (blocage)": "+19 737 $"},
        {"Seuil proba": "30 % (F1 max)", "Règle (< ratio)": "65.6 %", "Pertes évitées": "150 774 $", "Gains touchés": "89 844 $", "Gain net (blocage)": "+60 930 $"},
        {"Seuil proba": "40 %", "Règle (< ratio)": "62.9 %", "Pertes évitées": "127 787 $", "Gains touchés": "35 267 $", "Gain net (blocage)": "+92 520 $"},
        {"Seuil proba": "50 % (optimal $)", "Règle (< ratio)": "60.4 %", "Pertes évitées": "121 086 $", "Gains touchés": "27 623 $", "Gain net (blocage)": "+93 463 $"},
        {"Seuil proba": "60 %", "Règle (< ratio)": "57.9 %", "Pertes évitées": "95 901 $", "Gains touchés": "6 814 $", "Gain net (blocage)": "+89 086 $"},
        {"Seuil proba": "70 %", "Règle (< ratio)": "55.1 %", "Pertes évitées": "87 923 $", "Gains touchés": "2 545 $", "Gain net (blocage)": "+85 378 $"},
    ])
    st.dataframe(df_biz, hide_index=True)

    eda_path = os.path.join(BASE_DIR, "dashboard_eda.png")
    mod_path = os.path.join(BASE_DIR, "dashboard_modele.png")
    if os.path.exists(eda_path):
        st.subheader("Exploration des données (EDA)")
        st.image(eda_path, caption="Exploration des 200 000 commandes — Remise × Mode de livraison")
    if os.path.exists(mod_path):
        st.subheader("Évaluation visuelle du modèle")
        st.image(mod_path, caption="Progression V1 → V2, matrice de confusion, courbe ROC et règle métier")

st.divider()
st.caption("Développé avec Python, Scikit-learn et Streamlit.")
