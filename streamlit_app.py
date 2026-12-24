import json
from pathlib import Path
import numpy as np
import pandas as pd
import streamlit as st
import tensorflow as tf

BASE = Path(__file__).resolve().parent
DATA = BASE / "data"

st.set_page_config(
    page_title="Finance AI — Groupe 11",
    page_icon="💰",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
        .block-container {
            padding-top: 1.5rem;
            padding-bottom: 2.5rem;
            max-width: 1180px;
        }
        .hero-card {
            background: radial-gradient(circle at top left, rgba(139, 92, 246, 0.18), rgba(15, 23, 42, 0.88) 65%);
            border: 1px solid rgba(167, 139, 250, 0.25);
            border-radius: 18px;
            padding: 1.25rem 1.5rem;
            margin-bottom: 1.1rem;
        }
        .hero-badge {
            display: inline-block;
            font-size: 0.78rem;
            font-weight: 600;
            letter-spacing: 0.04em;
            color: #c4b5fd;
            background: rgba(139, 92, 246, 0.16);
            border: 1px solid rgba(167, 139, 250, 0.3);
            padding: 0.2rem 0.65rem;
            border-radius: 999px;
            margin-bottom: 0.5rem;
        }
        .hero-title {
            font-size: 1.65rem;
            font-weight: 700;
            margin: 0 0 0.25rem 0;
            color: #f8fafc;
        }
        .hero-sub {
            font-size: 0.92rem;
            color: #cbd5e1;
            margin: 0;
        }
        div[data-testid="stMetric"] {
            background: rgba(30, 41, 59, 0.55);
            border: 1px solid rgba(148, 163, 184, 0.18);
            border-radius: 14px;
            padding: 0.85rem 1rem;
        }
    </style>
    """,
    unsafe_allow_html=True,
)

SUGGESTED_QUESTIONS = [
    # --- 1. Solde, revenus et bilan (20) ---
    "Quel est mon solde net actuel ?",
    "Quel est mon bilan financier global ?",
    "Combien ai-je gagné au total ?",
    "Quel est le total de mes revenus ?",
    "Quel est le total de mes crédits ?",
    "Quel est le total de mes dépenses ?",
    "Quel est le total de mes débits ?",
    "Est-ce que mon solde est positif ou négatif ?",
    "Combien me reste-t-il après mes dépenses ?",
    "Quelle est la différence entre mes revenus et mes dépenses ?",
    "Fais-moi un résumé de mes finances.",
    "Combien d'opérations de crédit ai-je effectuées ?",
    "Combien d'opérations de débit ai-je effectuées ?",
    "Quel est mon niveau d'épargne estimé ?",
    "Ai-je dépensé plus que ce que j'ai gagné ?",
    "Donne-moi une synthèse rapide de mon compte.",
    "Quel est mon ratio dépenses / revenus ?",
    "Quelle est la santé financière de mes comptes ?",
    "Peux-tu me donner mon bilan sur la période sélectionnée ?",
    "Combien de transactions sont incluses dans l'analyse ?",
    # --- 2. Dépenses et catégories (20) ---
    "Quelles sont mes plus grandes dépenses ?",
    "Quel est mon top 5 des catégories de dépenses ?",
    "Quelle catégorie me coûte le plus cher ?",
    "Où va la majorité de mon argent ?",
    "Quelles sont les catégories où je dépense le moins ?",
    "Donne-moi le classement de mes dépenses par catégorie.",
    "Combien ai-je dépensé en alimentation ?",
    "Combien ai-je dépensé en restaurant ?",
    "Combien ai-je dépensé en shopping ?",
    "Combien ai-je dépensé en transport ?",
    "Combien ai-je dépensé en factures et abonnements ?",
    "Quelles sont mes dépenses moyennes ?",
    "Combien je dépense en moyenne par transaction ?",
    "Quels postes représentent les plus gros montants ?",
    "Peux-tu analyser la répartition de mes débits ?",
    "Quelle est la deuxième catégorie la plus coûteuse ?",
    "Quelles catégories concentrent le plus d'opérations ?",
    "Quelle est la part des dépenses variables ?",
    "Affiche un résumé de mes dépenses par catégorie.",
    "Quelles dépenses devrais-je surveiller en priorité ?",
    # --- 3. Budget, écarts et alertes (20) ---
    "Quelles catégories dépassent leur budget ?",
    "Ai-je des alertes budgétaires ?",
    "Quel est mon dépassement total de budget ?",
    "Quelle catégorie a le plus gros dépassement ?",
    "Quelles catégories respectent encore leur budget ?",
    "Suis-je dans les limites de mon budget ?",
    "Compare mes dépenses à mon budget.",
    "Combien reste-t-il sur mon budget global ?",
    "Quelles catégories sont proches de la limite ?",
    "Quels budgets sont à 100% ou plus ?",
    "Quel est le taux d'utilisation de mon budget ?",
    "Y a-t-il des écarts importants entre prévu et réel ?",
    "Liste les catégories en déficit budgétaire.",
    "Quelles catégories ont la plus grande marge restante ?",
    "Mon budget est-il réaliste par rapport à mes dépenses ?",
    "Quelle catégorie dois-je réajuster dans mon budget ?",
    "Combien de catégories sont en dépassement ?",
    "Donne-moi les détails des alertes budget.",
    "Quels postes dépassent le plafond fixé ?",
    "Fais un état des lieux de mes budgets.",
    # --- 4. Classification IA / Modèle BiLSTM (20) ---
    "Classe : coffee shop",
    "Classe : grocery store",
    "Classe : monthly paycheck",
    "Classe : netflix subscription",
    "Classe : uber ride",
    "Classe : amazon purchase",
    "Classe : electricity bill",
    "Classe : gym membership",
    "Classe : restaurant dinner",
    "Classe : gas station",
    "Catégorie de Starbucks",
    "Catégorie de Spotify",
    "Catégorie de Walmart",
    "Catégorie de Apple Store",
    "Catégorie de Shell gas",
    "Prédire la catégorie de pharmacy",
    "Prédire la catégorie de hotel booking",
    "Prédire la catégorie de rent payment",
    "Prédire la catégorie de internet bill",
    "Prédire la catégorie de salary deposit",
    # --- 5. Conseils et aide à l'utilisation (20) ---
    "Donne-moi des conseils pour mieux gérer mon budget.",
    "Comment puis-je économiser davantage ?",
    "Comment réduire mes dépenses mensuelles ?",
    "Quelles astuces pour éviter les dépassements de budget ?",
    "Quelle est ta meilleure recommandation financière ?",
    "Sur quelle catégorie dois-je faire des efforts ?",
    "Comment améliorer mon solde net ?",
    "Quelles habitudes adopter pour dépenser moins ?",
    "Donne-moi 3 conseils pratiques pour mes finances.",
    "Comment optimiser mes dépenses récurrentes ?",
    "Comment équilibrer mes revenus et mes dépenses ?",
    "Quelle méthode pour suivre mon budget efficacement ?",
    "Comment puis-je vous utiliser ?",
    "Quelles sont les questions à vous poser ?",
    "Comment fonctionne cet assistant ?",
    "Que sais-tu faire exactement ?",
    "Peux-tu m'aider à analyser mes transactions ?",
    "Comment filtrer mes données par compte ?",
    "Comment tester le modèle de prédiction IA ?",
    "Comment réinitialiser la conversation ?",
]


@st.cache_resource
def load_assets():
    model = tf.keras.models.load_model(BASE / "finance_lstm.keras")
    preprocessor = tf.keras.models.load_model(BASE / "text_preprocessor.keras")
    labels = json.loads((BASE / "labels.json").read_text(encoding="utf-8"))
    return model, preprocessor, labels


@st.cache_data
def load_data():
    tx = pd.read_csv(DATA / "personal_transactions.csv")
    budgets = pd.read_csv(DATA / "Budget.csv")

    if "Date" in tx.columns:
        tx["Date"] = pd.to_datetime(tx["Date"], errors="coerce")
    else:
        tx["Date"] = pd.NaT

    if "Transaction Type" in tx.columns:
        tx["Transaction Type"] = tx["Transaction Type"].astype(str).str.strip().str.lower()
    else:
        tx["Transaction Type"] = "debit"

    if "Category" not in tx.columns:
        tx["Category"] = "Uncategorized"
    else:
        tx["Category"] = tx["Category"].fillna("Uncategorized").astype(str)

    if "Account Name" not in tx.columns:
        tx["Account Name"] = "Default"
    else:
        tx["Account Name"] = tx["Account Name"].fillna("Default").astype(str)

    if "Description" not in tx.columns:
        tx["Description"] = ""
    else:
        tx["Description"] = tx["Description"].fillna("").astype(str)

    tx["Amount"] = pd.to_numeric(tx.get("Amount", 0.0), errors="coerce").fillna(0.0)

    if "Category" not in budgets.columns:
        budgets["Category"] = []
    budgets["Category"] = budgets["Category"].astype(str)
    budgets["Budget"] = pd.to_numeric(budgets.get("Budget", 0.0), errors="coerce").fillna(0.0)
    return tx, budgets


def compute_budget_table(tx_df: pd.DataFrame, budgets_df: pd.DataFrame) -> pd.DataFrame:
    debits = tx_df[tx_df["Transaction Type"] == "debit"]
    spent = debits.groupby("Category")["Amount"].sum()
    comp = budgets_df.copy()
    comp["Spent"] = comp["Category"].map(spent).fillna(0.0)
    comp["Remaining"] = comp["Budget"] - comp["Spent"]
    comp["Usage_%"] = np.where(
        comp["Budget"] > 0,
        (comp["Spent"] / comp["Budget"]) * 100.0,
        0.0,
    )
    return comp


def _classify_text(text_to_classify: str, model, preprocessor, labels) -> str:
    if not text_to_classify.strip():
        return "Veuillez préciser une description de transaction à classer."
    if model is None or preprocessor is None or not labels:
        return "Le modèle de classification IA n'est pas chargé."
    seq = preprocessor(tf.constant([text_to_classify.strip().lower()]))
    probs = model.predict(seq, verbose=0)[0]
    top3 = np.argsort(probs)[::-1][:3]
    best_i = int(top3[0])
    autres = ", ".join([f"`{labels[int(i)]}` ({float(probs[int(i)]) * 100:.1f}%)" for i in top3[1:]])
    return (
        f"**Classification IA** pour *« {text_to_classify.strip()} »* :\n\n"
        f"- **Catégorie prédite :** `{labels[best_i]}`\n"
        f"- **Confiance :** `{float(probs[best_i]) * 100:.1f}%`\n"
        f"- **Autres pistes :** {autres}"
    )


def _sum_matching_categories(debits_df: pd.DataFrame, keywords: list[str], label_fr: str) -> str:
    if debits_df.empty:
        return f"Aucune dépense (`debit`) disponible pour **{label_fr}**."
    mask = debits_df["Category"].str.lower().apply(lambda c: any(k in c for k in keywords))
    sub = debits_df[mask]
    if sub.empty:
        return f"Aucune dépense enregistrée dans la catégorie **{label_fr}** sur la sélection actuelle."
    total = float(sub["Amount"].sum())
    nb = int(len(sub))
    cats = ", ".join(sorted(sub["Category"].unique()))
    return (
        f"**Dépenses — {label_fr}**\n\n"
        f"- **Catégories concernées :** {cats}\n"
        f"- **Montant total :** `{total:,.2f}`\n"
        f"- **Nombre d'opérations :** `{nb:,}`"
    )


def answer_chatbot(
    question: str,
    tx_df: pd.DataFrame,
    budgets_df: pd.DataFrame,
    model=None,
    preprocessor=None,
    labels=None,
) -> str:
    q = question.lower().strip()
    debits = tx_df[tx_df["Transaction Type"] == "debit"]
    credits = tx_df[tx_df["Transaction Type"] == "credit"]

    total_spent = float(debits["Amount"].sum())
    total_income = float(credits["Amount"].sum())
    balance = total_income - total_spent
    nb_total = int(len(tx_df))
    nb_debits = int(len(debits))
    nb_credits = int(len(credits))

    spent_by_cat = debits.groupby("Category")["Amount"].sum().sort_values(ascending=False)
    count_by_cat = debits.groupby("Category")["Amount"].count().sort_values(ascending=False)
    comp = compute_budget_table(tx_df, budgets_df)
    over_budget = comp[comp["Remaining"] < 0].sort_values("Remaining")
    within_budget = comp[comp["Remaining"] >= 0].sort_values("Remaining", ascending=False)

    if any(w in q for w in ["bonjour", "salut", "bonsoir", "hello", "coucou", "hey"]):
        return (
            f"Bonjour ! Nous avons actuellement **{nb_total:,} transactions** analysées sur la période filtrée.\n\n"
            "Vous pouvez me demander :\n"
            "- votre **solde**, **revenus**, **épargne** ou **ratio dépenses/revenus**\n"
            "- vos **principales dépenses**, **moyennes** ou **catégories**\n"
            "- les **alertes / dépassements de budget** ou **marges restantes**\n"
            "- des **conseils budgétaires** ou classer une transaction (ex. *« classe : coffee shop »*)"
        )

    if any(
        k in q
        for k in [
            "conseil",
            "astuce",
            "économis",
            "economis",
            "réduire",
            "reduire",
            "recommandation",
            "effort",
            "améliorer",
            "ameliorer",
            "habitude",
            "optimiser",
            "équilibrer",
            "equilibrer",
            "méthode",
            "methode",
        ]
    ):
        conseils = [
            "Fixez un plafond hebdomadaire sur les catégories variables et suivez-les chaque semaine.",
            "Comparez régulièrement le montant dépensé au budget prévu pour ajuster vos priorités avant la fin du mois.",
            "Vérifiez vos abonnements et dépenses récurrentes afin d'éliminer les charges peu utilisées.",
        ]
        if not over_budget.empty:
            pire = over_budget.iloc[0]["Category"]
            conseils.insert(0, f"Agissez en priorité sur **{pire}**, qui affiche le dépassement budgétaire le plus élevé.")
        return "**Conseils pratiques de gestion financière**\n\n" + "\n".join([f"- {c}" for c in conseils])

    if any(
        w in q
        for w in [
            "utiliser",
            "aide",
            "help",
            "fonctionne",
            "capacit",
            "quoi faire",
            "peux-tu",
            "peux tu",
            "question",
            "demander",
            "exemple",
            "suggestion",
            "poser",
            "donne moi",
            "donne-moi",
            "réinitialiser",
            "reinitialiser",
            "supprimer",
            "filtrer",
            "tester",
            "comment puis-je vous",
            "comment puis-je me",
        ]
    ):
        return (
            "**Voici comment utiliser l'assistant et les types de questions gérées :**\n\n"
            "- **Bilan, solde & ratios :** *« Quel est mon solde net ? »*, *« Combien ai-je gagné ? »*, *« Quel est mon ratio dépenses / revenus ? »*, *« Combien d'opérations de crédit / débit ? »*\n"
            "- **Dépenses & catégories :** *« Top 5 dépenses »*, *« Combien ai-je dépensé en alimentation / restaurant / shopping / transport ? »*, *« Combien je dépense en moyenne par transaction ? »*\n"
            "- **Budget & écarts :** *« Quelles catégories dépassent leur budget ? »*, *« Quelles catégories respectent encore leur budget ? »*, *« Combien reste-t-il sur mon budget global ? »*\n"
            "- **Classification IA :** *« Classe : coffee shop »*, *« Catégorie de Starbucks »*, *« Prédire la catégorie de pharmacy »*\n"
            "- **Conseils :** *« Donne-moi des conseils pour mieux gérer mon budget »*\n\n"
            "Astuce : ajoutez ou supprimez vos transactions ajoutées, ajustez vos budgets et réinitialisez vos modifications depuis la barre latérale."
        )

    prefixes = [
        "classe :",
        "classe:",
        "catégorie de ",
        "categorie de ",
        "prédire la catégorie de ",
        "predire la categorie de ",
        "prédire ",
        "predire ",
    ]
    for prefix in prefixes:
        if prefix in q:
            return _classify_text(q.split(prefix, 1)[1], model, preprocessor, labels)

    known_merchants = [
        "starbucks",
        "spotify",
        "walmart",
        "apple store",
        "shell",
        "netflix",
        "uber",
        "amazon",
        "coffee shop",
        "grocery store",
        "paycheck",
        "pharmacy",
        "hotel",
        "rent",
        "internet",
        "salary",
    ]
    if any(m in q for m in known_merchants) and any(w in q for w in ["catégorie", "categorie", "classe", "prédire", "predire"]):
        return _classify_text(question, model, preprocessor, labels)

    if any(
        k in q
        for k in [
            "combien d'opérations",
            "combien d operations",
            "combien de transactions",
            "opérations de crédit",
            "operations de credit",
            "opérations de débit",
            "operations de debit",
            "incluses dans l'analyse",
            "incluses dans lanalyse",
        ]
    ):
        return (
            f"**Nombre d'opérations analysées**\n\n"
            f"- **Total des transactions :** `{nb_total:,}`\n"
            f"- **Opérations de crédit (`credit`) :** `{nb_credits:,}`\n"
            f"- **Opérations de débit (`debit`) :** `{nb_debits:,}`"
        )

    if any(
        k in q
        for k in [
            "ratio",
            "épargne",
            "epargne",
            "dépensé plus",
            "depense plus",
            "plus que ce que j'ai gagné",
            "plus que ce que jai gagne",
        ]
    ):
        ratio = (total_spent / total_income * 100.0) if total_income > 0 else 0.0
        plus_depense = "Oui, les dépenses dépassent les revenus." if total_spent > total_income else "Non, les revenus couvrent les dépenses."
        return (
            f"**Ratio dépenses / revenus & épargne estimée**\n\n"
            f"- **Revenus (`credit`) :** `{total_income:,.2f}`\n"
            f"- **Dépenses (`debit`) :** `{total_spent:,.2f}`\n"
            f"- **Solde / épargne nette estimée :** `{balance:,.2f}`\n"
            f"- **Ratio dépenses / revenus :** `{ratio:.1f}%`\n"
            f"- **Verdict :** {plus_depense}"
        )

    if any(
        k in q
        for k in [
            "solde",
            "bilan",
            "résumé",
            "resume",
            "synthèse",
            "synthese",
            "santé financière",
            "sante financiere",
            "revenu",
            "crédit",
            "credit",
            "reste",
            "différence",
            "difference",
            "gagné",
            "gagne",
            "positif ou négatif",
            "positif ou negatif",
            "période sélectionnée",
            "periode selectionnee",
        ]
    ):
        statut = (
            "Le solde est **positif** sur la sélection actuelle."
            if balance >= 0
            else "Attention : les dépenses dépassent les revenus sur la sélection actuelle."
        )
        return (
            f"**Bilan financier ({nb_total:,} opérations)**\n\n"
            f"- **Revenus (`credit`) :** `{total_income:,.2f}`\n"
            f"- **Dépenses (`debit`) :** `{total_spent:,.2f}`\n"
            f"- **Différence / Solde net :** `{balance:,.2f}`\n\n"
            f"{statut}"
        )

    if any(w in q for w in ["alimentation", "grocer", "course", "nourriture"]):
        return _sum_matching_categories(debits, ["grocer", "food", "aliment"], "Alimentation / Courses")
    if any(w in q for w in ["restaurant", "resto", "dîner", "diner", "repas", "fast food", "coffee"]):
        return _sum_matching_categories(debits, ["restaurant", "fast food", "coffee", "bar"], "Restaurants & Cafés")
    if any(w in q for w in ["shopping", "achat", "magasin", "vêtement", "vetement"]):
        return _sum_matching_categories(debits, ["shop", "electronic", "clothing", "home"], "Shopping")
    if any(w in q for w in ["transport", "essence", "carburant", "voiture", "gas", "fuel", "auto"]):
        return _sum_matching_categories(debits, ["gas", "fuel", "auto", "transport", "travel"], "Transport & Carburant")
    if any(w in q for w in ["facture", "abonnement", "électricité", "electricite", "internet", "téléphone", "telephone", "utilit", "tv", "music", "movie"]):
        return _sum_matching_categories(debits, ["utilit", "internet", "phone", "television", "music", "movie", "bill"], "Factures & Abonnements")

    if any(k in q for k in ["moyenne", "moyennes", "en moyenne"]):
        moy_debit = float(debits["Amount"].mean()) if nb_debits > 0 else 0.0
        moy_global = float(tx_df["Amount"].mean()) if nb_total > 0 else 0.0
        return (
            f"**Dépenses moyennes**\n\n"
            f"- **Moyenne par opération de débit (`debit`) :** `{moy_debit:,.2f}` (sur `{nb_debits:,}` opérations)\n"
            f"- **Moyenne globale toutes opérations :** `{moy_global:,.2f}` (sur `{nb_total:,}` opérations)"
        )

    if any(k in q for k in ["concentrent le plus d'opérations", "concentrent le plus d operations", "plus d'opérations", "plus d operations"]):
        if count_by_cat.empty:
            return "Aucune opération de débit disponible."
        lignes = "\n".join([f"- **{cat}** : `{int(cnt):,}` opérations" for cat, cnt in count_by_cat.head(5).items()])
        return f"**Catégories avec le plus d'opérations (`debit`)**\n\n{lignes}"

    if any(k in q for k in ["dépense le moins", "depense le moins", "plus faibles", "moins coûteuses", "moins couteuses"]):
        if spent_by_cat.empty:
            return "Aucune dépense (`debit`) disponible."
        lignes = "\n".join([f"- **{cat}** : `{val:,.2f}`" for cat, val in spent_by_cat.tail(5).iloc[::-1].items()])
        return f"**Catégories où les dépenses sont les plus faibles**\n\n{lignes}"

    if "deuxième catégorie" in q or "deuxieme categorie" in q:
        if len(spent_by_cat) < 2:
            return "Pas assez de catégories pour identifier la deuxième."
        cat2, val2 = spent_by_cat.index[1], float(spent_by_cat.iloc[1])
        return f"**Deuxième catégorie la plus coûteuse :** **{cat2}** avec `{val2:,.2f}`."

    if any(
        k in q
        for k in [
            "dépense",
            "depense",
            "catégorie",
            "categorie",
            "top",
            "plus",
            "coûte",
            "coute",
            "débit",
            "debit",
            "majorité",
            "majorite",
            "classement",
            "répartition",
            "repartition",
            "postes",
            "variables",
            "surveiller",
        ]
    ):
        if spent_by_cat.empty:
            return "Aucune dépense (`debit`) trouvée avec les filtres actifs."
        lignes = "\n".join([f"- **{cat}** : `{val:,.2f}`" for cat, val in spent_by_cat.head(5).items()])
        return f"**Top 5 des catégories de dépenses**\n\n{lignes}"

    if any(
        k in q
        for k in [
            "budget",
            "dépasse",
            "depasse",
            "alerte",
            "limite",
            "écart",
            "ecart",
            "respectent",
            "limites",
            "marge",
            "réajuster",
            "reajuster",
            "plafond",
            "déficit",
            "deficit",
            "100%",
            "réaliste",
            "realiste",
        ]
    ):
        total_budget = float(budgets_df["Budget"].sum())
        budget_spent_mapped = float(comp["Spent"].sum())
        budget_remaining_total = total_budget - budget_spent_mapped
        taux_global = (budget_spent_mapped / total_budget * 100.0) if total_budget > 0 else 0.0

        if any(w in q for w in ["respectent", "marge", "dans les limites"]):
            if within_budget.empty:
                return "Aucune catégorie n'a de marge positive sur le budget configuré."
            lignes = "\n".join(
                [
                    f"- **{r['Category']}** : `{r['Spent']:,.2f}` / `{r['Budget']:,.2f}` (reste : `+{r['Remaining']:,.2f}`)"
                    for _, r in within_budget.head(6).iterrows()
                ]
            )
            return f"**Catégories respectant encore leur budget**\n\n{lignes}"

        if over_budget.empty:
            return (
                f"**État des budgets**\n\n"
                f"- **Budget total configuré :** `{total_budget:,.2f}`\n"
                f"- **Dépensé sur catégories budgétées :** `{budget_spent_mapped:,.2f}` (`{taux_global:.1f}%`)\n"
                f"- **Reste global estimé :** `{budget_remaining_total:,.2f}`\n"
                "- Aucune catégorie ne dépasse son budget sur les données filtrées."
            )

        lignes = "\n".join(
            [
                f"- **{r['Category']}** : `{r['Spent']:,.2f}` / `{r['Budget']:,.2f}` "
                f"(écart : `-{abs(r['Remaining']):,.2f}`, usage : `{r['Usage_%']:.1f}%`)"
                for _, r in over_budget.head(6).iterrows()
            ]
        )
        depassement_total = float(over_budget["Remaining"].abs().sum())
        return (
            f"**Suivi budgétaire & alertes ({len(over_budget)} catégorie(s) en dépassement)**\n\n"
            f"- **Budget total configuré :** `{total_budget:,.2f}`\n"
            f"- **Dépensé sur catégories budgétées :** `{budget_spent_mapped:,.2f}` (`{taux_global:.1f}%`)\n"
            f"- **Reste global estimé :** `{budget_remaining_total:,.2f}`\n"
            f"- **Cumul des dépassements :** `{depassement_total:,.2f}`\n\n"
            f"**Catégories en dépassement :**\n{lignes}"
        )

    return (
        f"Je n'ai pas reconnu de requête financière précise dans *« {question} »*.\n\n"
        "Essayez par exemple :\n"
        "- *« Quel est mon solde net actuel ? »*\n"
        "- *« Quel est mon top 5 des catégories de dépenses ? »*\n"
        "- *« Quelles catégories dépassent leur budget ? »*\n"
        "- *« Classe : coffee shop »*"
    )


try:
    model, preprocessor, labels = load_assets()
    raw_tx, budgets = load_data()
except Exception as exc:
    st.error("Erreur lors du chargement des fichiers du modèle ou des données.")
    st.exception(exc)
    st.stop()

if "added_tx" not in st.session_state:
    st.session_state.added_tx = pd.DataFrame(columns=raw_tx.columns)

if "custom_budgets" not in st.session_state:
    st.session_state.custom_budgets = budgets.copy()

if "pred_log" not in st.session_state:
    st.session_state.pred_log = []

if "chat_msgs" not in st.session_state:
    st.session_state.chat_msgs = [
        {
            "role": "assistant",
            "content": "Bonjour ! Je suis prêt à analyser votre solde, vos catégories de dépenses, vos dépassements budgétaires ou à vous proposer des pistes d'optimisation.",
        }
    ]

all_tx = pd.concat([raw_tx, st.session_state.added_tx], ignore_index=True)
active_budgets = st.session_state.custom_budgets

accounts_list = sorted(all_tx["Account Name"].dropna().astype(str).unique().tolist())
cat_options = sorted(
    set(all_tx["Category"].dropna().astype(str).tolist())
    | set(active_budgets["Category"].dropna().astype(str).tolist())
)

with st.sidebar:
    st.markdown("### Finance AI · Groupe 11")
    st.caption("Modèle BiLSTM · Prétraitement NLP · Analyse budgétaire")
    st.divider()

    selected_accounts = st.multiselect(
        "Comptes analysés",
        options=accounts_list,
        default=accounts_list,
    )

    valid_dates = all_tx["Date"].dropna()
    if not valid_dates.empty:
        min_d, max_d = valid_dates.min().date(), valid_dates.max().date()
        selected_range = st.date_input(
            "Intervalle de dates",
            value=(min_d, max_d),
            min_value=min_d,
            max_value=max_d,
        )
    else:
        selected_range = None

    st.divider()
    with st.expander("➕ Ajouter une transaction", expanded=False):
        with st.form("add_tx_form", clear_on_submit=True):
            new_date = st.date_input("Date")
            new_desc = st.text_input("Description", placeholder="Ex. Supermarché, Café...")
            new_type = st.selectbox("Type", ["debit", "credit"])
            new_amount = st.number_input("Montant", min_value=0.01, step=10.0, value=50.0)
            new_cat = st.selectbox("Catégorie", cat_options if cat_options else ["Uncategorized"])
            new_acc = st.selectbox("Compte", accounts_list if accounts_list else ["Checking"])
            submitted = st.form_submit_button("Ajouter", type="primary")

        if submitted:
            if new_desc.strip():
                new_row = pd.DataFrame(
                    [
                        {
                            "Date": pd.to_datetime(new_date),
                            "Description": new_desc.strip(),
                            "Amount": float(new_amount),
                            "Transaction Type": new_type,
                            "Category": new_cat,
                            "Account Name": new_acc,
                        }
                    ]
                )
                st.session_state.added_tx = pd.concat(
                    [st.session_state.added_tx, new_row], ignore_index=True
                )
                st.success("Transaction ajoutée !")
                st.rerun()
            else:
                st.warning("Ajoutez une description.")

        if not st.session_state.added_tx.empty:
            st.markdown("##### Supprimer une transaction ajoutée")
            for idx, row in st.session_state.added_tx.iterrows():
                col_info, col_del = st.columns([4, 1])
                col_info.caption(f"{row['Description']} · {float(row['Amount']):,.2f} ({row['Transaction Type']})")
                if col_del.button("🗑️", key=f"del_added_tx_{idx}", help="Supprimer cette transaction"):
                    st.session_state.added_tx = (
                        st.session_state.added_tx.drop(index=idx).reset_index(drop=True)
                    )
                    st.rerun()

    with st.expander("🎯 Modifier / supprimer un budget", expanded=False):
        if not active_budgets.empty:
            budget_cats = active_budgets["Category"].astype(str).tolist()
            target_cat = st.selectbox("Catégorie à ajuster", budget_cats, key="budget_edit_cat")
            current_val = float(
                active_budgets.loc[active_budgets["Category"] == target_cat, "Budget"].iloc[0]
            )
            new_budget_val = st.number_input(
                "Nouveau budget",
                min_value=0.0,
                step=50.0,
                value=current_val,
                key="budget_edit_val",
            )
            col_save_b, col_del_b = st.columns(2)
            if col_save_b.button("Enregistrer", key="save_budget_btn", type="primary"):
                st.session_state.custom_budgets.loc[
                    st.session_state.custom_budgets["Category"] == target_cat, "Budget"
                ] = float(new_budget_val)
                st.success("Budget mis à jour !")
                st.rerun()
            if col_del_b.button("Supprimer", key="del_budget_btn"):
                st.session_state.custom_budgets = (
                    st.session_state.custom_budgets[
                        st.session_state.custom_budgets["Category"] != target_cat
                    ].reset_index(drop=True)
                )
                st.success("Catégorie retirée du budget !")
                st.rerun()
        else:
            st.info("Aucune catégorie de budget active.")

    if not st.session_state.added_tx.empty or not st.session_state.custom_budgets.equals(budgets):
        if st.button("♻️ Réinitialiser toutes mes modifications"):
            st.session_state.added_tx = pd.DataFrame(columns=raw_tx.columns)
            st.session_state.custom_budgets = budgets.copy()
            st.rerun()

    st.divider()
    st.caption("Les bilans et conseils reposent sur des règles analytiques appliquées aux données.")

filtered_tx = all_tx.copy()
if selected_accounts:
    filtered_tx = filtered_tx[filtered_tx["Account Name"].astype(str).isin(selected_accounts)]
if isinstance(selected_range, tuple) and len(selected_range) == 2:
    d_start, d_end = pd.to_datetime(selected_range[0]), pd.to_datetime(selected_range[1])
    filtered_tx = filtered_tx[
        filtered_tx["Date"].isna() | ((filtered_tx["Date"] >= d_start) & (filtered_tx["Date"] <= d_end))
    ]

st.markdown(
    """
    <div class="hero-card">
        <span class="hero-badge">GROUPE 11 · DEEP LEARNING &amp; STREAMLIT</span>
        <h1 class="hero-title">Assistant Intelligent de Gestion Financière</h1>
        <p class="hero-sub">
            Dialogue interactif, classification de transactions par modèle LSTM/BiLSTM et pilotage budgétaire.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

debits_f = filtered_tx[filtered_tx["Transaction Type"] == "debit"]
credits_f = filtered_tx[filtered_tx["Transaction Type"] == "credit"]
total_credits = float(credits_f["Amount"].sum())
total_debits = float(debits_f["Amount"].sum())
net_solde = total_credits - total_debits
budget_df = compute_budget_table(filtered_tx, active_budgets)
over_cnt = int((budget_df["Remaining"] < 0).sum())

m1, m2, m3, m4 = st.columns(4)
m1.metric("Revenus (credit)", f"{total_credits:,.2f}")
m2.metric("Dépenses (debit)", f"{total_debits:,.2f}")
m3.metric("Solde net", f"{net_solde:,.2f}", delta=f"{net_solde:,.2f}")
m4.metric("Dépassements budget", f"{over_cnt}")

st.write("")

tab_chat, tab_pred, tab_summary, tab_budget = st.tabs(
    [
        "💬 Assistant Chat",
        "⚡ Prédiction BiLSTM",
        "📊 Transactions",
        "🎯 Budget",
    ]
)

with tab_chat:
    top_bar_l, top_bar_m, top_bar_r = st.columns([4, 1, 1])
    with top_bar_l:
        st.markdown("#### Conversation avec l'assistant financier")
    with top_bar_m:
        if st.button("🗑️ Effacer chat"):
            st.session_state.chat_msgs = []
            st.session_state["last_handled_q"] = None
            st.rerun()
    with top_bar_r:
        if st.button("Nouveau fil"):
            st.session_state.chat_msgs = [
                {
                    "role": "assistant",
                    "content": "Nouvelle conversation prête. Posez une question sur votre solde, vos dépenses ou votre budget.",
                }
            ]
            st.session_state["last_handled_q"] = None
            st.rerun()

    quick_prompts = [
        "Quel est mon solde net actuel ?",
        "Quel est mon top 5 des catégories de dépenses ?",
        "Quelles catégories dépassent leur budget ?",
        "Donne-moi des conseils pour mieux gérer mon budget.",
    ]
    if hasattr(st, "pills"):
        pill_choice = st.pills(
            "Suggestions rapides",
            options=quick_prompts,
            selection_mode="single",
            key="quick_pill_prompt",
        )
    else:
        pill_choice = None

    with st.expander("💡 Voir 100 questions possibles à poser"):
        st.write("Copiez l'une de ces questions dans la barre de chat :")
        for i, item in enumerate(SUGGESTED_QUESTIONS, start=1):
            st.markdown(f"{i}. {item}")

    chat_box = st.container(border=True, height=390)
    with chat_box:
        if not st.session_state.chat_msgs:
            st.info("Conversation effacée. Posez une nouvelle question ci-dessous.")
        for idx_m, m in enumerate(st.session_state.chat_msgs):
            avatar = "🤖" if m["role"] == "assistant" else "🧑"
            c_msg, c_del_msg = st.columns([11, 1])
            with c_msg:
                with st.chat_message(m["role"], avatar=avatar):
                    st.markdown(m["content"])
            with c_del_msg:
                if st.button("✖", key=f"del_msg_{idx_m}", help="Supprimer ce message"):
                    st.session_state.chat_msgs.pop(idx_m)
                    st.rerun()

    typed_q = st.chat_input("Demandez votre solde, vos top dépenses, les alertes budget ou des conseils...")
    active_q = typed_q or pill_choice

    if active_q and active_q != st.session_state.get("last_handled_q"):
        st.session_state["last_handled_q"] = active_q
        st.session_state.chat_msgs.append({"role": "user", "content": active_q})
        reply_txt = answer_chatbot(active_q, filtered_tx, active_budgets, model, preprocessor, labels)
        st.session_state.chat_msgs.append({"role": "assistant", "content": reply_txt})
        st.rerun()

with tab_pred:
    st.markdown("#### Classification automatique d'une transaction")
    st.caption("Saisissez une description ou choisissez un exemple pour estimer la catégorie via le modèle entraîné.")

    if "tx_desc_field" not in st.session_state:
        st.session_state["tx_desc_field"] = ""

    sample_options = ["Coffee shop", "Grocery store", "Monthly paycheck", "Netflix subscription"]
    if hasattr(st, "pills"):
        sample_choice = st.pills(
            "Exemples prêts à tester",
            options=sample_options,
            selection_mode="single",
            key="sample_tx_pill",
        )
        if sample_choice and sample_choice != st.session_state.get("last_sample_applied"):
            st.session_state["last_sample_applied"] = sample_choice
            st.session_state["tx_desc_field"] = sample_choice

    with st.container(border=True):
        desc_val = st.text_input(
            "Description",
            key="tx_desc_field",
            placeholder="Ex. Coffee shop, Grocery store, Paycheck...",
        )
        col_t, col_a = st.columns(2)
        tx_type = col_t.selectbox("Type de transaction", ["debit", "credit"])
        tx_acc = col_a.selectbox("Compte", accounts_list if accounts_list else ["Checking"])

        run_pred = st.button("Analyser la transaction", type="primary")

    if run_pred:
        if not desc_val.strip():
            st.warning("Ajoutez une description avant de lancer la prédiction.")
        else:
            with st.status("Inférence du modèle en cours...", expanded=False) as status_box:
                model_str = f"{desc_val.strip()} {tx_type} {tx_acc}".lower()
                seq = preprocessor(tf.constant([model_str]))
                probs = model.predict(seq, verbose=0)[0]
                top3_idx = np.argsort(probs)[::-1][:3]
                status_box.update(label="Prédiction terminée", state="complete")

            best_i = int(top3_idx[0])
            best_cat = labels[best_i]
            best_pct = float(probs[best_i]) * 100.0

            with st.container(border=True):
                res_l, res_r = st.columns([2, 1])
                res_l.markdown(f"### Catégorie prédite : `{best_cat}`")
                res_l.caption("Estimation statistique produite par le modèle — à vérifier selon le contexte réel.")
                res_r.metric("Confiance", f"{best_pct:.1f}%")

                top3_df = pd.DataFrame(
                    {
                        "Catégorie": [labels[int(i)] for i in top3_idx],
                        "Probabilité (%)": [round(float(probs[int(i)]) * 100.0, 1) for i in top3_idx],
                    }
                )
                st.dataframe(top3_df, hide_index=True)

            st.session_state.pred_log.insert(
                0,
                {
                    "Description": desc_val.strip(),
                    "Type": tx_type,
                    "Compte": tx_acc,
                    "Catégorie": best_cat,
                    "Confiance (%)": round(best_pct, 1),
                },
            )

    if st.session_state.pred_log:
        hdr_p_l, hdr_p_r = st.columns([4, 1])
        hdr_p_l.markdown("##### Prédictions récentes")
        if hdr_p_r.button("🗑️ Vider l'historique"):
            st.session_state.pred_log = []
            st.rerun()
        st.dataframe(pd.DataFrame(st.session_state.pred_log), hide_index=True)

with tab_summary:
    st.markdown("#### Vue analytique des transactions")
    if hasattr(st, "segmented_control"):
        tx_kind = st.segmented_control(
            "Type d'opération",
            options=["debit", "credit"],
            default="debit",
        ) or "debit"
    else:
        tx_kind = st.selectbox("Type d'opération", options=["debit", "credit"], index=0)

    subset = filtered_tx[filtered_tx["Transaction Type"] == tx_kind].copy()
    s1, s2, s3 = st.columns(3)
    s1.metric("Opérations", f"{len(subset):,}")
    s2.metric("Volume total", f"{subset['Amount'].sum():,.2f}")
    s3.metric("Moyenne / opération", f"{subset['Amount'].mean():,.2f}" if len(subset) > 0 else "0.00")

    if not subset.empty:
        with st.container(border=True):
            st.markdown("##### Répartition par catégorie")
            st.bar_chart(subset.groupby("Category")["Amount"].sum().sort_values(ascending=False), height=280)
        st.dataframe(subset.sort_values("Date", ascending=False), height=320)
    else:
        st.info("Aucune opération à afficher pour ce filtre.")

with tab_budget:
    st.markdown("#### Suivi budgétaire par catégorie")
    with st.container(border=True):
        st.dataframe(
            budget_df.style.format(
                {
                    "Budget": "{:,.2f}",
                    "Spent": "{:,.2f}",
                    "Remaining": "{:,.2f}",
                    "Usage_%": "{:.1f}%",
                }
            ),
            height=290,
        )

    st.markdown("##### Jauges de consommation budgétaire")
    with st.container(border=True):
        for _, r in budget_df.iterrows():
            pct = max(0.0, float(r["Usage_%"]))
            ratio = min(1.0, max(0.0, pct / 100.0))
            c_txt, c_bar = st.columns([2.2, 1.8])
            c_txt.write(f"**{r['Category']}** · `{r['Spent']:,.2f}` / `{r['Budget']:,.2f}` (`{pct:.1f}%`)")
            c_bar.progress(ratio)
            if r["Remaining"] < 0:
                st.caption(f"Dépassement de `{abs(r['Remaining']):,.2f}` sur **{r['Category']}**.")

    st.caption(
        "Remarque : l'unité monétaire n'est pas spécifiée dans les fichiers CSV fournis ; "
        "vérifiez la source du dataset avant d'indiquer une devise précise dans vos livrables."
    )