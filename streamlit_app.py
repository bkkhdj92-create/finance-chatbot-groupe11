import base64
import json
import re
import unicodedata
from pathlib import Path
import numpy as np
import pandas as pd
import streamlit as st
import tensorflow as tf

# Compatible avec les anciennes et les nouvelles versions de Streamlit
ST_VERSION = tuple(int(x) for x in st.__version__.split(".")[:2])
STRETCH = {"width": "stretch"} if ST_VERSION >= (1, 50) else {"use_container_width": True}

BASE = Path(__file__).resolve().parent
DATA = BASE / "data"

st.set_page_config(
    page_title="Finance AI — Groupe 11",
    page_icon="💰",
    layout="wide",
    initial_sidebar_state="expanded",
)

LOGO_SVG = """<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 64 64">
<rect width="64" height="64" rx="16" fill="#0f4c4a"/>
<rect x="13" y="36" width="9" height="15" rx="2" fill="#7fd1c1"/>
<rect x="28" y="28" width="9" height="23" rx="2" fill="#b7e4d8"/>
<rect x="43" y="18" width="9" height="33" rx="2" fill="#f2b84b"/>
<path d="M13 27L30 16l8 5 13-11" fill="none" stroke="#fff" stroke-width="3.5" stroke-linecap="round" stroke-linejoin="round"/>
</svg>"""
LOGO_URI = "data:image/svg+xml;base64," + base64.b64encode(LOGO_SVG.encode()).decode()

st.markdown(
    """
    <style>
        .block-container {
            padding-top: 1.5rem;
            padding-bottom: 2.5rem;
            max-width: 1180px;
        }
        .hero-card {
            display: flex; align-items: center; gap: 1.2rem; flex-wrap: wrap;
            background: linear-gradient(115deg, #0b3533, #13635c);
            border-bottom: 4px solid #f2b84b;
            border-radius: 20px; padding: 1.4rem 1.6rem; margin-bottom: 1.1rem;
        }
        .hero-card img { width: 72px; height: 72px; }
        .hero-title { font-size: 1.7rem; font-weight: 700; margin: 0; padding: 0; color: #fff; }
        .hero-sub { font-size: 0.95rem; color: #d5f0ea; margin: 0.25rem 0 0 0; }
        .brand { display: flex; align-items: center; gap: 0.7rem; font-weight: 700; font-size: 1.1rem; }
        .brand img { width: 44px; height: 44px; }
        div[data-testid="stMetric"] {
            background: rgba(19, 99, 92, 0.08);
            border: 1px solid rgba(19, 99, 92, 0.3);
            border-left: 5px solid #f2b84b;
            border-radius: 14px; padding: 0.85rem 1rem;
        }
        div[data-testid="stChatMessage"] { border-radius: 14px; }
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

    tx["Amount"] = pd.to_numeric(tx.get("Amount", 0.0), errors="coerce").fillna(0.0)

    if "Category" not in budgets.columns:
        budgets["Category"] = pd.Series(dtype=str)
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


def normalize(text: str) -> str:
    text = unicodedata.normalize("NFKD", text.lower().replace("’", "'"))
    return "".join(c for c in text if not unicodedata.combining(c)).strip()


# Mots français -> catégories du fichier (ignorées si absentes des données)
SYNONYMS = {
    "alimentation": ["Groceries"], "courses": ["Groceries"],
    "restaurant": ["Restaurants", "Fast Food"], "cafe": ["Coffee Shops"],
    "transport": ["Gas & Fuel", "Auto Insurance"], "carburant": ["Gas & Fuel"],
    "factures": ["Utilities", "Internet", "Mobile Phone"], "abonnement": ["Television", "Music"],
    "loyer": ["Mortgage & Rent"], "coiffeur": ["Haircut"], "divertissement": ["Entertainment", "Movies & DVDs"],
}

QUESTION_TEMPLATES = [
    "Combien ai-je dépensé en {} ?", "Quel est le budget de {} ?", "Combien me reste-t-il pour {} ?",
    "Ai-je dépassé le budget {} ?", "Quelle est ma dépense moyenne en {} ?",
    "Combien d'opérations en {} ?", "Fais le point sur {}.", "Quelle part représente {} ?",
]


def extra_questions(tx_df: pd.DataFrame) -> list:
    """100 questions construites à partir des vraies catégories du fichier."""
    debits = tx_df[tx_df["Transaction Type"] == "debit"]
    cats = debits["Category"].value_counts().index.tolist()
    return [t.format(c) for t in QUESTION_TEMPLATES for c in cats][:100]


def find_categories(q: str, known: list) -> list:
    found = [c for c in known if re.search(rf"(?<!\w){re.escape(normalize(c))}(?!\w)", q)]
    if found:
        return [max(found, key=len)]
    for word, cats in SYNONYMS.items():
        if re.search(rf"\b{word}s?\b", q):
            return [c for c in cats if c in known]
    return []


def answer_chatbot(question, tx_df, budgets_df, model=None, preprocessor=None, labels=None) -> str:
    q = normalize(question)

    def has(*words):
        return any(w in q for w in words)

    debits = tx_df[tx_df["Transaction Type"] == "debit"]
    credits = tx_df[tx_df["Transaction Type"] == "credit"]
    total_spent = float(debits["Amount"].sum())
    total_income = float(credits["Amount"].sum())
    balance = total_income - total_spent
    by_cat = debits.groupby("Category")["Amount"].sum().sort_values(ascending=False)
    comp = compute_budget_table(tx_df, budgets_df)
    over = comp[comp["Remaining"] < 0].sort_values("Remaining")

    def lines(series):
        return "\n".join(f"- **{cat}** : `{val:,.2f}`" for cat, val in series.items())

    def budget_lines(df):
        return "\n".join(
            f"- **{r['Category']}** : `{r['Spent']:,.2f}` / `{r['Budget']:,.2f}` (reste `{r['Remaining']:,.2f}`)"
            for _, r in df.iterrows()
        )

    # Classification IA
    m = re.match(r"^(?:classe\s*:|categorie de |predire (?:la categorie de )?)\s*(.+)", q)
    if m:
        if model is None or preprocessor is None or not labels:
            return "Le modèle de classification n'est pas disponible."
        text = m.group(1).strip(" ?.!")
        probs = model.predict(preprocessor(tf.constant([text])), verbose=0)[0]
        i = int(np.argmax(probs))
        return (f"**Classification IA** pour *« {text} »* :\n\n- **Catégorie estimée :** `{labels[i]}`\n"
                f"- **Confiance :** `{float(probs[i]) * 100:.1f}%`")

    if re.match(r"^(bonjour|salut|bonsoir|hello|coucou|hey)\b", q) and len(q.split()) <= 4:
        return f"Bonjour ! **{len(tx_df):,} transactions** sont analysées. Demandez-moi votre solde, vos dépenses ou vos alertes budget."
    if re.match(r"^merci\b", q):
        return "Avec plaisir ! Avez-vous une autre question sur vos finances ?"

    # Aide à l'utilisation
    if has("reinitialiser"):
        return "Cliquez sur **Nouveau fil** au-dessus de la conversation."
    if has("filtrer"):
        return "Utilisez **Comptes analysés** et **Intervalle de dates** dans la barre latérale."
    if has("tester le modele"):
        return "Ouvrez l'onglet **Prédiction BiLSTM**, ou écrivez *« Classe : coffee shop »*."
    if has("utiliser", "fonctionne", "sais-tu", "questions a", "aide", "help", "m'aider"):
        return ("Je réponds sur :\n- le **solde** et les **revenus**\n- les **dépenses** par catégorie\n"
                "- le **budget** et ses alertes\n- la **classification** (*« Classe : netflix »*)\n- des **conseils**")

    # Conseils
    if has("conseil", "astuce", "economis", "economiser", "reduire", "recommandation", "habitude",
           "ameliorer", "optimiser", "equilibrer", "methode", "effort", "surveiller", "reajuster"):
        tips = []
        if not over.empty:
            tips.append(f"Priorité : **{over.iloc[0]['Category']}**, le plus fort dépassement.")
        if not by_cat.empty:
            tips.append(f"Votre premier poste est **{by_cat.index[0]}** (`{by_cat.iloc[0]:,.2f}`) : fixez-lui un plafond.")
        tips += ["Vérifiez vos abonnements et supprimez ceux que vous n'utilisez pas.",
                 "Mettez de côté une somme fixe dès réception du salaire.",
                 "Faites un point sur vos dépenses chaque semaine."]
        return "**Conseils pratiques**\n\n" + "\n".join(f"- {t}" for t in tips)

    # Question sur une catégorie précise
    known = sorted(set(tx_df["Category"]) | set(budgets_df["Category"]))
    cats = find_categories(q, known)
    if cats:
        parts = []
        for cat in cats:
            d = debits[debits["Category"] == cat]
            spent = float(d["Amount"].sum())
            share = spent / total_spent * 100 if total_spent else 0
            avg = spent / len(d) if len(d) else 0
            text = (f"**{cat}**\n\n- Dépensé : `{spent:,.2f}` (`{share:.1f}%` du total)\n"
                    f"- Opérations : `{len(d)}`, moyenne : `{avg:,.2f}`")
            row = comp[comp["Category"] == cat]
            if row.empty:
                text += "\n- Aucun budget défini"
            else:
                r = row.iloc[0]
                state = "dépassé" if r["Remaining"] < 0 else "respecté"
                text += f"\n- Budget : `{r['Budget']:,.2f}`, reste : `{r['Remaining']:,.2f}` (**{state}**)"
            parts.append(text)
        return "\n\n".join(parts)

    # Budget et alertes
    if has("budget", "depassement", "depassent", "alerte", "limite", "plafond", "ecart", "marge", "deficit", "100%"):
        if comp.empty:
            return "Aucun budget n'est défini."
        if has("respect", "marge"):
            ok = comp[comp["Remaining"] >= 0].sort_values("Remaining", ascending=False)
            return "**Budgets respectés**\n\n" + (budget_lines(ok.head(8)) or "Aucun.")
        if has("proche"):
            near = comp[(comp["Usage_%"] >= 80) & (comp["Remaining"] >= 0)]
            return "**Proches de la limite (80 % et plus)**\n\n" + (budget_lines(near) or "Aucune.")
        if has("global", "taux", "compare", "etat", "total", "realiste", "limites"):
            b, sp = float(comp["Budget"].sum()), float(comp["Spent"].sum())
            rate = sp / b * 100 if b else 0
            return (f"**Budget global**\n\n- Prévu : `{b:,.2f}`\n- Dépensé : `{sp:,.2f}`\n"
                    f"- Reste : `{b - sp:,.2f}`\n- Utilisation : `{rate:.1f}%`\n- Catégories en dépassement : `{len(over)}`")
        if over.empty:
            return "Aucune catégorie ne dépasse son budget."
        return f"**{len(over)} catégorie(s) en dépassement**\n\n" + budget_lines(over.head(8))

    # Comptages et moyennes
    if has("combien") and has("operation", "transaction") and not has("moyenne"):
        return f"- Total : `{len(tx_df):,}`\n- Crédits : `{len(credits):,}`\n- Débits : `{len(debits):,}`"
    if has("moyenne"):
        avg = float(debits["Amount"].mean()) if len(debits) else 0
        return f"Dépense moyenne par transaction : `{avg:,.2f}`"

    # Classements et bilan
    ranking = has("categorie", "top", "grosse", "grandes depenses", "poste", "repartition", "coute", "ou va")
    summary = has("solde", "bilan", "resume", "synthese", "revenu", "credit", "epargne", "reste", "gagne",
                  "total", "ratio", "sante", "difference")
    if ranking or (not summary and has("depense", "debit")):
        if by_cat.empty:
            return "Aucune dépense trouvée avec les filtres actifs."
        if has("moins"):
            return "**Catégories les moins coûteuses**\n\n" + lines(by_cat.tail(5).sort_values())
        if has("deuxieme") and len(by_cat) > 1:
            return "**Deuxième catégorie la plus coûteuse**\n\n" + lines(by_cat.iloc[1:2])
        if has("operation"):
            return "**Catégories les plus fréquentes**\n\n" + lines(debits["Category"].value_counts().head(5))
        return "**Top 5 des catégories de dépenses**\n\n" + lines(by_cat.head(5))
    if summary:
        rate = f"`{total_spent / total_income * 100:.1f}%`" if total_income else "non calculable"
        status = "✅ Solde **positif**." if balance >= 0 else "⚠️ Les dépenses dépassent les revenus."
        return (f"**Bilan financier ({len(tx_df):,} opérations)**\n\n- Revenus : `{total_income:,.2f}`\n"
                f"- Dépenses : `{total_spent:,.2f}`\n- Solde net : `{balance:,.2f}`\n"
                f"- Ratio dépenses / revenus : {rate}\n\n{status}")

    return ("Je n'ai pas compris la question. Essayez *« Quel est mon solde ? »*, "
            "*« Mes alertes budget »* ou *« Classe : coffee shop »*.")


try:
    model, preprocessor, labels = load_assets()
    raw_tx, budgets = load_data()
except Exception as exc:
    st.error("Erreur lors du chargement des fichiers du modèle ou des données.")
    st.exception(exc)
    st.stop()

with st.sidebar:
    st.markdown(f'<div class="brand"><img src="{LOGO_URI}" alt="Logo">Finance AI · Groupe 11</div>', unsafe_allow_html=True)
    st.caption("Modèle BiLSTM · Prétraitement NLP · Analyse budgétaire")
    st.divider()

    accounts_list = sorted(raw_tx["Account Name"].dropna().astype(str).unique().tolist())
    selected_accounts = st.multiselect(
        "Comptes analysés",
        options=accounts_list,
        default=accounts_list,
    )

    valid_dates = raw_tx["Date"].dropna()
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
    st.caption("Les bilans et conseils reposent sur des règles analytiques appliquées aux fichiers chargés.")

filtered_tx = raw_tx.copy()
if selected_accounts:
    filtered_tx = filtered_tx[filtered_tx["Account Name"].astype(str).isin(selected_accounts)]
if isinstance(selected_range, tuple) and len(selected_range) == 2:
    d_start, d_end = pd.to_datetime(selected_range[0]), pd.to_datetime(selected_range[1])
    filtered_tx = filtered_tx[
        filtered_tx["Date"].isna() | ((filtered_tx["Date"] >= d_start) & (filtered_tx["Date"] <= d_end))
    ]

st.markdown(
    f"""
    <div class="hero-card">
        <img src="{LOGO_URI}" alt="Logo Finance AI">
        <div>
            <h1 class="hero-title">Assistant Intelligent de Gestion Financière</h1>
            <p class="hero-sub">Groupe 11 : chat, classification BiLSTM et suivi budgétaire.</p>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

debits_f = filtered_tx[filtered_tx["Transaction Type"] == "debit"]
credits_f = filtered_tx[filtered_tx["Transaction Type"] == "credit"]
total_credits = float(credits_f["Amount"].sum())
total_debits = float(debits_f["Amount"].sum())
net_solde = total_credits - total_debits
budget_df = compute_budget_table(filtered_tx, budgets)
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
    top_bar_l, top_bar_r = st.columns([5, 1])
    with top_bar_l:
        st.markdown("#### Conversation avec l'assistant financier")
    with top_bar_r:
        if st.button("Nouveau fil", **STRETCH):
            st.session_state.chat_msgs = [
                {
                    "role": "assistant",
                    "content": "Nouvelle conversation prête. Posez une question sur votre solde, vos dépenses ou votre budget.",
                }
            ]
            st.rerun()

    if "chat_msgs" not in st.session_state:
        st.session_state.chat_msgs = [
            {
                "role": "assistant",
                "content": "Bonjour ! Je suis prêt à analyser votre solde, vos catégories de dépenses, vos dépassements budgétaires ou à vous proposer des pistes d'optimisation.",
            }
        ]

    quick_prompts = [
        "Quel est mon solde ?",
        "Top 5 dépenses",
        "Alertes budget",
        "Conseils d'économie",
    ]
    def queue_question(key):
        # Met la question en attente puis vide le widget (pas de répétition)
        if st.session_state.get(key):
            st.session_state["pending_q"] = st.session_state[key]
            st.session_state[key] = None

    if hasattr(st, "pills"):
        st.pills("Suggestions rapides", options=quick_prompts, key="quick_pill_prompt",
                 on_change=queue_question, args=("quick_pill_prompt",))

    all_questions = list(dict.fromkeys(SUGGESTED_QUESTIONS + extra_questions(raw_tx)))
    st.selectbox(f"💡 Choisir parmi {len(all_questions)} questions possibles", options=all_questions,
                 index=None, placeholder="Tapez un mot pour chercher...", key="question_pick",
                 on_change=queue_question, args=("question_pick",))

    chat_box = st.container(border=True, height=390)
    with chat_box:
        for m in st.session_state.chat_msgs:
            avatar = "🤖" if m["role"] == "assistant" else "🧑"
            with st.chat_message(m["role"], avatar=avatar):
                st.markdown(m["content"])

    typed_q = st.chat_input("Demandez votre solde, vos top dépenses, les alertes budget ou des conseils...")
    active_q = typed_q or st.session_state.pop("pending_q", None)

    if active_q:
        st.session_state.chat_msgs.append({"role": "user", "content": active_q})
        try:
            reply_txt = answer_chatbot(active_q, filtered_tx, budgets, model, preprocessor, labels)
        except Exception:
            reply_txt = "Impossible de traiter cette question. Essayez de la reformuler."
        st.session_state.chat_msgs.append({"role": "assistant", "content": reply_txt})
        st.rerun()

with tab_pred:
    st.markdown("#### Classification automatique d'une transaction")
    st.caption("Saisissez une description ou choisissez un exemple pour estimer la catégorie via le modèle entraîné.")

    if "pred_log" not in st.session_state:
        st.session_state.pred_log = []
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
                st.dataframe(top3_df, hide_index=True, **STRETCH)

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
        st.markdown("##### Prédictions récentes")
        st.dataframe(pd.DataFrame(st.session_state.pred_log), hide_index=True, **STRETCH)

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
        st.dataframe(subset.sort_values("Date", ascending=False), **STRETCH, height=320)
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
            **STRETCH,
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