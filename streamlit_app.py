import json
from pathlib import Path
import pandas as pd
import streamlit as st
import tensorflow as tf

BASE = Path(__file__).parent
DATA = BASE / "data"

st.set_page_config(page_title="Finance Assistant — Groupe 11", page_icon="💰", layout="wide")
st.title("💰 Assistant intelligent de gestion financière personnelle")
st.caption("Groupe 11 — Prédiction IA de catégorie (LSTM), analyse budgétaire et chatbot financier.")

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
    tx["Date"] = pd.to_datetime(tx["Date"], errors="coerce")
    tx["Transaction Type"] = tx["Transaction Type"].astype(str).str.strip().str.lower()
    return tx, budgets

def repondre_chatbot(question: str, tx: pd.DataFrame, budgets: pd.DataFrame) -> str:
    q = question.lower().strip()
    debits = tx[tx["Transaction Type"] == "debit"]
    credits = tx[tx["Transaction Type"] == "credit"]

    total_depenses = debits["Amount"].sum()
    total_revenus = credits["Amount"].sum()
    solde = total_revenus - total_depenses

    spent_by_cat = debits.groupby("Category")["Amount"].sum()
    comp = budgets.copy()
    comp["Spent"] = comp["Category"].map(spent_by_cat).fillna(0)
    comp["Remaining"] = comp["Budget"] - comp["Spent"]
    depassements = comp[comp["Remaining"] < 0].sort_values("Remaining")

    if any(k in q for k in ["solde", "bilan", "résumé", "resume", "revenu", "épargne", "epargne"]):
        return (
            f"📊 **Bilan global (unités de la source) :**\n"
            f"- **Revenus (`credit`) :** {total_revenus:,.2f}\n"
            f"- **Dépenses (`debit`) :** {total_depenses:,.2f}\n"
            f"- **Solde net :** {solde:,.2f}\n\n"
            + (
                "✅ Votre solde est positif. Essayez de mettre de côté une partie régulière."
                if solde >= 0
                else "⚠️ Vos dépenses dépassent vos revenus. Identifiez les catégories en dépassement pour réduire les frais non essentiels."
            )
        )

    if any(k in q for k in ["dépense", "depense", "catégorie", "categorie", "top", "plus"]):
        top = spent_by_cat.sort_values(ascending=False).head(5)
        lignes = "\n".join([f"- **{cat}** : {val:,.2f}" for cat, val in top.items()])
        return f"💸 **Top 5 des catégories de dépenses (`debit`) :**\n{lignes}"

    if any(k in q for k in ["budget", "dépasse", "depasse", "alerte", "limite"]):
        if depassements.empty:
            return "✅ Aucune catégorie ne dépasse son budget."
        lignes = "\n".join(
            [
                f"- **{r['Category']}** : dépensé {r['Spent']:,.2f} / budget {r['Budget']:,.2f} (écart : {r['Remaining']:,.2f})"
                for _, r in depassements.head(5).iterrows()
            ]
        )
        return f"⚠️ **Catégories en dépassement de budget :**\n{lignes}"

    if any(k in q for k in ["conseil", "astuce", "économis", "economis", "aide", "recommandation"]):
        conseils = [
            "Suivez vos dépenses par catégorie chaque semaine pour repérer rapidement les écarts.",
            "Priorisez les dépenses essentielles (logement, alimentation, factures) avant les loisirs.",
            "Fixez un plafond réaliste sur les catégories où le budget est dépassé.",
        ]
        if not depassements.empty:
            pire = depassements.iloc[0]["Category"]
            conseils.insert(0, f"En priorité, examinez la catégorie **{pire}** qui présente le plus grand dépassement.")
        return "💡 **Conseils budgétaires :**\n" + "\n".join([f"- {c}" for c in conseils])

    return (
        "Je peux vous aider sur les points suivants :\n"
        "- **Bilan / Solde / Revenus** (ex. *« Quel est mon solde ? »*)\n"
        "- **Top dépenses** (ex. *« Quelles sont mes plus grandes dépenses ? »*)\n"
        "- **Budget** (ex. *« Quelles catégories dépassent le budget ? »*)\n"
        "- **Conseils** (ex. *« Donne-moi des conseils pour économiser »*)"
    )

try:
    model, preprocessor, labels = load_assets()
    transactions, budgets = load_data()
except Exception as exc:
    st.error("Fichiers du modèle ou du dataset manquants.")
    st.exception(exc)
    st.stop()

tab1, tab2, tab3, tab4 = st.tabs([
    "🤖 Chatbot financier",
    "🔮 Prédire une catégorie",
    "📊 Résumé des transactions",
    "🎯 Budget vs Dépenses",
])

with tab1:
    st.subheader("Chatbot de gestion financière")
    if "messages" not in st.session_state:
        st.session_state.messages = [
            {"role": "assistant", "content": "Bonjour ! Posez-moi une question sur votre solde, vos dépenses, votre budget ou demandez des conseils budgétaires."}
        ]

    col_a, col_b, col_c, col_d = st.columns(4)
    question_rapide = None
    if col_a.button("Quel est mon solde ?"):
        question_rapide = "Quel est mon solde ?"
    if col_b.button("Top 5 dépenses"):
        question_rapide = "Quelles sont mes plus grandes dépenses ?"
    if col_c.button("Alertes budget"):
        question_rapide = "Quelles catégories dépassent le budget ?"
    if col_d.button("Conseils d'économie"):
        question_rapide = "Donne-moi des conseils pour économiser"

    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    user_q = st.chat_input("Posez votre question financière...") or question_rapide
    if user_q:
        st.session_state.messages.append({"role": "user", "content": user_q})
        with st.chat_message("user"):
            st.markdown(user_q)
        reponse = repondre_chatbot(user_q, transactions, budgets)
        st.session_state.messages.append({"role": "assistant", "content": reponse})
        with st.chat_message("assistant"):
            st.markdown(reponse)

with tab2:
    st.subheader("1. Prédire la catégorie d'une transaction")
    description = st.text_input("Description", placeholder="Ex. Coffee shop")
    transaction_type = st.selectbox("Type de transaction", ["debit", "credit"])
    account = st.selectbox("Compte", sorted(transactions["Account Name"].dropna().unique()))

    if st.button("Prédire la catégorie", type="primary"):
        if not description.strip():
            st.warning("Saisissez une description.")
        else:
            model_input = f"{description} {transaction_type} {account}".lower()
            sequence = preprocessor(tf.constant([model_input]))
            probs = model.predict(sequence, verbose=0)[0]
            idx = int(probs.argmax())
            st.success(f"Catégorie prédite : {labels[idx]}")
            st.write(f"Confiance du modèle : {probs[idx]*100:.1f}%")
            st.caption("La prédiction est une estimation du modèle, pas une certitude.")

with tab3:
    st.subheader("2. Résumé des transactions")
    kind = st.selectbox("Type à analyser", ["debit", "credit"], key="kind")
    view = transactions[transactions["Transaction Type"] == kind].copy()
    c1, c2 = st.columns(2)
    c1.metric("Nombre d'opérations", f"{len(view):,}")
    c2.metric("Montant total (unité de la source)", f'{view["Amount"].sum():,.2f}')
    st.bar_chart(view.groupby("Category")["Amount"].sum().sort_values(ascending=False))
    st.dataframe(view.sort_values("Date", ascending=False), use_container_width=True)

with tab4:
    st.subheader("3. Comparer les dépenses au budget")
    spent = transactions[transactions["Transaction Type"] == "debit"].groupby("Category")["Amount"].sum()
    comparison = budgets.copy()
    comparison["Spent"] = comparison["Category"].map(spent).fillna(0)
    comparison["Remaining"] = comparison["Budget"] - comparison["Spent"]
    st.dataframe(comparison, use_container_width=True)
    st.caption("La devise n'est pas précisée dans les fichiers fournis. Vérifiez la source Kaggle avant d'indiquer MAD, EUR ou USD.")