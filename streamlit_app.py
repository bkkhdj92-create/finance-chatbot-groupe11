import json
from pathlib import Path
import numpy as np
import pandas as pd
import streamlit as st
import tensorflow as tf

BASE = Path(__file__).parent
DATA = BASE / "data"

st.set_page_config(
    page_title="Finance Assistant — Groupe 11",
    page_icon="💰",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
        .main-header {
            padding: 1rem 1.25rem;
            border-radius: 12px;
            background: linear-gradient(135deg, rgba(124, 58, 237, 0.16), rgba(80, 11, 8, 0.22));
            border: 1px solid rgba(167, 139, 250, 0.25);
            margin-bottom: 1rem;
        }
        .sub-note {
            color: #9ca3af;
            font-size: 0.9rem;
        }
    </style>
    """,
    unsafe_allow_html=True,
)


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
    tx["Amount"] = pd.to_numeric(tx["Amount"], errors="coerce").fillna(0.0)
    budgets["Budget"] = pd.to_numeric(budgets["Budget"], errors="coerce").fillna(0.0)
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


def answer_chatbot(question: str, tx_df: pd.DataFrame, budgets_df: pd.DataFrame) -> str:
    q = question.lower().strip()
    debits = tx_df[tx_df["Transaction Type"] == "debit"]
    credits = tx_df[tx_df["Transaction Type"] == "credit"]

    total_spent = debits["Amount"].sum()
    total_income = credits["Amount"].sum()
    balance = total_income - total_spent

    spent_by_cat = debits.groupby("Category")["Amount"].sum().sort_values(ascending=False)
    comp = compute_budget_table(tx_df, budgets_df)
    over_budget = comp[comp["Remaining"] < 0].sort_values("Remaining")

    if any(k in q for k in ["solde", "bilan", "résumé", "resume", "revenu", "épargne", "epargne", "reste"]):
        status_msg = (
            "✅ **Solde positif** : vos revenus couvrent l'ensemble des dépenses sur la période sélectionnée."
            if balance >= 0
            else "⚠️ **Solde déficitaire** : les dépenses dépassent les revenus sur la période sélectionnée."
        )
        return (
            f"### 📊 Bilan financier global\n"
            f"- **Revenus (`credit`) :** `{total_income:,.2f}`\n"
            f"- **Dépenses (`debit`) :** `{total_spent:,.2f}`\n"
            f"- **Solde net :** `{balance:,.2f}`\n\n"
            f"{status_msg}"
        )

    if any(k in q for k in ["dépense", "depense", "catégorie", "categorie", "top", "plus", "coûte", "coute"]):
        if spent_by_cat.empty:
            return "Aucune dépense (`debit`) trouvée avec les filtres actuels."
        lines = "\n".join([f"- **{cat}** : `{val:,.2f}`" for cat, val in spent_by_cat.head(5).items()])
        return f"### 💸 Principales catégories de dépenses\n{lines}"

    if any(k in q for k in ["budget", "dépasse", "depasse", "alerte", "limite", "écart", "ecart"]):
        if over_budget.empty:
            return "✅ **Aucune alerte budgétaire** : toutes les catégories respectent le budget défini."
        lines = "\n".join(
            [
                f"- **{row['Category']}** : dépensé `{row['Spent']:,.2f}` / budget `{row['Budget']:,.2f}` "
                f"(dépassement de **`{abs(row['Remaining']):,.2f}`**)"
                for _, row in over_budget.head(5).iterrows()
            ]
        )
        return f"### ⚠️ Catégories en dépassement de budget\n{lines}"

    if any(k in q for k in ["conseil", "astuce", "économis", "economis", "réduire", "reduire", "recommandation"]):
        tips = [
            "Examinez régulièrement les catégories les plus actives pour repérer les achats récurrents évitables.",
            "Comparez chaque fin de mois vos dépenses réelles au budget cible afin d'ajuster les plafonds.",
            "Réservez une part fixe de vos entrées (`credit`) avant les dépenses variables.",
        ]
        if not over_budget.empty:
            top_over = over_budget.iloc[0]["Category"]
            tips.insert(
                0,
                f"Concentrez vos efforts en priorité sur **{top_over}**, qui affiche l'écart budgétaire le plus élevé.",
            )
        return "### 💡 Conseils budgétaires\n" + "\n".join([f"- {t}" for t in tips])

    return (
        "Voici comment vous pouvez m'interroger :\n"
        "- **Bilan et solde :** *« Quel est mon solde et mon bilan ? »*\n"
        "- **Principales dépenses :** *« Quelles sont mes plus grandes dépenses ? »*\n"
        "- **Suivi du budget :** *« Quelles catégories dépassent leur budget ? »*\n"
        "- **Recommandations :** *« Donne-moi des conseils pour mieux gérer mon budget »*"
    )


try:
    model, preprocessor, labels = load_assets()
    raw_tx, budgets = load_data()
except Exception as exc:
    st.error("Impossible de charger le modèle, le préprocesseur ou les fichiers de données.")
    st.exception(exc)
    st.stop()

# Barre latérale de filtres et d'informations
st.sidebar.header("⚙️ Filtres & Informations")
st.sidebar.caption("Projet IA Avancée — Groupe 11")

valid_dates = raw_tx["Date"].dropna()
if not valid_dates.empty:
    min_d, max_d = valid_dates.min().date(), valid_dates.max().date()
    selected_range = st.sidebar.date_input(
        "Période d'analyse",
        value=(min_d, max_d),
        min_value=min_d,
        max_value=max_d,
    )
else:
    selected_range = None

accounts_list = sorted(raw_tx["Account Name"].dropna().astype(str).unique().tolist())
selected_accounts = st.sidebar.multiselect(
    "Comptes inclus",
    options=accounts_list,
    default=accounts_list,
)

filtered_tx = raw_tx.copy()
if selected_accounts:
    filtered_tx = filtered_tx[filtered_tx["Account Name"].astype(str).isin(selected_accounts)]

if isinstance(selected_range, tuple) and len(selected_range) == 2:
    start_dt, end_dt = pd.to_datetime(selected_range[0]), pd.to_datetime(selected_range[1])
    filtered_tx = filtered_tx[
        filtered_tx["Date"].isna() | ((filtered_tx["Date"] >= start_dt) & (filtered_tx["Date"] <= end_dt))
    ]

# En-tête et indicateurs clés
st.markdown(
    """
    <div class="main-header">
        <h2 style="margin:0;">💰 Assistant Intelligent de Gestion Financière Personnelle</h2>
        <p class="sub-note" style="margin:0.25rem 0 0 0;">
            Classification automatique par modèle LSTM/BiLSTM, suivi budgétaire et assistant conversationnel.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

debits_all = filtered_tx[filtered_tx["Transaction Type"] == "debit"]
credits_all = filtered_tx[filtered_tx["Transaction Type"] == "credit"]
total_in = credits_all["Amount"].sum()
total_out = debits_all["Amount"].sum()
net_balance = total_in - total_out
budget_comp = compute_budget_table(filtered_tx, budgets)
over_count = int((budget_comp["Remaining"] < 0).sum())

k1, k2, k3, k4 = st.columns(4)
k1.metric("Revenus (credit)", f"{total_in:,.2f}")
k2.metric("Dépenses (debit)", f"{total_out:,.2f}")
k3.metric("Solde net", f"{net_balance:,.2f}", delta=f"{net_balance:,.2f}")
k4.metric("Catégories en dépassement", f"{over_count}")

tab_chat, tab_pred, tab_summary, tab_budget = st.tabs(
    [
        "🤖 Chatbot financier",
        "🔮 Prédiction LSTM",
        "📊 Résumé des transactions",
        "🎯 Budget vs Dépenses",
    ]
)

with tab_chat:
    st.subheader("Assistant conversationnel financier")
    st.caption("Posez une question sur votre solde, vos principales dépenses, vos alertes budgétaires ou vos objectifs d'économie.")

    if "chat_history" not in st.session_state:
        st.session_state.chat_history = [
            {
                "role": "assistant",
                "content": "Bonjour ! Je peux analyser votre solde, vos dépenses par catégorie, vos écarts budgétaires et vous proposer des conseils pratiques.",
            }
        ]

    b1, b2, b3, b4, b5 = st.columns([1.2, 1.3, 1.3, 1.4, 1.1])
    triggered_prompt = None
    if b1.button("Quel est mon solde ?"):
        triggered_prompt = "Quel est mon solde ?"
    if b2.button("Top 5 dépenses"):
        triggered_prompt = "Quelles sont mes plus grandes dépenses ?"
    if b3.button("Alertes budget"):
        triggered_prompt = "Quelles catégories dépassent leur budget ?"
    if b4.button("Conseils budgétaires"):
        triggered_prompt = "Donne-moi des conseils pour mieux gérer mon budget"
    if b5.button("Effacer"):
        st.session_state.chat_history = [
            {
                "role": "assistant",
                "content": "Conversation réinitialisée. Comment puis-je vous aider ?",
            }
        ]
        st.rerun()

    for msg in st.session_state.chat_history:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    prompt_input = st.chat_input("Écrivez votre question financière ici...") or triggered_prompt
    if prompt_input:
        st.session_state.chat_history.append({"role": "user", "content": prompt_input})
        with st.chat_message("user"):
            st.markdown(prompt_input)

        reply = answer_chatbot(prompt_input, filtered_tx, budgets)
        st.session_state.chat_history.append({"role": "assistant", "content": reply})
        with st.chat_message("assistant"):
            st.markdown(reply)

with tab_pred:
    st.subheader("Prédire la catégorie d'une transaction")
    st.caption("Utilise le préprocesseur texte et le modèle LSTM entraînés pour estimer la catégorie.")

    if "pred_history" not in st.session_state:
        st.session_state.pred_history = []

    ex1, ex2, ex3 = st.columns(3)
    if ex1.button("Exemple : Coffee shop"):
        st.session_state["desc_input"] = "Coffee shop"
    if ex2.button("Exemple : Grocery store"):
        st.session_state["desc_input"] = "Grocery store"
    if ex3.button("Exemple : Monthly paycheck"):
        st.session_state["desc_input"] = "Monthly paycheck"

    description = st.text_input(
        "Description de la transaction",
        key="desc_input",
        placeholder="Ex. Coffee shop, Grocery store, Netflix...",
    )
    c_type, c_acc = st.columns(2)
    transaction_type = c_type.selectbox("Type de transaction", ["debit", "credit"])
    account = c_acc.selectbox(
        "Compte",
        accounts_list if accounts_list else ["Checking"],
    )

    if st.button("Prédire la catégorie", type="primary"):
        if not description.strip():
            st.warning("Veuillez saisir une description avant de lancer la prédiction.")
        else:
            model_input = f"{description.strip()} {transaction_type} {account}".lower()
            sequence = preprocessor(tf.constant([model_input]))
            probs = model.predict(sequence, verbose=0)[0]
            top_indices = np.argsort(probs)[::-1][:3]

            best_idx = int(top_indices[0])
            best_label = labels[best_idx]
            best_conf = float(probs[best_idx]) * 100.0

            st.success(f"Catégorie prédite : **{best_label}**")
            st.write(f"Confiance du modèle : **{best_conf:.1f}%**")
            st.caption("La prédiction est une estimation statistique du modèle, pas une certitude.")

            top_df = pd.DataFrame(
                {
                    "Catégorie": [labels[int(i)] for i in top_indices],
                    "Probabilité (%)": [round(float(probs[int(i)]) * 100.0, 1) for i in top_indices],
                }
            )
            st.dataframe(top_df, hide_index=True, use_container_width=True)

            st.session_state.pred_history.insert(
                0,
                {
                    "Description": description.strip(),
                    "Type": transaction_type,
                    "Compte": account,
                    "Catégorie prédite": best_label,
                    "Confiance (%)": round(best_conf, 1),
                },
            )

    if st.session_state.pred_history:
        st.markdown("#### Historique des tests de la session")
        st.dataframe(
            pd.DataFrame(st.session_state.pred_history),
            hide_index=True,
            use_container_width=True,
        )

with tab_summary:
    st.subheader("Résumé des transactions")
    kind = st.selectbox("Type à analyser", ["debit", "credit"], key="summary_kind")
    view = filtered_tx[filtered_tx["Transaction Type"] == kind].copy()

    m1, m2, m3 = st.columns(3)
    m1.metric("Nombre d'opérations", f"{len(view):,}")
    m2.metric("Montant total (unité source)", f"{view['Amount'].sum():,.2f}")
    m3.metric("Montant moyen", f"{view['Amount'].mean():,.2f}" if len(view) > 0 else "0.00")

    if not view.empty:
        by_cat = view.groupby("Category")["Amount"].sum().sort_values(ascending=False)
        st.bar_chart(by_cat)
        st.dataframe(view.sort_values("Date", ascending=False), use_container_width=True)
    else:
        st.info("Aucune transaction disponible pour cette sélection.")

with tab_budget:
    st.subheader("Comparaison des dépenses au budget")
    st.dataframe(
        budget_comp.style.format(
            {
                "Budget": "{:,.2f}",
                "Spent": "{:,.2f}",
                "Remaining": "{:,.2f}",
                "Usage_%": "{:.1f}%",
            }
        ),
        use_container_width=True,
    )

    st.markdown("#### Visualisation du taux d'utilisation par catégorie")
    for _, row in budget_comp.iterrows():
        usage = max(0.0, float(row["Usage_%"]))
        bar_val = min(1.0, usage / 100.0)
        label_txt = (
            f"**{row['Category']}** — `{row['Spent']:,.2f}` / `{row['Budget']:,.2f}` "
            f"(`{usage:.1f}%`)"
        )
        if row["Remaining"] < 0:
            st.warning(f"{label_txt} — Dépassement : `{abs(row['Remaining']):,.2f}`")
        else:
            st.write(label_txt)
        st.progress(bar_val)

    st.caption(
        "Note : l'unité monétaire n'est pas explicitement précisée dans les fichiers CSV fournis ; "
        "vérifiez la source du dataset avant d'indiquer une devise précise dans vos livrables."
    )