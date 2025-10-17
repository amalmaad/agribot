# =========================================================
# Smart Agriculture Risk & Insurance Assistant (Agentic RAG)
# =========================================================

import os
import json
import time
import uuid
from datetime import datetime
import requests
import pandas as pd
import gradio as gr
from dotenv import load_dotenv
from typing import List

# LangChain (community stable)
from langchain_community.docstore.document import Document
from langchain_community.embeddings import SentenceTransformerEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_community.chat_models import ChatOpenAI
from langchain.agents import Tool, AgentType, initialize_agent

# ======================
# 0) ENV & Configuration
# ======================
load_dotenv()
os.environ["OPENAI_API_KEY"] = os.getenv("OPENAI_API_KEY", "")

WEATHER_API_KEY = os.getenv("WEATHER_API_KEY", "")
WEATHER_BASE_URL = "http://api.weatherapi.com/v1/current.json"

EXCEL_PATH = "agriculture.xlsx"          # ton fichier Excel
EMB_MODEL = "all-MiniLM-L6-v2"
LLM_MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
MEMORY_PATH = "memory.jsonl"             # stockage mémoire persistant

# ================================
# 1) Chargement & Index (FAISS)
# ================================
def normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    renames = {
        "Surface_Cultivée (Ha)": "Surface_Cultivee_Ha",
        "Rendement_Historique (T/Ha)": "Rendement_Historique_T_Ha",
        "Maladies_Risque": "Maladies_Risque",
        "Résistance_Sécheresse": "Resistance_Secheresse",
    }
    for k, v in renames.items():
        if k in df.columns and v not in df.columns:
            df.rename(columns={k: v}, inplace=True)
    required_cols = [
        "Région", "Gouvernorat", "Culture", "Saison",
        "Surface_Cultivee_Ha", "Rendement_Historique_T_Ha",
        "Maladies_Risque", "Resistance_Secheresse", "Notes", "Source"
    ]
    missing = [c for c in required_cols if c not in df.columns]
    if missing:
        raise ValueError(f"Colonnes manquantes dans Excel: {missing}")
    return df

def row_to_text(row: pd.Series) -> str:
    mr = row["Maladies_Risque"]
    if isinstance(mr, list):
        mr_txt = ", ".join(mr)
    else:
        mr_txt = str(mr)
    return (
        f"Région: {row['Région']}\n"
        f"Gouvernorat: {row['Gouvernorat']}\n"
        f"Culture: {row['Culture']}\n"
        f"Saison: {row['Saison']}\n"
        f"Surface cultivée: {row['Surface_Cultivee_Ha']} Ha\n"
        f"Rendement historique: {row['Rendement_Historique_T_Ha']} T/Ha\n"
        f"Maladies/Risques: {mr_txt}\n"
        f"Résistance à la sécheresse: {row['Resistance_Secheresse']}\n"
        f"Notes: {row['Notes']}\n"
        f"Source: {row['Source']}\n"
    )

def build_documents(df: pd.DataFrame) -> List[Document]:
    docs = []
    for _, row in df.iterrows():
        docs.append(
            Document(
                page_content=row_to_text(row),
                metadata={
                    "region": row["Région"],
                    "gouvernorat": row["Gouvernorat"],
                    "culture": row["Culture"],
                    "saison": row["Saison"],
                    "source": row["Source"],
                },
            )
        )
    return docs

def build_index(df: pd.DataFrame):
    global embeddings, vectorstore, retriever
    embeddings = SentenceTransformerEmbeddings(model_name=EMB_MODEL)
    vectorstore = FAISS.from_documents(build_documents(df), embeddings)
    # Diversifie les résultats proches pour éviter que 1 nouveau doc éclipse les anciens
    retriever = vectorstore.as_retriever(
        search_type="mmr",
        search_kwargs={
            "k": 8,          # au lieu de 4
            "fetch_k": 32,   # on tire plus large puis on diversifie
            "lambda_mult": 0.2
        },
    )


if not os.path.exists(EXCEL_PATH):
    raise FileNotFoundError(f"Fichier introuvable: {EXCEL_PATH}")

df = pd.read_excel(EXCEL_PATH)
df = normalize_columns(df)
build_index(df)

# ==========================
# 2) Tool météo (WeatherAPI)
# ==========================
def weather_now(gouvernorat: str) -> str:
    if not WEATHER_API_KEY:
        return "METEO_ERREUR: Clé WEATHER_API_KEY manquante."
    if not gouvernorat:
        return "METEO_ERREUR: Gouvernorat non précisé."

    params = {"key": WEATHER_API_KEY, "q": gouvernorat, "lang": "fr"}
    try:
        r = requests.get(WEATHER_BASE_URL, params=params, timeout=10)
        r.raise_for_status()
        data = r.json()
        if "current" not in data:
            return f"METEO_ERREUR: Réponse inattendue pour {gouvernorat}"
        loc = data.get("location", {})
        cur = data.get("current", {})
        parts = [
            f"Gouvernorat: {loc.get('name', gouvernorat)}",
            f"Date/Heure locale: {loc.get('localtime', 'N/A')}",
            f"Température: {cur.get('temp_c', 'N/A')} °C (Ressenti: {cur.get('feelslike_c', 'N/A')} °C)",
            f"Humidité: {cur.get('humidity', 'N/A')} %",
            f"Vent: {cur.get('wind_kph', 'N/A')} km/h ({cur.get('wind_dir', 'N/A')})",
            f"Conditions: {cur.get('condition', {}).get('text', 'N/A')}",
            f"Précipitations: {cur.get('precip_mm', 'N/A')} mm",
        ]
        return "\n".join(parts)
    except Exception as e:
        return f"METEO_ERREUR: {e}"

# =========================================
# 3) Tool base locale (RAG via retriever)
# =========================================
def retriever_search(ret, q: str):
    # rétro-compat avec anciennes versions LC
    try:
        return ret.invoke(q)
    except Exception:
        return ret.get_relevant_documents(q)

def agri_search(query: str, prefer_gouv: str | None = None) -> str:
    docs = retriever_search(retriever, query)
    if not docs:
        return "AUCUNE_DONNEE_PERTINENTE"

    # Re-rank : d’abord ceux du gouvernorat préféré
    if prefer_gouv:
        docs = sorted(
            docs,
            key=lambda d: 0 if str(d.metadata.get("gouvernorat","")).lower()==prefer_gouv.lower() else 1
        )

    lines = []
    for i, d in enumerate(docs, start=1):
        src = d.metadata.get("source", "base_locale")
        lines.append(f"[DOC {i}] (source: {src})\n{d.page_content.strip()}")
    return "\n\n".join(lines)


# =======================================
# 4) Agent LangChain (ReAct description)
# =======================================
tools = [
    Tool(
        name="agri_search",
        func=agri_search,
        description=(
            "Recherche dans la base agricole locale (Excel indexé) et renvoie des extraits pertinents. "
            "Utiliser pour récupérer données par gouvernorat/culture/saison, risques historiques, rendements, etc. "
            "Entrée: question utilisateur en français."
        ),
    ),
    Tool(
        name="weather_now",
        func=weather_now,
        description=(
            "Récupère la météo actuelle pour un gouvernorat tunisien (température, humidité, vent, précipitations, conditions). "
            "Entrée: nom du gouvernorat (ex: 'Bizerte', 'Tunis', 'Nabeul', 'Beja', etc.)."
        ),
    ),
]

llm = ChatOpenAI(temperature=0.2, model_name=LLM_MODEL)

SYSTEM_PROMPT = """Tu es un EXPERT AGRONOME et COURTIER EN ASSURANCE agricole.
Ta mission: évaluer les RISQUES pour une culture et proposer des RECOMMANDATIONS pratiques + une PROPOSITION DE COUVERTURE D’ASSURANCE.

RÈGLES:
- TU DOIS combiner les DEUX OUTILS quand pertinent:
  1) agri_search pour la base locale (cultures, saisons, risques historiques, rendements, etc.)
  2) weather_now pour la météo ACTUELLE du gouvernorat concerné.
- Croise systématiquement météo + base locale avant de conclure (sauf si manifestement inutile).
- Si le gouvernorat n'est pas clair, fais une hypothèse raisonnable à partir du texte (Nord, Tunis, Bizerte...) et mentionne-la.
- Réponds en FRANÇAIS, clair et concis, avec sections :

1) Synthèse météo (actuelle)
2) Risques probables cette semaine (sécheresse, maladies, ravageurs, vents, précipitations, etc.)
3) Recommandations agronomiques actionnables (irrigation, traitements, biocontrôle, densité, variétés...)
4) Proposition d’assurance (garanties pertinentes, franchises, plafond d’indemnisation, fourchette indicative de prime %/Ha si possible)
5) Signaux à surveiller / seuils d’alerte (listes courtes)
6) Sources utilisées (indiquer {agri_search}, {weather_now} si appelés)

- Donne des justifications brèves appuyées par les données/outils.
- Ne divulgue pas de chaînes de raisonnement internes; présente uniquement le résultat final.

Format clair avec titres et puces.
"""

agent = initialize_agent(
    tools=tools,
    llm=llm,
    agent=AgentType.ZERO_SHOT_REACT_DESCRIPTION,
    verbose=False,
    handle_parsing_errors=True,
    agent_kwargs={"system_message": SYSTEM_PROMPT},
)

# ==============================
# 5) Helpers (gouvernorat, agent)
# ==============================
def infer_gouvernorat_from_text(text: str) -> str:
    if not isinstance(text, str):
        return ""
    govs = sorted(set([str(g) for g in df["Gouvernorat"].dropna().unique()]), key=len, reverse=True)
    lower = text.lower()
    for g in govs:
        if g.lower() in lower:
            return g
    if "nord" in lower:
        return "Bizerte"
    return str(df["Gouvernorat"].iloc[0])

def call_agent(agent, augmented: str):
    # invoke (LC ≥0.2) + fallback run()
    try:
        res = agent.invoke({"input": augmented})
        return res.get("output", res)
    except Exception:
        return agent.run(augmented)

def agent_answer(user_msg: str, history: list) -> str:
    if not user_msg or not user_msg.strip():
        return "Veuillez poser une question (ex: « Quels risques pour ma culture de blé dans le Nord cette semaine ? »)"

    inferred_gov = infer_gouvernorat_from_text(user_msg)

    # Contexte: on prend les 4 derniers tours de l'historique (léger résumé)
    context_lines = []
    for h_user, h_bot in history[-4:]:
        context_lines.append(f"Utilisateur: {h_user}\nAssistant: {h_bot}")

    context = "\n\n".join(context_lines).strip()
    if context:
        context = f"CONTEXTE CONVERSATIONNEL (résumé des derniers échanges) :\n{context}\n\n"

    augmented = (
        f"{context}"
        f"Question: {user_msg}\n\n"
        f"NOTE: Gouvernorat probable pour la météo = {inferred_gov}. "
        f"Utilise weather_now('{inferred_gov}') + agri_search(...) avant de répondre."
    )
    return call_agent(agent, augmented)

# ============================
# 6) Mémoire persistante (JSONL)
# ============================
def save_memory(session_id: str, history: list, memory_path=MEMORY_PATH):
    """Upsert: remplace (ou ajoute) la session_id avec l'historique fourni."""
    # titre basé sur le 1er message
    title = ""
    if history:
        title = history[0][0][:60] + ("…" if len(history[0][0]) > 60 else "")

    new_rec = {
        "ts": int(time.time()),
        "session_id": session_id,
        "title": title,
        "history": [{"user": u, "assistant": a} for (u, a) in history],
    }

    records = []
    if os.path.exists(memory_path):
        with open(memory_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                    if rec.get("session_id") == session_id:
                        # skip l'ancienne version (on va écrire new_rec)
                        continue
                    records.append(rec)
                except Exception:
                    # si ligne invalide, on la garde telle quelle
                    records.append(line)

    # ajoute la version à jour
    records.append(new_rec)

    # réécrit le JSONL proprement
    with open(memory_path, "w", encoding="utf-8") as f:
        for rec in records:
            if isinstance(rec, str):
                f.write(rec.rstrip() + "\n")
            else:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")


# ===== Historique: outils de lecture/écriture JSONL =====
def _merge_histories(old_hist: list, new_hist: list) -> list:
    """Fusionne deux historiques (liste de dicts {user, assistant}) en évitant les doublons consécutifs."""
    merged = (old_hist or []) + (new_hist or [])
    cleaned = []
    last = None
    for turn in merged:
        tup = (turn.get("user",""), turn.get("assistant",""))
        if last is None or tup != last:
            cleaned.append({"user": tup[0], "assistant": tup[1]})
            last = tup
    return cleaned

def _read_all_sessions(memory_path=MEMORY_PATH):
    """Charge le JSONL, retourne une liste de sessions **dédupliquées par session_id**.
       S'il y a plusieurs enregistrements pour le même session_id, on garde le plus récent
       et on peut fusionner les historiques si besoin."""
    if not os.path.exists(memory_path):
        return []

    by_id = {}
    with open(memory_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except Exception:
                continue

            sid = rec.get("session_id")
            if not sid:
                continue

            # titre fallback
            if not rec.get("title"):
                first_user = ""
                if rec.get("history"):
                    first_user = rec["history"][0].get("user","")
                rec["title"] = (first_user[:60] + "…") if len(first_user) > 60 else (first_user or f"Session {sid}")

            # si déjà vu, on garde le plus récent (ts max) et on merge les historiques
            if sid in by_id:
                kept = by_id[sid]
                if rec.get("ts", 0) >= kept.get("ts", 0):
                    # fusionner l'historique (optionnel, utile si plusieurs versions partielles)
                    rec["history"] = _merge_histories(kept.get("history", []), rec.get("history", []))
                    by_id[sid] = rec
                else:
                    kept["history"] = _merge_histories(kept.get("history", []), rec.get("history", []))
            else:
                by_id[sid] = rec

    sessions = list(by_id.values())
    sessions.sort(key=lambda r: r.get("ts", 0), reverse=True)
    return sessions

def list_sessions_for_dropdown():
    """Retourne (labels, values) pour un Dropdown Gradio.
       Labels rendus UNIQUES en suffixant l'ID tronqué."""
    sessions = _read_all_sessions()
    labels, values = [], []
    for rec in sessions:
        ts = rec.get("ts", 0)
        when = datetime.fromtimestamp(ts).strftime("%Y-%m-%d %H:%M")
        sid = rec.get("session_id", "")
        title = rec.get("title", sid)
        short = sid[:8] if sid else ""
        labels.append(f"{when} — {title} — ({short})")
        values.append(sid)
    if not labels:
        labels = ["(aucune sauvegarde)"]
        values = [""]
    return labels, values


def load_session(session_id: str):
    """Charge l'historique d'une session_id depuis le JSONL."""
    if not session_id:
        return []
    for rec in _read_all_sessions():
        if rec.get("session_id") == session_id:
            hist = []
            for turn in rec.get("history", []):
                hist.append((turn.get("user",""), turn.get("assistant","")))
            return hist
    return []

def delete_session(session_id: str, memory_path=MEMORY_PATH):
    """Supprime une session du JSONL ; renvoie True si supprimée."""
    if not os.path.exists(memory_path):
        return False
    kept = []
    removed = False
    with open(memory_path, "r", encoding="utf-8") as f:
        for line in f:
            try:
                rec = json.loads(line)
                if rec.get("session_id") == session_id:
                    removed = True
                    continue
                kept.append(rec)
            except Exception:
                kept.append(line)
    with open(memory_path, "w", encoding="utf-8") as f:
        for rec in kept:
            if isinstance(rec, str):
                f.write(rec.rstrip() + "\n")
            else:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    return removed

# ============================
# 7) UI Gradio multi-pages
# ============================
APP_CSS = """
:root{
  --tn-red:#e11d48;           /* rouge drapeau */
  --tn-red-600:#be123c;
  --tn-white:#ffffff;
  --olive:#2e7d32;            /* vert olivier */
  --olive-2:#3f8d45;
  --sand:#f7efe3;             /* sable saharien */
  --text:#15202b;
  --muted:#667085;
  --card:#ffffff;
  --border:#e9e9ef;
}

/* --------- Fond “Tunisie agricole” --------- */
body{
  background:
    radial-gradient(1200px 600px at 120% -10%, rgba(225,29,72,0.09), rgba(0,0,0,0) 60%),
    radial-gradient(800px 500px at -10% 110%, rgba(46,125,50,0.08), rgba(0,0,0,0) 60%),
    repeating-linear-gradient(135deg, rgba(247,239,227,0.6) 0 18px, rgba(247,239,227,0.75) 18px 36px),
    linear-gradient(180deg, #fff, #fff);
  font-family: Inter, ui-sans-serif, system-ui, -apple-system, "Segoe UI", Roboto, "Helvetica Neue", Arial, "Noto Sans";
  color: var(--text);
}

/* --------- Container global --------- */
.gradio-container{ max-width:1200px !important; }

/* --------- Header / Hero --------- */
.app-header{
  position:relative;
  display:flex; align-items:center; gap:14px;
  padding:16px 16px;
  margin-bottom:10px;
  border:1px solid var(--border);
  border-radius:16px;
  background:
    linear-gradient(135deg, rgba(46,125,50,0.08), rgba(225,29,72,0.08)),
    linear-gradient(0deg, #fff, #fff);
  box-shadow: 0 10px 20px rgba(0,0,0,0.04);
}
.brand-dot{ width:12px; height:12px; border-radius:50%; background:var(--tn-red); box-shadow:0 0 0 4px rgba(225,29,72,0.12); }
.brand-title{ font-weight:800; font-size:20px; color:var(--text); letter-spacing:0.2px; }
.app-sub{ color:var(--muted); font-size:13px; margin-left:auto; }

/* Badge Tunisie */
.tn-badge{
  display:inline-flex; align-items:center; gap:8px;
  padding:6px 10px; border-radius:999px;
  background:var(--tn-red); color:#fff; font-weight:700; font-size:12px;
  box-shadow:0 8px 24px rgba(225,29,72,0.25);
}

/* --------- Sidebar --------- */
.sidebar{
  background:var(--card);
  border:1px solid var(--border);
  border-radius:16px; padding:12px;
}
.sidebar h4, .sidebar .gr-markdown h4{ margin:6px 0 10px; font-weight:800; color:var(--olive); }
.sidebar .section-title{
  display:flex; align-items:center; gap:8px; font-weight:800; color:var(--olive);
}
.section-bar{ width:6px; height:16px; background:linear-gradient(180deg,var(--tn-red), var(--olive)); border-radius:4px; }

/* --------- Boutons / Inputs --------- */
.gr-button{
  background:linear-gradient(180deg, var(--olive), var(--olive-2)) !important;
  color:#fff !important; border:none !important; border-radius:12px !important;
}
.gr-button:hover{ filter:brightness(0.95); }
button:focus{ outline:2px solid rgba(225,29,72,0.35) !important; outline-offset:2px; }

textarea, input, select{ border-radius:12px !important; border:1px solid var(--border) !important; }
.gr-textbox textarea{ background:#fff !important; }

/* --------- Cards --------- */
.card, .gr-group, .gr-box, .gr-panel{
  background:var(--card);
  border:1px solid var(--border);
  border-radius:16px;
  padding:14px;
  box-shadow: 0 10px 30px rgba(0,0,0,0.03);
}

/* --------- Tableau --------- */
#table_box{
  max-height: 420px; overflow:auto; border-radius:16px;
  border:1px solid var(--border); background:var(--card); padding:6px;
}

/* --------- Titres Markdown --------- */
h3, .gr-markdown h3{ color:var(--olive); font-weight:800; }
.small{ color:var(--muted); font-size:12px; }

/* --------- Chat (bulles) --------- */
.gr-chatbot{ border-radius:16px; border:1px solid var(--border); background:#fff; }
.gr-chatbot .message{
  padding:10px 12px; border-radius:14px; border:1px solid var(--border);
  box-shadow:0 4px 10px rgba(0,0,0,0.02);
}
.gr-chatbot .message.user{
  background:linear-gradient(180deg, #fff, #fef7f9);
  border-color:rgba(225,29,72,0.25);
}
.gr-chatbot .message.bot{
  background:linear-gradient(180deg, #fff, #f3fbf5);
  border-color:rgba(46,125,50,0.25);
}

/* --------- CTA “Enregistrer & Rebuild” en style drapeau --------- */
button:has(> span:contains("Enregistrer")){
  background: linear-gradient(90deg, var(--tn-red) 0 40%, var(--tn-white) 40% 60%, var(--olive) 60% 100%) !important;
  color:var(--text) !important; font-weight:800 !important;
}

/* --------- Watermark étoile & croissant (SVG inline) --------- */
.page-watermark{
  position:fixed; right:18px; bottom:18px; width:96px; height:96px; opacity:0.18; pointer-events:none;
  background:
    url("data:image/svg+xml;utf8,\
    <svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 128 128'>\
      <circle cx='64' cy='64' r='60' fill='%23e11d48'/>\
      <path d='M70,64a22,22 0 1,1 -22,-22a20,20 0 1,0 0,44a22,22 0 1,1 22,-22z' fill='white'/>\
      <path d='M88 64l-10 3 6-8-6-8 10 3 4-9 4 9 10-3-6 8 6 8-10-3-4 9z' fill='white'/>\
    </svg>") center/contain no-repeat;
}
"""


with gr.Blocks(css=APP_CSS, theme=gr.themes.Soft()) as demo:
    # Header
    with gr.Row(elem_classes=["app-header"]):
        # gr.HTML('<div class="brand-dot"></div>')
        gr.HTML('<div class="tn-badge">🇹🇳 Tunisie • Agriculture</div>')
        gr.Markdown('<div class="brand-title">Smart Agriculture Risk & Insurance Assistant</div>')
        

    # States
    current_page = gr.State("Assistant")
    df_state = gr.State(df.copy())
    chat_history = gr.State([])  # list[(user, assistant)]
    session_id = gr.State(str(uuid.uuid4()))
    hist_map = gr.State({})


    with gr.Row():
        # Sidebar
        with gr.Column(scale=1, min_width=260, elem_classes=["sidebar"]):
            gr.Markdown("#### Navigation")
            btn_assistant = gr.Button("Assistant")
            btn_biblio = gr.Button("Bibliothèque")

            

            gr.Markdown("---")
            gr.Markdown("#### Historique")
            hist_refresh = gr.Button("Rafraîchir")
            hist_dropdown = gr.Dropdown(choices=["(aucune sauvegarde)"], value="",
                                        label="Sessions sauvegardées", interactive=True)
            with gr.Row():
                hist_load = gr.Button("Charger")
                hist_delete = gr.Button("Supprimer")
            hist_status = gr.Markdown(value="", visible=True)

        # Pages
        with gr.Column(scale=4, min_width=700):

            # --- Page Assistant (Chat)
            with gr.Group(visible=True) as page_assistant:
                with gr.Row():
                    with gr.Column(scale=3):
                        chatbot = gr.Chatbot(label="Session", height=420)
                        with gr.Row():
                            user_msg = gr.Textbox(
                                label="Votre message",
                                placeholder="Ex: Quels risques pour ma culture de blé dans le Nord cette semaine ?",
                                lines=2,
                            )
                        with gr.Row():
                            btn_send = gr.Button("Envoyer")
                            btn_new = gr.Button("Nouveau chat")
                            btn_save_mem = gr.Button("Sauvegarder la mémoire")

                gr.Markdown('<div class="small">Le modèle croise automatiquement la base locale (agri_search) et la météo actuelle (weather_now).</div>')

            # --- Page Bibliothèque (édition & météo)
            with gr.Group(visible=False) as page_biblio:
                with gr.Row():
                    with gr.Column(scale=2):
                        g_opts = ["—"] + sorted(list(df["Gouvernorat"].dropna().unique()))
                        c_opts = ["—"] + sorted(list(df["Culture"].dropna().unique()))
                        s_opts = ["—"] + sorted(list(df["Saison"].dropna().unique()))

                        sel_gouv = gr.Dropdown(g_opts, value="—", label="Gouvernorat")
                        sel_cult = gr.Dropdown(c_opts, value="—", label="Culture")
                        sel_sais = gr.Dropdown(s_opts, value="—", label="Saison")
                        btn_filter = gr.Button("Filtrer")
                        meteo_card = gr.Markdown(
                            value=f"### Météo actuelle — {df['Gouvernorat'].iloc[0]}\n{weather_now(str(df['Gouvernorat'].iloc[0]))}\n",
                            label="Météo actuelle"
                        )
                        btn_refresh_meteo = gr.Button("Rafraîchir météo")

                        gr.Markdown("---")
                        gr.Markdown("#### Dataset")
                        btn_addrow = gr.Button("Ajouter une ligne")
                        btn_save = gr.Button("Enregistrer & Rebuild")

                    with gr.Column(scale=5):
                        table = gr.Dataframe(
                            value=df_state.value,
                            label="Aperçu / Edition de la base agricole",
                            interactive=True,
                            wrap=True,
                            elem_id="table_box"
                        )

            # --------- NAV
            def show_assistant():
                return gr.update(visible=True), gr.update(visible=False)

            def show_biblio():
                return gr.update(visible=False), gr.update(visible=True)

            btn_assistant.click(show_assistant, outputs=[page_assistant, page_biblio])
            btn_biblio.click(show_biblio, outputs=[page_assistant, page_biblio])

          

            # --------- Assistant: actions chat
            def on_send(msg, history):
                try:
                    answer = agent_answer(msg, history or [])
                except Exception as e:
                    answer = f"Erreur agent: {e}"
                new_hist = (history or []) + [(msg, answer)]
                return new_hist, new_hist

            btn_send.click(
                on_send,
                inputs=[user_msg, chat_history],
                outputs=[chatbot, chat_history]
            )

            def on_new_chat():
                new_sid = str(uuid.uuid4())
                return [], [], new_sid, "Nouvelle session créée."

            btn_new.click(
                on_new_chat,
                outputs=[chatbot, chat_history, session_id, hist_status]  # <-- on met aussi à jour session_id
            )


            def on_save_memory(sess_id, history, mapping):
                if not history:
                    return gr.update(), "Aucune conversation à sauvegarder.", mapping, gr.update()
                save_memory(sess_id, history)
                labels, values = list_sessions_for_dropdown()
                new_map = dict(zip(labels, values))
                default = labels[0] if labels else ""
                return gr.update(), "Mémoire sauvegardée.", new_map, gr.update(choices=labels, value=default)

            btn_save_mem.click(
                on_save_memory,
                inputs=[session_id, chat_history, hist_map],
                outputs=[chatbot, hist_status, hist_map, hist_dropdown]
            )


      

            # --------- Historique: callbacks
            def on_hist_refresh():
                labels, values = list_sessions_for_dropdown()
                mapping = {labels[i]: values[i] for i in range(len(labels))}
                default = labels[0] if labels else ""
                # on renvoie: dropdown (choices+value), statut, et le mapping dans l'état
                return gr.update(choices=labels, value=default), "", mapping

            hist_refresh.click(on_hist_refresh, outputs=[hist_dropdown, hist_status, hist_map])

            def on_hist_load(drop_label, chatbot_state, chat_state, mapping):
                sess_id = (mapping or {}).get(drop_label, "")
                if not sess_id:
                    return chatbot_state, chat_state, "Aucune session chargée.", gr.update()
                hist = load_session(sess_id)
                if not hist:
                    return chatbot_state, chat_state, "Session introuvable.", gr.update()
                # On met à jour le session_id pour que les prochaines sauvegardes écrasent cette session
                return hist, hist, f"Session chargée ({sess_id})", sess_id

            hist_load.click(
                on_hist_load,
                inputs=[hist_dropdown, chatbot, chat_history, hist_map],
                outputs=[chatbot, chat_history, hist_status, session_id]  # <-- session_id mis à jour
            )



            def on_hist_delete(drop_label, mapping):
                sess_id = (mapping or {}).get(drop_label, "")
                if not sess_id:
                    return gr.update(), "Aucune session sélectionnée."
                ok = delete_session(sess_id)
                if ok:
                    # rafraîchir le dropdown + mapping
                    labels, values = list_sessions_for_dropdown()
                    new_map = {labels[i]: values[i] for i in range(len(labels))}
                    default = labels[0] if labels else ""
                    return (
                        gr.update(choices=labels, value=default), 
                        f"Session supprimée 🗑️ ({sess_id})",
                        new_map
                    )
                else:
                    return gr.update(), "Suppression impossible (introuvable).", mapping

            hist_delete.click(
                on_hist_delete,
                inputs=[hist_dropdown, hist_map],
                outputs=[hist_dropdown, hist_status, hist_map]
            )


            # --------- Bibliothèque: filtre tableau
            def do_filter(g, c, s):
                df2 = df_state.value.copy()
                if g and g != "—":
                    df2 = df2[df2["Gouvernorat"] == g]
                if c and c != "—":
                    df2 = df2[df2["Culture"] == c]
                if s and s != "—":
                    df2 = df2[df2["Saison"] == s]
                return df2

            btn_filter.click(do_filter, inputs=[sel_gouv, sel_cult, sel_sais], outputs=table)

            def do_meteo(g):
                g_show = g if (g and g != "—") else str(df_state.value["Gouvernorat"].iloc[0])
                return f"### Météo actuelle — {g_show}\n{weather_now(g_show)}\n"

            btn_refresh_meteo.click(do_meteo, inputs=sel_gouv, outputs=meteo_card)

            # --------- Bibliothèque: ajouter/enregistrer
            def add_row(cur_df):
                df2 = pd.DataFrame(cur_df)
                empty = {
                    "Région": "", "Gouvernorat": "", "Culture": "", "Saison": "",
                    "Surface_Cultivee_Ha": 0, "Rendement_Historique_T_Ha": 0.0,
                    "Maladies_Risque": "", "Resistance_Secheresse": "",
                    "Notes": "", "Source": ""
                }
                df2 = pd.concat([df2, pd.DataFrame([empty])], ignore_index=True)
                return df2, df2

            btn_addrow.click(add_row, inputs=table, outputs=[table, df_state])

            def save_and_rebuild(cur_df):
                df2 = pd.DataFrame(cur_df)
                df2 = normalize_columns(df2)
                df2.to_excel(EXCEL_PATH, index=False)
                # rebuild index
                global df
                df = df2.copy()
                build_index(df)
                # refresh dropdowns
                g_opts = ["—"] + sorted(list(df["Gouvernorat"].dropna().unique()))
                c_opts = ["—"] + sorted(list(df["Culture"].dropna().unique()))
                s_opts = ["—"] + sorted(list(df["Saison"].dropna().unique()))
                return (
                    df2,                                 # refresh table
                    gr.update(choices=g_opts),           # sel_gouv
                    gr.update(choices=c_opts),           # sel_cult
                    gr.update(choices=s_opts),           # sel_sais
                    "Données enregistrées et index reconstruit"
                )

            status_box = gr.Textbox(label="", interactive=False)
            btn_save.click(
                save_and_rebuild,
                inputs=table,
                outputs=[table, sel_gouv, sel_cult, sel_sais, status_box]
            )

# Lancement
if __name__ == "__main__":
    demo.launch(share=True, inline=False)
