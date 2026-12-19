import os, json
import numpy as np, pandas as pd, streamlit as st
from google import genai
from google.genai import types
from sentence_transformers import SentenceTransformer
import intent_core as core

st.set_page_config(page_title="مصنّف نوايا الأسئلة العربية", page_icon="🧭", layout="centered")
st.markdown("<style>.stApp{direction:rtl;} textarea{direction:rtl;text-align:right;}</style>",
            unsafe_allow_html=True)

HERE = os.path.dirname(os.path.abspath(__file__))
CFG = json.load(open(os.path.join(HERE, "config.json"), encoding="utf-8"))


@st.cache_resource(show_spinner="جاري تحميل النماذج...")
def load_resources():
    pool = pd.read_csv(os.path.join(HERE, "pool.csv"))
    emb = np.load(os.path.join(HERE, "pool_emb.npy"))
    enc = SentenceTransformer(CFG["embed_model"])
    ret = core.Retriever(pool.QuestionText, pool.Intent, emb, CFG["alpha"])
    return enc, ret


def get_client():
    key = os.environ.get("GEMINI_API_KEY")
    if not key:
        try:
            key = st.secrets["GEMINI_API_KEY"]
        except Exception:
            key = None
    if not key:
        st.error("مفتاح GEMINI_API_KEY غير مضبوط في Secrets.")
        st.stop()
    return genai.Client(api_key=key)


def classify(client, question):
    enc, ret = load_resources()
    q_emb = core.embed(enc, [question])
    neigh = ret.topk([question], q_emb, CFG["k"], exclude_self=False)[0]
    user = core.build_user_block(1, question, neigh) + "\n\nأعد عنصراً واحداً id=1."
    resp = client.models.generate_content(
        model=CFG["model"], contents=user,
        config=types.GenerateContentConfig(
            system_instruction=CFG["system_prompt"], temperature=0,
            response_mime_type="application/json", response_schema=core.SCHEMA))
    item = json.loads(resp.text)[0]
    return item["intent"], item["explanation"], neigh


def answer(client, question, intent):
    resp = client.models.generate_content(
        model=CFG["model"], contents=question,
        config=types.GenerateContentConfig(
            system_instruction=core.answer_system_prompt(intent), temperature=0.3))
    return resp.text


st.title(" مصنّف نوايا الأسئلة العربية 🧭")
st.caption("اكتب سؤالاً بالعربية وسيحدد النظام الغرض منه.")

question = st.text_area("السؤال", height=100, placeholder="مثال: لماذا تتكون السحب؟")
want_answer = st.checkbox("أجب عن السؤال أيضاً (اختياري)", value=False)

if st.button("حلّل", type="primary") and question.strip():
    client = get_client()
    try:
        with st.spinner("جاري التحليل..."):
            intent, why, neigh = classify(client, question.strip())
        st.success(f"النية: **{intent}**")
        st.write("**التفسير:**", why)
        with st.expander("أمثلة مشابهة استُخدمت كمرجع"):
            for q, y, _ in reversed(neigh[-5:]):
                st.write(f"- {q}  →  **{y}**")
        if want_answer:
            with st.spinner("جاري توليد الإجابة..."):
                st.markdown("### الإجابة")
                st.markdown(answer(client, question.strip(), intent))
    except Exception as e:
        st.error(f"حدث خطأ: {str(e)[:200]}")
