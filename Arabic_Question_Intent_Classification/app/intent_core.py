"""intent_core.py - shared logic for the notebook and the web app."""
import re
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

LABELS = ["إعراب", "اختيار", "استدلال", "اقتراح", "تخطيط", "ترتيب", "تعريف",
          "تفسير", "تنبؤ", "حساب", "رأي", "شرح", "معلوماتي", "مقارنة"]

_DIAC = re.compile("[\u064B-\u0652\u0670\u0640]")


def norm_ar(s):
    s = _DIAC.sub("", str(s))
    s = re.sub("[إأآ]", "ا", s).replace("ى", "ي").replace("ة", "ه")
    return re.sub(r"\s+", " ", s).strip()


def embed(model, texts, batch_size=64):
    return model.encode(["query: " + norm_ar(t) for t in texts],
                        normalize_embeddings=True, batch_size=batch_size,
                        show_progress_bar=len(texts) > 200)


DEFINITIONS = """التصنيفات المتاحة (14 نية):
- معلوماتي: سؤال عن معلومة أو حقيقة محددة (من، ما، متى، أين، كم، ما هي استخدامات/خصائص...). هي النية الأكثر شيوعاً.
- تفسير: يسأل عن السبب أو العلة (لماذا، ما سبب، لمَ).
- شرح: يطلب شرح آلية أو عملية أو وصف كيفية حدوث شيء (اشرح، كيف...)، وقد تكون جملة خبرية تحتاج توضيحاً.
- تعريف: يطلب تعريف مفهوم أو مصطلح (ما هو، عرّف، ماذا يعني).
- رأي: يطلب رأياً أو شعوراً أو موقفاً شخصياً، أو سيناريو خيالياً/افتراضياً (أعرب عن مشاعرك، ماذا لو، إذا كان بإمكانك).
- اقتراح: يطلب حلاً أو توصية أو طريقة للتحسين أو بيان الأهمية والدور (كيف يمكن تحسين، ما أهمية، بمَ يمكن، ما الحلول).
- مقارنة: يطلب التمييز أو بيان الفرق أو المقارنة (ميّز بين، ما الفرق، بمَ تتميز كذا عن كذا).
- اختيار: سؤال إجابته نعم/لا (هل، أ...؟) أو اختيار بين بدائل (أيهما).
- حساب: يطلب عملية حسابية أو رقمية (احسب...).
- تخطيط: يتعلق بالأهداف والاتجاهات والطموحات والخطط (إلامَ تهدف/تتجه/تتطلع).
- تنبؤ: يسأل عن نتيجة أو أثر مستقبلي محتمل (إلامَ قد يؤدي استمرار...، ما الذي قد يحدث).
- استدلال: يطلب استنتاجاً من معطيات أو تحليل أثر (استنتج...).
- إعراب: يطلب إعراب كلمة أو جملة نحوياً (اعرب...).
- ترتيب: يطلب ترتيب كلمات أو عناصر (رتّب...)."""

OUTPUT_RULES = """
القواعد:
- لكل سؤال في الطلب أعد عنصراً واحداً يحمل رقمه id.
- explanation: جملة عربية قصيرة (سطر واحد) تبرر الاختيار، اكتبها قبل تحديد intent.
- intent: نية واحدة فقط من القائمة بالضبط.
- أعد JSON فقط."""

SYS_ZS = ("أنت خبير في تصنيف نوايا الأسئلة العربية (Modern Standard Arabic). "
          "صنّف كل سؤال إلى النية الأنسب.\n\n" + DEFINITIONS + "\n" + OUTPUT_RULES)

SYS_DYN = ("أنت خبير في تصنيف نوايا الأسئلة العربية (Modern Standard Arabic). "
           "صنّف كل سؤال إلى النية الأنسب.\n\n" + DEFINITIONS + "\n\n"
           "تنبيه مهم: تصنيفات هذه المجموعة تتبع عُرفاً خاصاً أحياناً لا يطابق المعنى الحرفي. "
           "مع كل سؤال ستجد أمثلة مشابهة مصنفة يدوياً (الأكثر شبهاً في آخر القائمة). "
           "تعلّم نمط التصنيف منها، وإذا تعارض حدسك مع الأمثلة الأقرب شبهاً فاتبع الأمثلة.\n"
           + OUTPUT_RULES)

SCHEMA = {
    "type": "ARRAY",
    "items": {
        "type": "OBJECT",
        "properties": {
            "id": {"type": "INTEGER"},
            "explanation": {"type": "STRING"},
            "intent": {"type": "STRING", "enum": LABELS},
        },
        "required": ["id", "explanation", "intent"],
        "propertyOrdering": ["id", "explanation", "intent"],
    },
}


def format_examples(examples):
    if not examples:
        return ""
    return "\n".join(f'"{q}" => {y}' for q, y, _ in examples)


def build_user_block(i, question, examples=None):
    parts = [f"### السؤال رقم {i}"]
    if examples:
        parts.append("أمثلة مصنفة مشابهة (الأكثر شبهاً في الآخر):")
        parts += [f'- "{q}" => {y}' for q, y, _ in examples]
    parts.append(f'السؤال المطلوب تصنيفه: "{question}"')
    return "\n".join(parts)


class Retriever:
    """Hybrid retrieval: alpha * semantic + (1-alpha) * char-TF-IDF."""

    def __init__(self, texts, labels, emb, alpha=0.7):
        self.texts = list(texts)
        self.labels = list(labels)
        self.emb = np.asarray(emb)
        self.alpha = alpha
        self.tfidf = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5),
                                     min_df=2, sublinear_tf=True)
        self.T = self.tfidf.fit_transform([norm_ar(t) for t in self.texts])
        self.by_text = {}
        for i, t in enumerate(self.texts):
            self.by_text.setdefault(t, []).append(i)

    def sims(self, q_texts, q_emb):
        Tq = self.tfidf.transform([norm_ar(t) for t in q_texts])
        lex = (Tq @ self.T.T).toarray()
        sem = np.asarray(q_emb) @ self.emb.T
        return self.alpha * sem + (1 - self.alpha) * lex

    def topk(self, q_texts, q_emb, k, exclude_self=True):
        S = self.sims(q_texts, q_emb)
        if exclude_self:
            for r, t in enumerate(q_texts):
                for j in self.by_text.get(t, []):
                    S[r, j] = -1.0
        idx = np.argsort(-S, axis=1)[:, :k]
        # least similar first, most similar last
        return [[(self.texts[j], self.labels[j], float(S[r, j])) for j in idx[r][::-1]]
                for r in range(len(q_texts))]


ANSWER_STYLE = {
    "تعريف": "عرّف المفهوم بإيجاز ودقة في جملتين إلى ثلاث.",
    "تفسير": "اذكر الأسباب الرئيسية بوضوح في نقاط قصيرة.",
    "شرح": "اشرح الفكرة أو الآلية خطوة بخطوة بلغة مبسطة.",
    "مقارنة": "قارن بين العنصرين في جدول Markdown من عمودين مع خلاصة قصيرة.",
    "حساب": "حل المسألة بخطوات واضحة مع كتابة القانون المستخدم والنتيجة النهائية.",
    "إعراب": "أعرب كل كلمة إعراباً مفصلاً في سطر مستقل.",
    "ترتيب": "رتّب الكلمات لتكوين جملة صحيحة ثم اذكر الجملة النهائية.",
    "اختيار": "ابدأ بالإجابة المباشرة (نعم/لا أو الخيار) ثم تبرير موجز.",
    "رأي": "قدّم رأياً متوازناً ومختصراً مع توضيح أنه وجهة نظر.",
    "اقتراح": "قدّم اقتراحات عملية في قائمة مرقمة.",
    "تخطيط": "قدّم أهدافاً أو خطوات تخطيط واضحة ومرتبة.",
    "تنبؤ": "اذكر النتائج المحتملة مع التنبيه إلى أنها توقعات غير مؤكدة.",
    "استدلال": "اعرض خطوات الاستنتاج المنطقي ثم الخلاصة.",
    "معلوماتي": "أجب بدقة وإيجاز بمعلومة واضحة.",
}


def answer_system_prompt(intent):
    style = ANSWER_STYLE.get(intent, "أجب بإيجاز ودقة.")
    return ("أنت مساعد عربي دقيق وموجز. أجب بالعربية الفصحى المبسطة. "
            f"نوع السؤال: {intent}. أسلوب الإجابة: {style} "
            "إذا لم تكن متأكداً من معلومة فاذكر ذلك صراحة ولا تخترع حقائق.")
