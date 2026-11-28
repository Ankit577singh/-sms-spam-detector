import streamlit as st
import pickle
import string
from nltk.corpus import stopwords
import nltk
from nltk.stem.porter import PorterStemmer

for _pkg in ('stopwords', 'punkt', 'punkt_tab'):
    nltk.download(_pkg, quiet=True)

ps = PorterStemmer()


def transform_text(text):
    text = text.lower()
    text = nltk.word_tokenize(text)

    y = []
    for i in text:
        if i.isalnum():
            y.append(i)

    text = y[:]
    y.clear()

    for i in text:
        if i not in stopwords.words('english') and i not in string.punctuation:
            y.append(i)

    text = y[:]
    y.clear()

    for i in text:
        y.append(ps.stem(i))

    return " ".join(y)

tfidf = pickle.load(open('vectorizer.pkl','rb'))
model = pickle.load(open('model.pkl','rb'))

st.set_page_config(page_title="Email/SMS Spam Classifier", page_icon="🛡️")

st.markdown("""
<style>
#MainMenu, header, footer {visibility: hidden;}
.stApp {
    background: radial-gradient(circle at 0% 0%, #2a1568 0%, #0b0716 35%, #07050f 100%);
    color: #fff;
}
.block-container {
    max-width: 760px !important;
    margin-top: 150px;
    padding: 2.5rem 2.5rem 2.5rem !important;
    background: rgba(255,255,255,0.03);
    border: 1px solid rgba(139,92,246,0.35);
    border-radius: 24px;
    box-shadow: 0 0 60px rgba(124,58,237,0.18);
    backdrop-filter: blur(10px);
    position: relative;
}
.hero-icon {
    position: absolute; top: -130px; left: 50%; transform: translateX(-50%);
    width: 220px; filter: drop-shadow(0 0 30px rgba(139,92,246,0.7));
}
.title { text-align:center; font-size:2.6rem; font-weight:800; margin:0.5rem 0 0; }
.title span { color:#a855f7; }
.subtitle { text-align:center; color:#b8b3cc; margin:0.4rem 0 1.5rem; padding-bottom:1rem;
    border-bottom: 1px solid; border-image: linear-gradient(90deg, transparent, #7c3aed, transparent) 1; }
.stTextArea label p { font-weight:600; color:#fff; }
.stTextArea textarea {
    background:#0d0b16 !important; color:#fff !important; min-height:120px;
    border:1px solid #7c3aed !important; border-radius:12px !important;
}
.stTextArea textarea::placeholder { color:#7d7894; }
.stButton > button {
    background: linear-gradient(90deg, #6d28d9, #a855f7); color:#fff; border:none;
    border-radius:12px; padding:0.6rem 1.6rem; font-weight:600;
    box-shadow: 0 0 20px rgba(139,92,246,0.5);
}
.stButton > button:hover { color:#fff; filter:brightness(1.15); border:none; }
.result { text-align:center; margin-top:1.5rem; padding:1rem; border-radius:14px;
    font-size:1.8rem; font-weight:700; }
.result.spam { background:rgba(239,68,68,0.12); border:1px solid #ef4444; color:#f87171; }
.result.ham  { background:rgba(34,197,94,0.12); border:1px solid #22c55e; color:#4ade80; }
</style>

<svg class="hero-icon" viewBox="0 0 220 140" xmlns="http://www.w3.org/2000/svg">
  <defs>
    <linearGradient id="g1" x1="0" y1="0" x2="1" y2="1">
      <stop offset="0" stop-color="#e0d7ff"/><stop offset="1" stop-color="#8b6cf0"/>
    </linearGradient>
    <linearGradient id="g2" x1="0" y1="0" x2="1" y2="1">
      <stop offset="0" stop-color="#7c3aed"/><stop offset="1" stop-color="#3b1a8f"/>
    </linearGradient>
  </defs>
  <rect x="30" y="25" width="120" height="85" rx="10" fill="url(#g1)"/>
  <path d="M30 35 L90 80 L150 35" fill="none" stroke="#6d4fd6" stroke-width="5" stroke-linejoin="round"/>
  <path d="M135 55 L175 68 V95 C175 112 160 122 135 132 C110 122 95 112 95 95 V68 Z"
        fill="url(#g2)" stroke="#a78bfa" stroke-width="3"/>
  <path d="M118 92 L131 105 L155 80" fill="none" stroke="#fff" stroke-width="7"
        stroke-linecap="round" stroke-linejoin="round"/>
  <path d="M190 30 L215 10 L205 40 Z" fill="#8b6cf0"/>
</svg>

<div class="title">Email/SMS <span>Spam</span> Classifier</div>
<div class="subtitle">Enter the message below to check if it's Spam or Not Spam</div>
""", unsafe_allow_html=True)

input_sms = st.text_area("💬 Enter the message",
                         placeholder="Type your email or SMS message here...")

if st.button('Predict  →'):

    # 1. preprocess
    transformed_sms = transform_text(input_sms)
    # 2. vectorize
    vector_input = tfidf.transform([transformed_sms])
    # 3. predict
    result = model.predict(vector_input)[0]
    # 4. Display
    if result == 1:
        st.markdown('<div class="result spam">🚫 Spam</div>', unsafe_allow_html=True)
    else:
        st.markdown('<div class="result ham">✅ Not Spam</div>', unsafe_allow_html=True)
