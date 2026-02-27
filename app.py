import streamlit as st
import pandas as pd
import nltk
import string
import time
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from nltk.corpus import stopwords

nltk.download('stopwords')

# ---------------- UI ANIMATION ----------------
st.markdown("""
<style>
body {
    background: linear-gradient(135deg, #0f2027, #203a43, #2c5364);
}

.title {
    text-align:center;
    font-size:55px;
    font-weight:bold;
    color:white;
    animation: glow 2s infinite alternate;
}

@keyframes glow {
    from { text-shadow: 0 0 10px #00c6ff; }
    to { text-shadow: 0 0 30px #ff4b2b; }
}

.stButton>button {
    background: linear-gradient(90deg,#ff416c,#ff4b2b);
    color:white;
    border-radius: 12px;
    height: 3em;
    width: 100%;
    font-size:18px;
}
</style>
""", unsafe_allow_html=True)

# ---------------- DATA ----------------

data = pd.read_csv("data.csv")
stop_words = set(stopwords.words('english'))

def preprocess(text):
    text = text.lower()
    text = "".join([char for char in text if char not in string.punctuation])
    words = text.split()
    words = [word for word in words if word not in stop_words]
    return " ".join(words)

data['clean'] = data['text'].apply(preprocess)

vectorizer = TfidfVectorizer()
X = vectorizer.fit_transform(data['clean'])
y = data['label']

model = LogisticRegression()
model.fit(X,y)

harsh_words = ["kill","stupid","worthless","idiot","dumb","loser","moron","hate","useless"]

# ---------------- HISTORY ----------------
try:
    history = pd.read_csv("history.csv")
except:
    history = pd.DataFrame(columns=["Text","Bullying %"])

# ---------------- UI ----------------

st.markdown("<div class='title'>🚨 Bullying Intelligence Dashboard</div>", unsafe_allow_html=True)

user_input = st.text_area("Enter Text")

if st.button("Analyze"):
    
    progress = st.progress(0)
    for i in range(100):
        time.sleep(0.01)
        progress.progress(i+1)

    clean = preprocess(user_input)
    vec = vectorizer.transform([clean])
    prediction = model.predict(vec)[0]

    score = 0
    words = user_input.lower().split()
    for w in words:
        if w in harsh_words:
            score += 1

    percent = min((score/3)*100,100)

    st.subheader("Bullying Percentage")
    st.progress(percent/100)

    if percent < 30:
        st.success(f"Safe Level: {percent:.2f}%")
    elif percent < 70:
        st.warning(f"Moderate Bullying: {percent:.2f}%")
    else:
        st.error(f"High Bullying: {percent:.2f}%")

    new_row = {"Text":user_input,"Bullying %":percent}
    history = pd.concat([history,pd.DataFrame([new_row])])
    history.to_csv("history.csv",index=False)

# ---------------- DASHBOARD ----------------

st.subheader("📊 Dashboard")

col1,col2 = st.columns(2)

col1.metric("Total Checks", len(history))
col2.metric("Avg Bullying %", round(history["Bullying %"].mean() if len(history)>0 else 0,2))

st.subheader("📜 History")
st.dataframe(history)