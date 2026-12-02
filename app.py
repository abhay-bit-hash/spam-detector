import streamlit as st
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
import joblib
import os

st.set_page_config(page_title="Spam Shield AI", page_icon="📧", layout="centered")

MODEL_FILE = "spam_model.pkl"

@st.cache_resource
def get_or_train_spam_model():
    if os.path.exists(MODEL_FILE):
        try:
            return joblib.load(MODEL_FILE)
        except Exception:
            pass

    # Benchmark text dataset for spam/ham classification
    data = [
        ("Hey, are we still meeting for lunch today?", 0),
        ("Can you please send me the notes from yesterday's class?", 0),
        ("Don't forget the assignment submission deadline tomorrow.", 0),
        ("Call me when you get home.", 0),
        ("The project code has been pushed to the repository.", 0),
        ("Are you coming to the lab this afternoon?", 0),
        ("Let's review the presentation slides before the viva.", 0),
        ("Congratulations! You've won a $1,000 Walmart gift card. Click here to claim.", 1),
        ("URGENT! Your account has been suspended. Verify your identity now: bit.ly/fake-link", 1),
        ("WINNER! As a valued customer you have been selected to receive a free vacation.", 1),
        ("Get rich quick with guaranteed daily returns! Deposit now to start.", 1),
        ("Claim your free bonus spins now. Limited time offer, text YES to 8888.", 1),
        ("You have won a lottery ticket prize worth $50,000. Send bank details.", 1),
        ("Exclusive loan offer pre-approved for your account with 0% interest.", 1)
    ]
    df = pd.DataFrame(data, columns=["text", "label"])

    pipeline = Pipeline([
        ('tfidf', TfidfVectorizer(stop_words='english', lowercase=True)),
        ('nb', MultinomialNB())
    ])
    pipeline.fit(df["text"], df["label"])
    joblib.dump(pipeline, MODEL_FILE)
    return pipeline

model = get_or_train_spam_model()

st.title("📧 Spam Shield AI")
st.caption("Natural Language Processing (NLP) text classifier powered by Multinomial Naive Bayes")

st.markdown("Enter any email subject line or SMS message below to classify it:")
user_text = st.text_area("Message Content", height=120, placeholder="Paste your email or SMS message here...")

if st.button("Analyze Message", type="primary", use_container_width=True):
    if not user_text.strip():
        st.warning("Please type or paste a message first.")
    else:
        pred = model.predict([user_text])[0]
        prob = model.predict_proba([user_text])[0]
        spam_prob = round(prob[1] * 100, 1)

        st.divider()
        c1, c2 = st.columns(2)
        with c1:
            if pred == 1:
                st.error("### 🚨 Detected as SPAM")
                st.write("This message matches patterns commonly found in phishing or unsolicited promotional content.")
            else:
                st.success("### ✅ Detected as HAM (Legitimate)")
                st.write("This message appears normal and safe.")
        with c2:
            st.metric("Spam Probability Index", f"{spam_prob}%")
            st.progress(spam_prob / 100.0)