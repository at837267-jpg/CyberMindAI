
import streamlit as st
import streamlit.components.v1 as components
import joblib
import pandas as pd
import re
import ipaddress
import json

from pathlib import Path
from urllib.parse import urlparse
from google import genai
from google.genai import types


# ==========================================
# 1. PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="CyberMind AI",
    page_icon="🛡️",
    layout="wide"
)

BASE_DIR = Path(__file__).resolve().parent

MODEL_DIR = BASE_DIR / "models"

if not (MODEL_DIR / "email_model_improved.pkl").exists():
    if (BASE_DIR / "email_model_improved.pkl").exists():
        MODEL_DIR = BASE_DIR
    elif (BASE_DIR / "models" / "models" / "email_model_improved.pkl").exists():
        MODEL_DIR = BASE_DIR / "models" / "models"

GEMINI_MODEL = "gemini-3.5-flash-lite"


# ==========================================
# 2. LOAD TRAINED ML MODELS
# ==========================================

@st.cache_resource
def load_email_model():

    path = MODEL_DIR / "email_model_improved.pkl"

    if path.exists():
        return joblib.load(path)

    return None


@st.cache_resource
def load_url_model():

    path = MODEL_DIR / "url_model.pkl"

    if path.exists():
        return joblib.load(path)

    return None


email_model = load_email_model()
url_model = load_url_model()


# ==========================================
# 3. GEMINI CLIENT
# ==========================================

@st.cache_resource
def get_gemini_client():

    api_key = (
        st.secrets.get("GEMINI_API_KEY")
        or st.secrets.get("GOOGLE_API_KEY")
    )

    if not api_key:
        return None

    return genai.Client(api_key=api_key)


def ask_gemini(question):

    client = get_gemini_client()

    if client is None:
        raise ValueError(
            "Gemini API key not found in secrets.toml"
        )

    prompt = f"""
You are CyberMind AI, a cybersecurity education assistant.

Answer in the same language as the user's question.
Keep the answer clear, useful and beginner-friendly.
Focus on defensive cybersecurity and digital safety.

User question:
{question}
"""

    response = client.models.generate_content(
        model=GEMINI_MODEL,
        contents=prompt
    )

    return response.text or "No response received."


# ==========================================
# 4. URL FEATURE EXTRACTION
# ==========================================

def extract_url_features(url, model):

    parsed = urlparse(
        url if "://" in url else "http://" + url
    )

    domain = parsed.netloc.split("@")[-1].split(":")[0]

    try:
        ipaddress.ip_address(domain)
        is_ip = 1
    except ValueError:
        is_ip = 0

    obfuscated = re.findall(
        r"%[0-9a-fA-F]{2}",
        url
    )

    letters = sum(c.isalpha() for c in url)
    digits = sum(c.isdigit() for c in url)
    special = sum(not c.isalnum() for c in url)

    values = {
        "URLLength": len(url),
        "DomainLength": len(domain),
        "IsDomainIP": is_ip,
        "TLDLength": (
            len(domain.split(".")[-1])
            if "." in domain else 0
        ),
        "NoOfSubDomain": max(
            0, len(domain.split(".")) - 2
        ),
        "HasObfuscation": int(bool(obfuscated)),
        "NoOfObfuscatedChar": len(obfuscated),
        "ObfuscationRatio": len(obfuscated) / max(len(url), 1),
        "NoOfLettersInURL": letters,
        "LetterRatioInURL": letters / max(len(url), 1),
        "NoOfDigitsInURL": digits,
        "DigitRatioInURL": digits / max(len(url), 1),
        "NoOfEqualsInURL": url.count("="),
        "NoOfQMarkInURL": url.count("?"),
        "NoOfAmpersandInURL": url.count("&"),
        "NoOfOtherSpecialCharsInURL": special,
        "SpacialCharRatioInURL": special / max(len(url), 1),
        "IsHTTPS": int(parsed.scheme == "https")
    }

    columns = list(model.feature_names_in_)

    return pd.DataFrame(
        [[values.get(col, 0) for col in columns]],
        columns=columns
    )


# ==========================================
# 5. SIDEBAR NAVIGATION
# ==========================================

st.sidebar.title("🛡️ CyberMind AI")

menu = st.sidebar.radio(
    "Navigation",
    [
        "Home",
        "Email Threat Detector",
        "URL Safety Scanner",
        "CyberMind AI Text Assistant",
        "CyberMind AI Voice Assistant",
        "Cyber Awareness"
    ]
)


# ==========================================
# 6. HOME
# ==========================================

if menu == "Home":

    st.title("🛡️ CyberMind AI")

    st.subheader(
        "AI-Powered Cybersecurity & Digital Safety Platform"
    )

    st.write(
        "CyberMind AI helps users understand cyber threats, "
        "analyze suspicious emails and URLs, and learn digital safety."
    )

    st.divider()

    col1, col2 = st.columns(2)

    with col1:

        st.info(
            "📧 Email Threat Detector\n\n"
            "Analyze suspicious email messages."
        )

        st.info(
            "🤖 CyberMind AI Text Assistant\n\n"
            "Ask cybersecurity questions."
        )

        st.info(
            "📚 Cyber Awareness\n\n"
            "Learn online safety practices."
        )

    with col2:

        st.info(
            "🔗 URL Safety Scanner\n\n"
            "Check suspicious website links."
        )

        st.info(
            "🎙️ CyberMind AI Voice Assistant\n\n"
            "Ask questions using your voice."
        )


# ==========================================
# 7. EMAIL THREAT DETECTOR
# ==========================================

elif menu == "Email Threat Detector":

    st.title("📧 Email Threat Detector")

    st.write(
        "Check whether an email looks safe or suspicious."
    )

    email_text = st.text_area(
        "Paste Email Content",
        height=180,
        placeholder="Enter email message here..."
    )

    if st.button("Analyze Email"):

        if not email_text.strip():

            st.warning("Please enter email content.")

        elif email_model is None:

            st.error(
                "Email model not found. Check models folder."
            )

        else:

            try:

                prediction = email_model.predict(
                    [email_text]
                )[0]

                label = str(prediction).lower()

                st.subheader("Detection Result")

                if "phishing" in label:

                    st.error(
                        "⚠️ Potential Phishing Email"
                    )

                else:

                    st.success(
                        "✅ Likely Safe Email"
                    )

                if hasattr(email_model, "predict_proba"):

                    probabilities = email_model.predict_proba(
                        [email_text]
                    )[0]

                    confidence = max(probabilities) * 100

                    st.metric(
                        "Model Confidence",
                        f"{confidence:.2f}%"
                    )

                st.caption(
                    "ML prediction is not a guarantee. "
                    "Always verify suspicious messages."
                )

            except Exception as e:

                st.error(f"Email analysis error: {e}")


# ==========================================
# 8. URL SAFETY SCANNER
# ==========================================

elif menu == "URL Safety Scanner":

    st.title("🔗 URL Safety Scanner")

    st.write(
        "Analyze a URL for possible phishing indicators."
    )

    url_text = st.text_input(
        "Enter Website URL",
        placeholder="https://example.com"
    )

    if st.button("Analyze URL"):

        if not url_text.strip():

            st.warning("Please enter a URL.")

        elif url_model is None:

            st.error(
                "URL model not found. Check models/url_model.pkl"
            )

        else:

            try:

                clean_url = url_text.strip()

                parsed = urlparse(
                    clean_url if "://" in clean_url
                    else "http://" + clean_url
                )

                if not parsed.netloc or " " in clean_url:

                    st.warning("Please enter a valid URL.")

                else:

                    if hasattr(url_model, "feature_names_in_"):

                        features = extract_url_features(
                            clean_url,
                            url_model
                        )

                        prediction = int(
                            url_model.predict(features)[0]
                        )

                    else:

                        prediction = int(
                            url_model.predict([clean_url])[0]
                        )

                    st.subheader("Detection Result")

                    if prediction == 0:

                        st.error(
                            "⚠️ Suspicious / Phishing URL"
                        )

                    elif prediction == 1:

                        st.success(
                            "✅ Likely Legitimate URL"
                        )

                    else:

                        st.warning(
                            f"Unknown prediction: {prediction}"
                        )

                    st.caption(
                        "A legitimate prediction does not guarantee "
                        "that a website is trustworthy."
                    )

            except Exception as e:

                st.error(f"URL analysis error: {e}")


# ==========================================
# 9. CYBERMIND AI TEXT ASSISTANT
# ==========================================

elif menu == "CyberMind AI Text Assistant":

    st.title("🤖 CyberMind AI Text Assistant")

    st.write(
        "Ask questions about cybersecurity and digital safety."
    )

    question = st.text_area(
        "Enter Your Question",
        placeholder="Example: What is phishing?"
    )

    if st.button("Ask CyberMind AI"):

        if not question.strip():

            st.warning("Please enter your question.")

        else:

            try:

                with st.spinner("CyberMind AI is thinking..."):

                    answer = ask_gemini(question)

                st.subheader("AI Response")

                st.write(answer)

            except Exception as e:

                st.error(f"AI error: {e}")


# ==========================================
# 10. CYBERMIND AI VOICE ASSISTANT
# ==========================================

elif menu == "CyberMind AI Voice Assistant":

    st.title("🎙️ CyberMind AI Voice Assistant")

    st.write(
        "Record your question and get an AI response."
    )

    audio_file = st.audio_input(
        "Record Your Question"
    )

    if audio_file is not None:

        if st.button("Analyze Voice"):

            client = get_gemini_client()

            if client is None:

                st.error("Gemini API key not found.")

            else:

                try:

                    with st.spinner(
                        "Listening and generating response..."
                    ):

                        audio_part = types.Part.from_bytes(
                            data=audio_file.getvalue(),
                            mime_type=audio_file.type or "audio/wav"
                        )

                        response = client.models.generate_content(
                            model=GEMINI_MODEL,
                            contents=[
                                (
                                    "Understand the user's spoken question. "
                                    "Reply in the same language as the speaker. "
                                    "Give a clear, short and safe cybersecurity answer."
                                ),
                                audio_part
                            ]
                        )

                        answer = (
                            response.text or "No response received."
                        )

                    st.subheader("CyberMind AI Response")

                    st.write(answer)

                    # Browser built-in speech

                    speech_text = json.dumps(answer)

                    language = (
                        "hi-IN"
                        if re.search(r"[\u0900-\u097F]", answer)
                        else "en-US"
                    )

                    speech_html = f"""
                    <script>
                    const text = {speech_text};
                    const language = "{language}";

                    window.speechSynthesis.cancel();

                    const utterance = new SpeechSynthesisUtterance(text);

                    utterance.lang = language;
                    utterance.rate = 1.0;
                    utterance.pitch = 1.0;

                    window.speechSynthesis.speak(utterance);
                    </script>
                    """

                    components.html(
                        speech_html,
                        height=0
                    )

                except Exception as e:

                    st.error(
                        f"Voice assistant error: {e}"
                    )


# ==========================================
# 11. CYBER AWARENESS
# ==========================================

elif menu == "Cyber Awareness":

    st.title("📚 Cyber Awareness")

    st.write(
        "Learn how to stay safe in the digital world."
    )

    st.subheader("1. Protect Your Password")

    st.write(
        "- Use strong and unique passwords.\n"
        "- Never share your password or OTP.\n"
        "- Enable Multi-Factor Authentication."
    )

    st.subheader("2. Identify Phishing")

    st.write(
        "- Check the sender's email address.\n"
        "- Be careful with urgent messages.\n"
        "- Verify links before opening them."
    )

    st.subheader("3. Secure Your Devices")

    st.write(
        "- Keep your operating system updated.\n"
        "- Install apps from trusted sources.\n"
        "- Use screen locks and security features."
    )

    st.subheader("4. Report Cyber Fraud")

    st.write(
        "In India, report financial cyber fraud promptly "
        "through helpline 1930 or the official cybercrime portal."
    )

    st.info(
        "Think Before You Click — Stay Alert, Stay Secure!"
    )
