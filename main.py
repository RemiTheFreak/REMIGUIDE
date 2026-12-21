import json, re, uuid, math
from datetime import datetime
from typing import Optional

import joblib
import numpy as np
from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse, JSONResponse

THRESHOLD = 0.940
FEATURE_ORDER = ["gender","age","hypertension","heart_disease",
                 "smoking_history","bmi","hbA1c_level","blood_glucose_level"]

# ── Yes/No parsing ───────────────────────────────────────────────────────────
# Order matters: an unsure answer is re-asked, a leading "yes"/"no" wins, then
# any negation means No, and only then do positive words like "have" mean Yes.
# (Checking "have" first read "I don't have it" as Yes.)
_YN_UNSURE   = re.compile(r"\b(not sure|unsure|not certain|maybe|perhaps|no idea|idk|dunno|"
                          r"don'?t know(?! of)|do not know(?! of)|can'?t remember|cannot remember|"
                          r"don'?t remember|not that i remember)\b")
_YN_LEAD_YES = re.compile(r"^\W*(yes|yeah|yea|yep|yup|ya|yh|y|sure|correct|affirmative)\b")
_YN_LEAD_NO  = re.compile(r"^\W*(no|nope|nah|n|negative)\b")
_YN_NEGATIVE = re.compile(r"\b(no|nope|nah|never|negative|not|none|nothing|neither|false)\b|n't\b|\bnt\b")
_YN_PROCEED  = re.compile(r"\b(proceed|continue|skip|go ahead|move on|carry on|next)\b")
_YN_POSITIVE = re.compile(r"\b(yes|yeah|yea|yep|yup|have|has|had|diagnosed|i do|positive|true|"
                          r"correct|affirmative|sure)\b")

UNSURE = "unsure"   # returned by _parse_yes_no when the user says they don't know

def _parse_yes_no(text: str):
    """Return 1 for Yes, 0 for No, UNSURE if the user doesn't know, None if unclear."""
    t = text.lower().replace("\u2019", "'").replace("\u2018", "'").strip()
    if not t:
        return None
    if _YN_UNSURE.search(t):
        return UNSURE
    if _YN_LEAD_YES.search(t):
        return 1
    if _YN_LEAD_NO.search(t):
        return 0
    if _YN_NEGATIVE.search(t):
        return 0
    if _YN_POSITIVE.search(t):
        return 1
    return None


STEPS = [
    {
        "key":   "gender",
        "ask":   "Let's start with the basics. What is your biological sex? (Male / Female)",
        "hint":  "Please type Male or Female.",
        "parse": lambda t: (
            1 if re.search(r'\bmale\b', t, re.I) and not re.search(r'\bfemale\b', t, re.I) else
            0 if re.search(r'\bfemale\b', t, re.I) else None
        ),
        "display": lambda v: "Male" if v == 1 else "Female",
    },
    {
        "key":   "age",
        "ask":   "Got it. How old are you? (just the number, e.g. 34)",
        "hint":  "Please enter your age as a number between 1 and 120.",
        "parse": lambda t: (
            float(m.group()) if (m := re.search(r'\b(\d{1,3}(\.\d+)?)\b', t))
            and 1 <= float(m.group()) <= 120 else None
        ),
        "display": lambda v: f"{v} years",
    },
    {
        "key":   "hypertension",
        "ask":   "Have you ever been diagnosed with high blood pressure (hypertension)?",
        "hint":  "Please answer Yes or No.",
        "unsure_tip": (
            "A blood pressure check is quick and often free or low cost at a pharmacy, "
            "chemist, clinic, primary health centre or community health worker."
        ),
        "parse": _parse_yes_no,
        "display": lambda v: "Yes" if v == 1 else "No",
    },
    {
        "key":   "heart_disease",
        "ask":   "Have you ever been diagnosed with any heart disease or cardiovascular condition?",
        "hint":  "Please answer Yes or No.",
        "unsure_tip": (
            "If a health worker has never told you that you have a heart condition, the answer is "
            "most likely No. Chest pain, breathlessness or swollen ankles are worth getting checked "
            "at a clinic or health centre when you can."
        ),
        "parse": _parse_yes_no,
        "display": lambda v: "Yes" if v == 1 else "No",
    },
    {
        "key":   "smoking_history",
        "ask":   (
            "What is your smoking history?\n\n"
            "* Never: never smoked\n"
            "* Former: used to smoke but quit\n"
            "* Current: currently smoking\n"
            "* Ever: smoked at some point\n"
            "* Not current: not currently smoking"
        ),
        "hint":  "Please choose one: Never, Former, Current, Ever, or Not current.",
        "parse": lambda t: (
            4 if re.search(r'\bcurrent(ly)?\b', t, re.I) and not re.search(r'\bnot\b', t, re.I) else
            3 if re.search(r'\bformer(ly)?\b', t, re.I) else
            2 if re.search(r'\bever\b', t, re.I) else
            1 if re.search(r'\bnot.?current\b', t, re.I) else
            0 if re.search(r'\bnever\b', t, re.I) else None
        ),
        "display": lambda v: ["Never","Not Current","Ever","Former","Currently Smoking"][int(v)],
    },
    {
        "key":   "bmi",
        "ask":   (
            "What is your Body Mass Index (BMI)?\n\n"
            "If you don't know it, you can calculate it: BMI = weight(kg) divided by height(m) squared.\n"
            "For example, 70kg divided by (1.75 x 1.75) = 22.9"
        ),
        "hint":  "Please enter a numeric BMI value (e.g. 24.5). Valid range: 10 to 80.",
        "parse": lambda t: (
            round(float(m.group()), 2)
            if (m := re.search(r'\b(\d{1,2}(\.\d+)?)\b', t))
            and 10 <= float(m.group()) <= 80 else None
        ),
        "display": lambda v: f"{v} kg/m2",
    },
    {
        "key":   "hbA1c_level",
        "ask":   (
            "What is your HbA1c level (glycated haemoglobin)?\n\n"
            "This is a blood test result usually between 4.0% and 14.0%.\n"
            "Normal is below 5.7% | Pre-diabetes: 5.7 to 6.4% | Diabetes: 6.5% and above\n"
            "If you haven't had this test, please consult your doctor first."
        ),
        "hint":  "Enter a number like 5.7 or 6.2 (range: 3.0 to 15.0).",
        "parse": lambda t: (
            round(float(m.group()), 1)
            if (m := re.search(r'\b(\d{1,2}(\.\d+)?)\b', t))
            and 3.0 <= float(m.group()) <= 15.0 else None
        ),
        "display": lambda v: f"{v}%",
    },
    {
        "key":   "blood_glucose_level",
        "ask":   (
            "Finally, what is your blood glucose level (mg/dL)?\n\n"
            "This is usually measured after fasting.\n"
            "Normal fasting: 70 to 99 mg/dL | Pre-diabetes: 100 to 125 | Diabetes: 126 and above"
        ),
        "hint":  "Enter a number like 120 (valid range: 50 to 600 mg/dL).",
        "parse": lambda t: (
            float(m.group())
            if (m := re.search(r'\b(\d{2,3}(\.\d+)?)\b', t))
            and 50 <= float(m.group()) <= 600 else None
        ),
        "display": lambda v: f"{v} mg/dL",
    },
    {
        "key":   "patient_name",
        "ask":   "One last thing, what is your name? This will appear on your PDF report.",
        "hint":  "Please enter your full name.",
        "parse": lambda t: t.strip() if len(t.strip()) >= 2 else None,
        "display": lambda v: v,
    },
]

DEFLECTIONS = [
    r'\b(weather|sport|news|politics|cook|recipe|movie|music|song|joke|funny|game|play|code|program)\b',
    r'\b(who are you|what are you|tell me about|explain|history of|meaning of)\b',
    r'\b(help me with|can you|could you|would you|please do|i need you to)\b(?!.*diabet)',
]
DEFLECT_REPLY = (
    "I'm RemiGuide, designed specifically to help with diabetes risk screening. "
    "I can't assist with other topics. Let's continue with your assessment. "
)

ENCOURAGEMENTS = [
    "Thank you. ", "Perfect. ", "Got it. ", "Great, noted. ",
    "Thanks for sharing that. ", "Understood. ",
]

def _encourage(step_idx: int) -> str:
    return ENCOURAGEMENTS[step_idx % len(ENCOURAGEMENTS)]


class ConversationEngine:
    def __init__(self):
        self.sessions: dict[str, dict] = {}

    def new_session(self, sid: str) -> str:
        self.sessions[sid] = {
            "step":     0,
            "features": {},
            "done":     False,
            "retries":  0,
            "awaiting_proceed": False,   # user said "not sure" and was offered Proceed
            "unconfirmed": [],           # yes/no keys recorded as No because the user wasn't sure
        }
        return (
            "Hello! I'm RemiGuide, your personal diabetes risk screening assistant.\n\n"
            "I'll ask you a few short questions about your health. Based on your answers, "
            "our ML model (trained on 100,000 patient records) will calculate your diabetes risk.\n\n"
            "This takes about 2 minutes. Everything is processed locally, your data stays private.\n\n"
            "---\n\n"
            + STEPS[0]["ask"]
        )

    def reply(self, sid: str, user_text: str) -> dict:
        if sid not in self.sessions:
            greeting = self.new_session(sid)
            return {"text": greeting, "features": {}, "ready": False}

        sess = self.sessions[sid]
        if sess["done"]:
            return {"text": "Your assessment is complete. Click New Assessment to start again.",
                    "features": sess["features"], "ready": True}

        step_idx = sess["step"]
        step     = STEPS[step_idx]

        for pattern in DEFLECTIONS:
            if re.search(pattern, user_text, re.I):
                return {
                    "text": DEFLECT_REPLY + step["ask"],
                    "features": sess["features"],
                    "ready": False,
                }

        value = step["parse"](user_text)
        unconfirmed = False

        if value is UNSURE or (value is None and sess.get("awaiting_proceed")
                               and _YN_PROCEED.search(user_text.lower())):
            if value is None:
                # The user chose to proceed without knowing: record No, flag it.
                value, unconfirmed = 0, True
            else:
                sess["awaiting_proceed"] = True
                sess["retries"] = 0
                return {
                    "text": (
                        "If you are not sure, that's completely okay. "
                        f"{step['unsure_tip']}\n\n"
                        "You can still proceed without it. I'll record this as **No** for now "
                        "(the most common answer in our data) and mark it as *not confirmed* in "
                        "your results, so your score may be slightly lower than if the answer were Yes.\n\n"
                        "Type **Yes** or **No** if you do know, or **Proceed** to continue."
                    ),
                    "features": sess["features"],
                    "ready": False,
                }

        if value is None:
            sess["retries"] += 1
            if sess["retries"] >= 2:
                hint = f"Hint: {step['hint']}\n\n" + step["ask"]
                return {"text": hint, "features": sess["features"], "ready": False}
            return {
                "text": f"I didn't quite catch that. {step['hint']}\n\n{step['ask']}",
                "features": sess["features"],
                "ready": False,
            }

        sess["features"][step["key"]] = value
        sess["retries"] = 0
        sess["awaiting_proceed"] = False
        if unconfirmed:
            sess["unconfirmed"].append(step["key"])
        sess["step"] += 1

        if sess["step"] >= len(STEPS):
            sess["done"] = True
            return {
                "text": (
                    "All done! I have everything I need.\n\n"
                    "Running your assessment through the stacking ensemble model now..."
                ),
                "features": sess["features"],
                "ready": True,
            }

        next_step = STEPS[sess["step"]]
        encourage = _encourage(step_idx)
        display   = step["display"](value) + (" (not confirmed)" if unconfirmed else "")

        return {
            "text": f"{encourage}{step['key'].replace('_',' ').title()} recorded as: {display}\n\n---\n\n{next_step['ask']}",
            "features": sess["features"],
            "ready": False,
        }

    def get_result_commentary(self, features: dict, prediction: int, probability: float,
                              unconfirmed: Optional[list] = None) -> str:
        pct    = probability * 100
        hba1c  = features.get("hbA1c_level", 0)
        gluc   = features.get("blood_glucose_level", 0)
        bmi    = features.get("bmi", 0)
        age    = features.get("age", 0)
        hypert = features.get("hypertension", 0)
        smoke  = features.get("smoking_history", 0)

        risk_factors = []
        if hba1c >= 6.5:   risk_factors.append(f"HbA1c of {hba1c}% (above the 6.5% diagnostic threshold)")
        elif hba1c >= 5.7: risk_factors.append(f"HbA1c of {hba1c}% (in the pre-diabetic range 5.7 to 6.4%)")
        if gluc >= 126:    risk_factors.append(f"fasting glucose of {gluc} mg/dL (above the 126 mg/dL threshold)")
        elif gluc >= 100:  risk_factors.append(f"fasting glucose of {gluc} mg/dL (pre-diabetic range)")
        if bmi >= 30:      risk_factors.append(f"BMI of {bmi} (classified as obese, a key metabolic risk factor)")
        elif bmi >= 25:    risk_factors.append(f"BMI of {bmi} (in the overweight range)")
        if age >= 45:      risk_factors.append(f"age of {int(age)} (risk increases significantly after 45)")
        if hypert == 1:    risk_factors.append("hypertension (strongly associated with insulin resistance)")
        if smoke >= 3:     risk_factors.append("active or heavy smoking history")

        if prediction == 1:
            intro = (
                f"The model flagged a high diabetes risk. Your probability score is {pct:.1f}%, "
                f"which exceeds our clinical threshold of 94.0%.\n\n"
            )
            factors_text = ""
            if risk_factors:
                factors_text = "Key contributing factors identified:\n" + "".join(f"\n* {f}" for f in risk_factors) + "\n\n"
            advice = (
                "What you should do:\n"
                "* Schedule an appointment with your doctor for a formal HbA1c and fasting glucose test\n"
                "* Aim for 150 minutes of moderate exercise per week\n"
                "* Reduce refined carbohydrates and added sugars in your diet\n"
                "* If your BMI is above 25, even a 5 to 7% weight reduction significantly lowers risk\n\n"
            )
        else:
            intro = (
                f"Good news. The model did not detect high diabetes risk. "
                f"Your probability score is {pct:.1f}%, below the 94.0% threshold.\n\n"
            )
            factors_text = ""
            if risk_factors:
                factors_text = "However, a few things worth monitoring:\n" + "".join(f"\n* {f}" for f in risk_factors) + "\n\n"
            advice = (
                "To maintain your health:\n"
                "* Continue regular health screenings (at least annually)\n"
                "* Stay active and maintain a balanced diet\n"
                "* Monitor blood pressure and cholesterol levels\n\n"
            )

        disclaimer = (
            "---\n"
            "Medical Disclaimer: This is an ML-powered screening tool, not a medical diagnosis. "
            "The model achieves 97% accuracy on test data but is not a substitute for professional clinical evaluation. "
            "Please consult a qualified healthcare provider for a formal diagnosis."
        )

        unsure_text = ""
        if unconfirmed:
            names = " and ".join(k.replace("_", " ") for k in unconfirmed)
            unsure_text = (
                f"Note: you weren't sure about {names}, so it was recorded as No. "
                "If you later find out the answer is Yes, please retake the assessment, "
                "because your risk could be higher than shown.\n\n"
            )

        return intro + factors_text + unsure_text + advice + disclaimer


engine = ConversationEngine()

app = FastAPI(title="RemiGuide")

model_clf = None
def load_model():
    global model_clf
    try:
        model_clf = joblib.load("model.pkl")
        print("model.pkl loaded")
    except Exception as e:
        print(f"model.pkl not found: {e}")

load_model()


def predict(features: dict) -> dict:
    if model_clf is None:
        raise RuntimeError("model.pkl not loaded")
    vec = np.array([[
        features["gender"], features["age"], features["hypertension"],
        features["heart_disease"], features["smoking_history"],
        features["bmi"], features["hbA1c_level"], features["blood_glucose_level"],
    ]], dtype=float)
    proba      = float(model_clf.predict_proba(vec)[0][1])
    prediction = int(proba >= THRESHOLD)
    return {"probability": round(proba, 4), "prediction": prediction, "threshold": THRESHOLD}


HTML_PAGE = r"""<!DOCTYPE html>
<html lang="en" data-theme="dark">
<head>
<meta charset="UTF-8"/>
<meta name="viewport" content="width=device-width,initial-scale=1.0"/>
<title>RemiGuide - Diabetes Screening</title>
<link rel="preconnect" href="https://fonts.googleapis.com"/>
<link href="https://fonts.googleapis.com/css2?family=Syne:wght@400;600;700;800&family=Inter:wght@300;400;500;600&display=swap" rel="stylesheet"/>
<style>
:root,[data-theme="dark"]{
  --bg:        #060d18;
  --surface:   #0c1628;
  --card:      #101e35;
  --border:    #1a2d4a;
  --border2:   #243c60;
  --muted:     #3a5070;
  --sub:       #6b8aaa;
  --text:      #e8f0fc;
  --text2:     #a8c0d8;
  --cyan:      #00d4ff;
  --cyan-dim:  #003a50;
  --cyan-glow: rgba(0,212,255,.18);
  --amber:     #ffb830;
  --amber-dim: #2d1e00;
  --green:     #00e5a0;
  --green-dim: #002d1f;
  --red:       #ff4d6a;
  --red-dim:   #2d0010;
  --shadow:    0 8px 32px rgba(0,0,0,.5);
  --r:         12px;
  --r-sm:      7px;
  --font-d:    'Syne', sans-serif;
  --font-b:    'Inter', sans-serif;
}

[data-theme="light"]{
  --bg:        #f0f4fb;
  --surface:   #ffffff;
  --card:      #f8faff;
  --border:    #dce6f5;
  --border2:   #b8cde8;
  --muted:     #94aac4;
  --sub:       #5c7a99;
  --text:      #0d1b2e;
  --text2:     #2a4060;
  --cyan:      #0077bb;
  --cyan-dim:  #ddeeff;
  --cyan-glow: rgba(0,119,187,.14);
  --amber:     #d97706;
  --amber-dim: #fffbe6;
  --green:     #059669;
  --green-dim: #ecfdf5;
  --red:       #dc2626;
  --red-dim:   #fff0f0;
  --shadow:    0 4px 20px rgba(0,0,0,.1);
}

*,*::before,*::after{box-sizing:border-box;margin:0;padding:0}
html{scroll-behavior:smooth}
body{font-family:var(--font-b);background:var(--bg);color:var(--text);transition:background .3s,color .3s;overflow-x:hidden}
::-webkit-scrollbar{width:4px}
::-webkit-scrollbar-track{background:transparent}
::-webkit-scrollbar-thumb{background:var(--muted);border-radius:99px}

#landingPage{min-height:100vh;display:flex;flex-direction:column}

.nav{
  position:sticky;top:0;z-index:100;
  padding:0 32px;height:64px;
  display:flex;align-items:center;justify-content:space-between;
  background:var(--surface);
  border-bottom:1px solid var(--border);
  backdrop-filter:blur(10px);
  transition:background .3s;
}
.nav-brand{display:flex;align-items:center;gap:10px}
.nav-icon{width:36px;height:36px;border-radius:9px;overflow:hidden;flex-shrink:0}
.nav-icon img{width:100%;height:100%;object-fit:cover}
.nav-name{font-family:var(--font-d);font-size:1.15rem;font-weight:800;letter-spacing:-.02em;color:var(--text)}
.nav-links{display:flex;align-items:center;gap:6px}
.nav-link{background:transparent;border:none;color:var(--sub);font-family:var(--font-b);font-size:.8rem;font-weight:500;padding:8px 12px;border-radius:var(--r-sm);cursor:pointer;transition:all .2s;text-decoration:none;display:inline-block}
.nav-link:hover{color:var(--text);background:var(--card)}
.nav-cta{background:linear-gradient(135deg,var(--cyan),#0080cc);color:#001828;border:none;border-radius:var(--r-sm);padding:8px 18px;font-size:.8rem;font-weight:700;cursor:pointer;font-family:var(--font-b);transition:opacity .2s;white-space:nowrap}
.nav-cta:hover{opacity:.85}
.theme-btn{width:36px;height:36px;border-radius:var(--r-sm);background:var(--card);border:1px solid var(--border);color:var(--sub);cursor:pointer;font-size:1rem;display:flex;align-items:center;justify-content:center;transition:all .2s;flex-shrink:0}
.theme-btn:hover{color:var(--cyan);border-color:var(--cyan)}

.hamburger{display:none;flex-direction:column;justify-content:center;gap:5px;width:36px;height:36px;background:var(--card);border:1px solid var(--border);border-radius:var(--r-sm);cursor:pointer;padding:8px;flex-shrink:0}
.hamburger span{display:block;height:2px;background:var(--text);border-radius:2px;transition:all .3s}
.hamburger.open span:nth-child(1){transform:translateY(7px) rotate(45deg)}
.hamburger.open span:nth-child(2){opacity:0}
.hamburger.open span:nth-child(3){transform:translateY(-7px) rotate(-45deg)}

.mobile-menu{display:none;position:fixed;top:64px;left:0;right:0;background:var(--surface);border-bottom:1px solid var(--border);padding:12px 20px;z-index:99;flex-direction:column;gap:4px;box-shadow:var(--shadow)}
.mobile-menu.open{display:flex}
.mobile-menu .nav-link{display:block;padding:12px 16px;font-size:.9rem;border-radius:var(--r-sm)}
.mobile-menu .nav-cta{margin-top:8px;padding:12px 16px;border-radius:var(--r-sm);text-align:center}

.hero{position:relative;overflow:hidden;padding:90px 32px 80px;text-align:center;background:var(--bg)}
.hero-bg{position:absolute;inset:0;pointer-events:none;overflow:hidden}
.hero-orb{position:absolute;border-radius:50%;filter:blur(80px);opacity:.15}
.orb1{width:500px;height:500px;background:var(--cyan);top:-150px;left:50%;transform:translateX(-50%)}
.orb2{width:300px;height:300px;background:var(--green);bottom:-100px;right:10%}
.orb3{width:250px;height:250px;background:var(--amber);bottom:-80px;left:5%}

.hero-badge{display:inline-flex;align-items:center;gap:6px;background:var(--card);border:1px solid var(--border2);border-radius:99px;padding:5px 14px;font-size:.72rem;font-weight:600;color:var(--cyan);letter-spacing:.06em;text-transform:uppercase;margin-bottom:24px;position:relative}
.hero-badge .pulse-dot{width:7px;height:7px;border-radius:50%;background:var(--green);box-shadow:0 0 8px var(--green);animation:pulse 2s infinite}

.hero h1{font-family:var(--font-d);font-size:clamp(2.4rem,6vw,4.2rem);font-weight:800;letter-spacing:-.04em;line-height:1.1;color:var(--text);margin-bottom:12px;position:relative}
.hero h1 .static-prefix{display:block}
.hero h1 .typewriter-wrap{display:inline-block;min-height:1.2em}
.hero h1 .accent{background:linear-gradient(90deg,var(--cyan),var(--green));-webkit-background-clip:text;-webkit-text-fill-color:transparent;background-clip:text}
.cursor{display:inline-block;width:3px;background:var(--cyan);margin-left:3px;animation:blink .7s infinite;vertical-align:middle;height:.85em;border-radius:2px}
@keyframes blink{0%,100%{opacity:1}50%{opacity:0}}

.hero-sub{font-size:clamp(.9rem,2vw,1.1rem);color:var(--sub);max-width:520px;margin:0 auto 36px;line-height:1.7;position:relative}
.hero-actions{display:flex;gap:12px;justify-content:center;flex-wrap:wrap;position:relative;margin-bottom:56px}
.btn-hero{display:inline-flex;align-items:center;gap:8px;background:linear-gradient(135deg,var(--cyan),#0080cc);color:#001828;border:none;border-radius:var(--r);padding:14px 32px;font-size:.95rem;font-weight:700;cursor:pointer;font-family:var(--font-d);letter-spacing:.01em;box-shadow:0 0 30px var(--cyan-glow);transition:opacity .2s}
.btn-hero:hover{opacity:.85}
.btn-hero-ghost{display:inline-flex;align-items:center;gap:8px;background:transparent;border:1.5px solid var(--border2);color:var(--text2);border-radius:var(--r);padding:14px 28px;font-size:.9rem;font-weight:500;cursor:pointer;font-family:var(--font-b);transition:all .2s}
.btn-hero-ghost:hover{border-color:var(--cyan);color:var(--cyan)}

.hero-stats{display:flex;gap:20px;justify-content:center;flex-wrap:wrap;position:relative}
.stat-pill{background:var(--card);border:1px solid var(--border);border-radius:var(--r);padding:16px 24px;text-align:center;min-width:110px}
.stat-pill .val{font-family:var(--font-d);font-size:1.6rem;font-weight:800;color:var(--cyan);line-height:1}
.stat-pill .lbl{font-size:.65rem;color:var(--sub);text-transform:uppercase;letter-spacing:.06em;margin-top:4px}

.section{padding:80px 32px}
.section-inner{max-width:1000px;margin:0 auto}
.section-eyebrow{font-size:.7rem;font-weight:700;letter-spacing:.12em;text-transform:uppercase;color:var(--cyan);margin-bottom:12px}
.section h2{font-family:var(--font-d);font-size:clamp(1.6rem,3.5vw,2.4rem);font-weight:800;letter-spacing:-.03em;color:var(--text);margin-bottom:16px;line-height:1.2}
.section-lead{font-size:1rem;color:var(--sub);max-width:600px;line-height:1.75;margin-bottom:48px}

.info-grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(260px,1fr));gap:20px}
.info-card{background:var(--card);border:1px solid var(--border);border-radius:var(--r);padding:24px;transition:border-color .25s,transform .25s;overflow:hidden}
.info-card:hover{border-color:var(--cyan);transform:translateY(-3px)}
.info-card .ic-img{width:100%;height:140px;object-fit:cover;border-radius:var(--r-sm);margin-bottom:14px;display:block}
.info-card h3{font-family:var(--font-d);font-size:1rem;font-weight:700;color:var(--text);margin-bottom:8px}
.info-card p{font-size:.85rem;color:var(--sub);line-height:1.65}

.type-grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(220px,1fr));gap:16px;margin-top:40px}
.type-card{border-radius:var(--r);padding:0;border:1px solid;transition:transform .25s;overflow:hidden}
.type-card:hover{transform:translateY(-3px)}
.type-card.t1{background:var(--cyan-dim);border-color:var(--cyan)}
.type-card.t2{background:var(--amber-dim);border-color:var(--amber)}
.type-card.t3{background:var(--green-dim);border-color:var(--green)}
.type-card .tc-img{width:100%;height:120px;object-fit:cover;display:block}
.type-card .tc-body{padding:18px}
.type-card h3{font-family:var(--font-d);font-size:1rem;font-weight:700;margin-bottom:8px}
.type-card.t1 h3{color:var(--cyan)}
.type-card.t2 h3{color:var(--amber)}
.type-card.t3 h3{color:var(--green)}
.type-card p{font-size:.82rem;color:var(--sub);line-height:1.6}

.risk-section{background:var(--surface);padding:80px 32px;border-top:1px solid var(--border);border-bottom:1px solid var(--border)}
.risk-cols{display:grid;grid-template-columns:1fr 1fr;gap:40px;max-width:900px;margin:0 auto}
.risk-list{list-style:none;display:flex;flex-direction:column;gap:12px}
.risk-list li{display:flex;align-items:center;gap:12px;background:var(--card);border:1px solid var(--border);border-radius:var(--r-sm);padding:12px 16px;font-size:.85rem;color:var(--text2);transition:border-color .2s}
.risk-list li:hover{border-color:var(--cyan)}
.risk-list li .ri-img{width:32px;height:32px;border-radius:6px;object-fit:cover;flex-shrink:0}

.how-section{padding:80px 32px}
.steps-row{display:grid;grid-template-columns:repeat(auto-fit,minmax(200px,1fr));gap:16px;max-width:900px;margin:0 auto;counter-reset:step-counter}
.step-card{background:var(--card);border:1px solid var(--border);border-radius:var(--r);padding:0;position:relative;overflow:hidden;transition:border-color .25s,transform .25s;counter-increment:step-counter}
.step-card:hover{border-color:var(--cyan);transform:translateY(-3px)}
.step-card::before{content:counter(step-counter);position:absolute;top:12px;right:14px;font-family:var(--font-d);font-size:3rem;font-weight:800;color:var(--border);line-height:1;z-index:0}
.step-card .sc-img{width:100%;height:100px;object-fit:cover;display:block}
.step-card .sc-body{padding:18px;position:relative;z-index:1}
.step-card h3{font-size:.9rem;font-weight:700;color:var(--text);margin-bottom:6px}
.step-card p{font-size:.8rem;color:var(--sub);line-height:1.6}

.cta-section{padding:80px 32px;text-align:center;background:var(--surface);border-top:1px solid var(--border)}
.cta-section h2{font-family:var(--font-d);font-size:clamp(1.6rem,3vw,2.2rem);font-weight:800;margin-bottom:14px}
.cta-section p{color:var(--sub);margin-bottom:32px;font-size:.95rem}

footer{background:var(--surface);border-top:1px solid var(--border);padding:32px;text-align:center}
footer p{font-size:.75rem;color:var(--sub);line-height:1.8}
footer strong{color:var(--text)}

#appPage{display:none;flex-direction:column;height:100vh;overflow:hidden}
#appPage.active{display:flex}

.app-header{position:relative;overflow:hidden;padding:0 20px;height:60px;flex-shrink:0;display:flex;align-items:center;justify-content:space-between;background:var(--surface);border-bottom:1px solid var(--border)}
.ecg-canvas{position:absolute;top:0;left:0;width:100%;height:100%;pointer-events:none;opacity:.2}
.app-brand{position:relative;display:flex;align-items:center;gap:10px;z-index:1}
.app-icon{width:34px;height:34px;border-radius:9px;flex-shrink:0;overflow:hidden}
.app-icon img{width:100%;height:100%;object-fit:cover}
.app-name{font-family:var(--font-d);font-size:1.1rem;font-weight:800;letter-spacing:-.02em;color:var(--text)}
.app-header-right{display:flex;gap:8px;align-items:center;z-index:1;flex-wrap:wrap}
.model-badge{display:flex;align-items:center;gap:6px;font-size:.65rem;color:var(--sub);background:var(--card);border:1px solid var(--border);border-radius:99px;padding:4px 10px;white-space:nowrap}
.model-badge .dot{width:6px;height:6px;border-radius:50%;background:var(--green);box-shadow:0 0 8px var(--green);animation:pulse 2s infinite}
@keyframes pulse{0%,100%{opacity:1}50%{opacity:.3}}
.btn-ghost{background:transparent;border:1px solid var(--border2);color:var(--sub);border-radius:var(--r-sm);padding:6px 12px;cursor:pointer;font-family:var(--font-b);font-size:.72rem;font-weight:500;transition:all .2s;display:flex;align-items:center;gap:5px;white-space:nowrap}
.btn-ghost:hover{background:var(--cyan-dim);color:var(--cyan);border-color:var(--cyan)}

.progress-bar{flex-shrink:0;padding:8px 20px;background:var(--bg);border-bottom:1px solid var(--border);display:flex;align-items:center;gap:12px}
.progress-track{flex:1;height:3px;background:var(--border);border-radius:99px;overflow:hidden}
.progress-fill{height:100%;width:0%;background:linear-gradient(90deg,var(--cyan),var(--green));border-radius:99px;transition:width .5s cubic-bezier(.4,0,.2,1)}
.progress-label{font-size:.7rem;color:var(--sub);white-space:nowrap}
.progress-steps{display:flex;gap:5px}
.step-dot{width:8px;height:8px;border-radius:50%;background:var(--border);transition:all .3s}
.step-dot.done{background:var(--green);box-shadow:0 0 6px var(--green)}
.step-dot.active{background:var(--cyan);box-shadow:0 0 8px var(--cyan);animation:pulse 1.2s infinite}

.chat-wrap{flex:1;overflow-y:auto;padding:20px;display:flex;flex-direction:column;gap:16px;scroll-behavior:smooth}
.msg{display:flex;gap:10px;max-width:620px;animation:fadeUp .35s ease}
@keyframes fadeUp{from{opacity:0;transform:translateY(10px)}to{opacity:1;transform:translateY(0)}}
.msg.bot{align-self:flex-start}
.msg.user{flex-direction:row-reverse;align-self:flex-end}
.avatar{width:34px;height:34px;border-radius:50%;flex-shrink:0;overflow:hidden}
.avatar img{width:100%;height:100%;object-fit:cover}
.msg.bot .avatar{box-shadow:0 0 10px var(--cyan-glow)}
.bubble{padding:12px 16px;border-radius:var(--r);font-size:.875rem;line-height:1.65;word-break:break-word}
.msg.bot .bubble{background:var(--card);border:1px solid var(--border);border-top-left-radius:3px;color:var(--text2)}
.msg.user .bubble{background:linear-gradient(135deg,#1a2f55,#0d1e3d);border:1px solid var(--border2);border-top-right-radius:3px;color:#c8dcf8}
[data-theme="light"] .msg.user .bubble{background:linear-gradient(135deg,#1a4480,#0d2d6a)}
.bubble strong{color:var(--text);font-weight:600}
.bubble em{color:var(--cyan);font-style:normal}
.bubble ul{margin:6px 0 6px 4px;display:flex;flex-direction:column;gap:3px;list-style:none;padding:0}
.bubble ul li{padding-left:14px;position:relative;font-size:.82rem}
.bubble ul li::before{content:'>';position:absolute;left:0;color:var(--cyan)}

.typing-dots{display:flex;gap:5px;padding:4px 2px;align-items:center}
.typing-dots span{width:7px;height:7px;border-radius:50%;background:var(--cyan);opacity:.4;animation:bounce .9s infinite}
.typing-dots span:nth-child(2){animation-delay:.2s}
.typing-dots span:nth-child(3){animation-delay:.4s}
@keyframes bounce{0%,80%,100%{transform:translateY(0)}40%{transform:translateY(-7px)}}

.result-card{margin-top:6px;border-radius:var(--r);padding:20px;border:1px solid;overflow:hidden;position:relative;width:100%}
.result-card::before{content:'';position:absolute;top:-60px;right:-60px;width:160px;height:160px;border-radius:50%;opacity:.08}
.result-card.risk{background:var(--red-dim);border-color:var(--red)}
.result-card.risk::before{background:var(--red)}
.result-card.safe{background:var(--green-dim);border-color:var(--green)}
.result-card.safe::before{background:var(--green)}
.rc-header{display:flex;align-items:flex-start;justify-content:space-between;margin-bottom:14px}
.rc-badge{font-size:.65rem;font-weight:700;letter-spacing:.08em;text-transform:uppercase;padding:3px 9px;border-radius:99px}
.risk .rc-badge{background:var(--red);color:#fff}
.safe .rc-badge{background:var(--green);color:#002d1f}
.rc-result-img{width:52px;height:52px;border-radius:50%;object-fit:cover;flex-shrink:0}
.rc-score{font-family:var(--font-d);font-size:2.6rem;font-weight:800;letter-spacing:-.04em;line-height:1;margin-bottom:3px}
.risk .rc-score{color:var(--red)}
.safe .rc-score{color:var(--green)}
.rc-label{font-size:.85rem;font-weight:600;margin-bottom:2px}
.rc-meta{font-size:.68rem;color:var(--sub)}
.rc-metrics{display:flex;gap:8px;margin:14px 0;flex-wrap:wrap}
.rc-chip{background:rgba(255,255,255,.04);border:1px solid var(--border);border-radius:var(--r-sm);padding:8px 12px;font-size:.8rem;font-weight:500;display:flex;flex-direction:column;gap:2px}
[data-theme="light"] .rc-chip{background:rgba(0,0,0,.03)}
.rc-chip span{font-size:.62rem;color:var(--sub);text-transform:uppercase;letter-spacing:.06em}
.rc-bar{margin:12px 0 4px;background:var(--border);height:7px;border-radius:99px;overflow:hidden}
.rc-bar-fill{height:100%;border-radius:99px;transition:width 1.2s cubic-bezier(.4,0,.2,1);background:linear-gradient(90deg,var(--green),var(--amber),var(--red))}
.rc-actions{display:flex;gap:8px;margin-top:14px;flex-wrap:wrap}
.btn-primary{display:inline-flex;align-items:center;gap:6px;background:linear-gradient(135deg,var(--cyan),#0080cc);color:#001828;border:none;border-radius:var(--r-sm);padding:9px 18px;font-size:.78rem;font-weight:700;cursor:pointer;font-family:var(--font-b);transition:opacity .2s}
.btn-primary:hover{opacity:.85}
.btn-secondary{display:inline-flex;align-items:center;gap:6px;background:transparent;border:1px solid var(--border2);color:var(--sub);border-radius:var(--r-sm);padding:9px 16px;font-size:.78rem;font-weight:500;cursor:pointer;font-family:var(--font-b);transition:all .2s}
.btn-secondary:hover{background:var(--cyan-dim);color:var(--cyan);border-color:var(--cyan)}

.input-wrap{flex-shrink:0;padding:12px 16px 16px;background:var(--surface);border-top:1px solid var(--border)}
.input-box{display:flex;gap:8px;align-items:flex-end;background:var(--card);border:1px solid var(--border);border-radius:var(--r);padding:10px 12px;transition:border-color .2s}
.input-box:focus-within{border-color:var(--cyan);box-shadow:0 0 0 3px var(--cyan-glow)}
#userInput{flex:1;background:transparent;border:none;outline:none;color:var(--text);font-family:var(--font-b);font-size:.875rem;resize:none;max-height:110px;min-height:22px;line-height:1.55}
#userInput::placeholder{color:var(--muted)}
.send-btn{width:36px;height:36px;border-radius:var(--r-sm);border:none;flex-shrink:0;background:linear-gradient(135deg,var(--cyan),#0080aa);color:#001828;cursor:pointer;display:flex;align-items:center;justify-content:center;transition:opacity .2s;box-shadow:0 0 10px var(--cyan-glow)}
.send-btn:hover{opacity:.85}
.send-btn:disabled{opacity:.3;cursor:default}
.input-footer{display:flex;justify-content:space-between;align-items:center;margin-top:7px;flex-wrap:wrap;gap:6px}
.input-hint{font-size:.65rem;color:var(--muted)}

.toast{position:fixed;bottom:80px;left:50%;transform:translateX(-50%) translateY(20px);background:var(--card);border:1px solid var(--border2);border-radius:var(--r);padding:10px 18px;font-size:.78rem;color:var(--text2);box-shadow:var(--shadow);opacity:0;transition:all .3s;z-index:200;pointer-events:none}
.toast.show{opacity:1;transform:translateX(-50%) translateY(0)}

@media(max-width:768px){
  .nav{padding:0 16px}
  .nav-links .nav-link,.nav-links .nav-cta,.nav-links .theme-btn{display:none}
  .hamburger{display:flex}
  .hero{padding:60px 16px 60px}
  .section{padding:52px 16px}
  .risk-cols{grid-template-columns:1fr}
  .cta-section{padding:52px 16px}
  footer{padding:24px 16px}
  .how-section{padding:52px 16px}
  .risk-section{padding:52px 16px}
  .app-header{padding:0 12px;height:56px}
  .app-name{font-size:.95rem}
  .model-badge{display:none}
  .chat-wrap{padding:14px}
  .input-wrap{padding:10px 12px 14px}
  .progress-bar{padding:7px 12px}
  .rc-score{font-size:2.1rem}
  .rc-metrics{gap:6px}
  .rc-chip{padding:6px 10px}
}
@media(max-width:480px){
  .hero h1{font-size:2rem}
  .hero-stats{gap:10px}
  .stat-pill{padding:12px 16px;min-width:90px}
  .stat-pill .val{font-size:1.3rem}
  .btn-hero,.btn-hero-ghost{width:100%;justify-content:center}
  .hero-actions{flex-direction:column;align-items:stretch;padding:0 4px}
}
</style>
</head>
<body>

<div id="landingPage">

  <nav class="nav">
    <div class="nav-brand">
      <div class="nav-icon">
        <img src="https://images.unsplash.com/photo-1559757148-5c350d0d3c56?w=72&h=72&fit=crop&crop=center" alt="Medical" loading="lazy"/>
      </div>
      <span class="nav-name">RemiGuide</span>
    </div>
    <div class="nav-links">
      <a class="nav-link" href="#about">About Diabetes</a>
      <a class="nav-link" href="#risk">Risk Factors</a>
      <a class="nav-link" href="#how">How It Works</a>
      <button class="theme-btn" id="themeToggle" title="Toggle light/dark mode" onclick="toggleTheme()">🌙</button>
      <button class="nav-cta" onclick="openApp()">Start Screening</button>
    </div>
    <button class="hamburger" id="hamburger" onclick="toggleMenu()" aria-label="Open menu">
      <span></span><span></span><span></span>
    </button>
  </nav>

  <div class="mobile-menu" id="mobileMenu">
    <a class="nav-link" href="#about" onclick="closeMenu()">About Diabetes</a>
    <a class="nav-link" href="#risk" onclick="closeMenu()">Risk Factors</a>
    <a class="nav-link" href="#how" onclick="closeMenu()">How It Works</a>
    <button class="theme-btn" style="width:auto;padding:10px 16px;justify-content:flex-start;gap:8px;font-size:.85rem;border-radius:var(--r-sm)" onclick="toggleTheme()">Toggle Theme</button>
    <button class="nav-cta" onclick="openApp();closeMenu()">Start Screening</button>
  </div>

  <section class="hero" id="hero">
    <div class="hero-bg">
      <div class="hero-orb orb1"></div>
      <div class="hero-orb orb2"></div>
      <div class="hero-orb orb3"></div>
    </div>
    <div class="hero-badge">
      <div class="pulse-dot"></div>
      ML-Powered · Clinical Grade
    </div>
    <h1>
      <span class="static-prefix">Know Your</span>
      <span class="accent typewriter-wrap" id="typewriterText"></span><span class="cursor" id="cursor"></span>
    </h1>
    <p class="hero-sub">
      RemiGuide uses a stacking ensemble model trained on 100,000 patient records to give you
      a personalised diabetes risk assessment, completely private, no sign-up needed.
    </p>
    <div class="hero-actions">
      <button class="btn-hero" onclick="openApp()">
        <span>Start Free Assessment</span>
        <span>&#8594;</span>
      </button>
      <button class="btn-hero-ghost" onclick="document.getElementById('about').scrollIntoView({behavior:'smooth'})">
        <span>Learn About Diabetes</span>
      </button>
    </div>
    <div class="hero-stats">
      <div class="stat-pill"><div class="val">97%</div><div class="lbl">Accuracy</div></div>
      <div class="stat-pill"><div class="val">0.979</div><div class="lbl">ROC-AUC</div></div>
      <div class="stat-pill"><div class="val">100K</div><div class="lbl">Records Trained</div></div>
      <div class="stat-pill"><div class="val">8</div><div class="lbl">Questions</div></div>
      <div class="stat-pill"><div class="val">~2 min</div><div class="lbl">Duration</div></div>
    </div>
  </section>

  <section class="section" id="about">
    <div class="section-inner">
      <div class="section-eyebrow">What is Diabetes?</div>
      <h2>A Global Health Crisis<br/>You Can Screen For</h2>
      <p class="section-lead">
        Diabetes affects over 537 million adults worldwide and millions more remain undiagnosed.
        Understanding the condition is the first step to prevention.
      </p>
      <div class="info-grid">
        <div class="info-card">
          <img class="ic-img" src="https://images.unsplash.com/photo-1631815588090-d4bfec5b1ccb?w=400&h=140&fit=crop&crop=center" alt="Blood sugar monitoring" loading="lazy"/>
          <h3>What Happens</h3>
          <p>Diabetes occurs when blood sugar (glucose) is too high. The body either cannot produce enough insulin or cannot use it effectively, leading to glucose building up in the bloodstream.</p>
        </div>
        <div class="info-card">
          <img class="ic-img" src="https://images.unsplash.com/photo-1576091160399-112ba8d25d1d?w=400&h=140&fit=crop&crop=center" alt="Global health statistics" loading="lazy"/>
          <h3>Who Is Affected</h3>
          <p>537 million adults globally live with diabetes. In Nigeria alone, over 3.8 million people are affected. By 2045, the global figure is projected to reach 783 million.</p>
        </div>
        <div class="info-card">
          <img class="ic-img" src="https://images.unsplash.com/photo-1582560475093-ba66accbc424?w=400&h=140&fit=crop&crop=center" alt="Lab blood test" loading="lazy"/>
          <h3>Key Markers</h3>
          <p>HbA1c above 6.5%, fasting blood glucose above 126 mg/dL, or a two-hour glucose test above 200 mg/dL are the clinical diagnostic thresholds recognised worldwide.</p>
        </div>
        <div class="info-card">
          <img class="ic-img" src="https://images.unsplash.com/photo-1505751172876-fa1923c5c528?w=400&h=140&fit=crop&crop=center" alt="Early medical screening" loading="lazy"/>
          <h3>Why Early Screening Matters</h3>
          <p>Caught early, type 2 diabetes can be reversed or significantly delayed through lifestyle changes. Late diagnosis leads to serious complications including blindness, kidney failure, and heart disease.</p>
        </div>
      </div>

      <div class="type-grid">
        <div class="type-card t1">
          <img class="tc-img" src="https://images.unsplash.com/photo-1584308666744-24d5c474f2ae?w=400&h=120&fit=crop&crop=center" alt="Type 1 diabetes insulin" loading="lazy"/>
          <div class="tc-body">
            <h3>Type 1 Diabetes</h3>
            <p>An autoimmune condition where the body's immune system destroys insulin-producing cells. Requires daily insulin. Usually diagnosed in childhood or early adulthood.</p>
          </div>
        </div>
        <div class="type-card t2">
          <img class="tc-img" src="https://images.unsplash.com/photo-1490645935967-10de6ba17061?w=400&h=120&fit=crop&crop=center" alt="Type 2 diabetes lifestyle" loading="lazy"/>
          <div class="tc-body">
            <h3>Type 2 Diabetes</h3>
            <p>The most common form (90% of cases). The body becomes resistant to insulin. Strongly linked to lifestyle, weight, and age. Can often be prevented or reversed.</p>
          </div>
        </div>
        <div class="type-card t3">
          <img class="tc-img" src="https://images.unsplash.com/photo-1493894473891-10fc1e5dbd22?w=400&h=120&fit=crop&crop=center" alt="Gestational diabetes pregnancy" loading="lazy"/>
          <div class="tc-body">
            <h3>Gestational Diabetes</h3>
            <p>Develops during pregnancy when the body cannot produce enough insulin. Usually resolves after birth but increases the mother's and child's risk of type 2 diabetes later.</p>
          </div>
        </div>
      </div>
    </div>
  </section>

  <section class="risk-section" id="risk">
    <div class="section-inner">
      <div class="section-eyebrow">Risk Factors</div>
      <h2>What Increases Your Risk</h2>
      <p class="section-lead">
        These are the eight clinical features our ML model was trained on, the same factors
        that doctors assess in a diabetes screening.
      </p>
      <div class="risk-cols">
        <ul class="risk-list">
          <li>
            <img class="ri-img" src="https://images.unsplash.com/photo-1559757148-5c350d0d3c56?w=64&h=64&fit=crop&crop=center" alt="HbA1c" loading="lazy"/>
            <span><strong>High HbA1c</strong> – Above 5.7% signals impaired glucose regulation</span>
          </li>
          <li>
            <img class="ri-img" src="https://images.unsplash.com/photo-1631815588090-d4bfec5b1ccb?w=64&h=64&fit=crop&crop=center" alt="Blood glucose" loading="lazy"/>
            <span><strong>Blood Glucose</strong> – Fasting levels above 100 mg/dL indicate pre-diabetes</span>
          </li>
          <li>
            <img class="ri-img" src="https://images.unsplash.com/photo-1571019613454-1cb2f99b2d8b?w=64&h=64&fit=crop&crop=center" alt="Weight BMI" loading="lazy"/>
            <span><strong>Overweight / Obesity</strong> – BMI over 25 increases insulin resistance significantly</span>
          </li>
          <li>
            <img class="ri-img" src="https://images.unsplash.com/photo-1534361960057-19f4434a0ad1?w=64&h=64&fit=crop&crop=center" alt="Age risk" loading="lazy"/>
            <span><strong>Age over 45</strong> – Risk increases progressively with age</span>
          </li>
        </ul>
        <ul class="risk-list">
          <li>
            <img class="ri-img" src="https://images.unsplash.com/photo-1628348068343-c6a848d2b6dd?w=64&h=64&fit=crop&crop=center" alt="Hypertension" loading="lazy"/>
            <span><strong>Hypertension</strong> – High blood pressure is strongly linked to insulin resistance</span>
          </li>
          <li>
            <img class="ri-img" src="https://images.unsplash.com/photo-1530026405186-ed1f139313f8?w=64&h=64&fit=crop&crop=center" alt="Heart disease" loading="lazy"/>
            <span><strong>Heart Disease</strong> – Cardiovascular conditions share metabolic risk pathways</span>
          </li>
          <li>
            <img class="ri-img" src="https://images.unsplash.com/photo-1617940663968-aafc0a7fb98d?w=64&h=64&fit=crop&crop=center" alt="Smoking" loading="lazy"/>
            <span><strong>Smoking History</strong> – Active or heavy smoking disrupts insulin sensitivity</span>
          </li>
          <li>
            <img class="ri-img" src="https://images.unsplash.com/photo-1551836022-d5d88e9218df?w=64&h=64&fit=crop&crop=center" alt="Biological sex" loading="lazy"/>
            <span><strong>Biological Sex</strong> – Men have slightly higher baseline risk at comparable BMI</span>
          </li>
        </ul>
      </div>
    </div>
  </section>

  <section class="how-section" id="how">
    <div class="section-inner">
      <div class="section-eyebrow">How It Works</div>
      <h2>Four Steps to Your Result</h2>
      <p class="section-lead">
        RemiGuide combines a conversational interface with a clinical-grade machine learning model
        trained at Bells University of Technology.
      </p>
      <div class="steps-row">
        <div class="step-card">
          <img class="sc-img" src="https://images.unsplash.com/photo-1516321318423-f06f85e504b3?w=400&h=100&fit=crop&crop=center" alt="Conversation" loading="lazy"/>
          <div class="sc-body">
            <h3>Answer 8 Questions</h3>
            <p>RemiGuide guides you through a simple conversation collecting your key health metrics.</p>
          </div>
        </div>
        <div class="step-card">
          <img class="sc-img" src="https://images.unsplash.com/photo-1677442135703-1787eea5ce01?w=400&h=100&fit=crop&crop=center" alt="Machine learning" loading="lazy"/>
          <div class="sc-body">
            <h3>ML Processes Your Data</h3>
            <p>Your answers are fed into the stacking ensemble (RF + XGBoost + LightGBM) model locally.</p>
          </div>
        </div>
        <div class="step-card">
          <img class="sc-img" src="https://images.unsplash.com/photo-1551288049-bebda4e38f71?w=400&h=100&fit=crop&crop=center" alt="Risk score chart" loading="lazy"/>
          <div class="sc-body">
            <h3>Risk Score Generated</h3>
            <p>The model outputs a probability score. Anything above 94.0% is flagged as high risk.</p>
          </div>
        </div>
        <div class="step-card">
          <img class="sc-img" src="https://images.unsplash.com/photo-1554224155-8d04cb21cd6c?w=400&h=100&fit=crop&crop=center" alt="PDF report" loading="lazy"/>
          <div class="sc-body">
            <h3>Download Your Report</h3>
            <p>Get a full PDF report with your metrics, result, and personalised health guidance.</p>
          </div>
        </div>
      </div>
    </div>
  </section>

  <section class="cta-section">
    <div class="section-eyebrow">Take Action Today</div>
    <h2>Start Your Free Assessment</h2>
    <p>No account needed. Your data never leaves this device. Takes under 2 minutes.</p>
    <button class="btn-hero" onclick="openApp()">
      <span>Check My Diabetes Risk</span>
      <span>&#8594;</span>
    </button>
  </section>

  <footer>
    <p>
      <strong>RemiGuide</strong> – Diabetes Screening System<br/>
      Badekale Remilekun Oluwasegun · 2021/10681 · Bells University of Technology<br/>
      Supervisor: Mrs Olagunju · Department of Computer Science<br/><br/>
      <span style="font-size:.7rem;color:var(--muted)">
        This tool is for educational and early-awareness purposes only.
        It does not constitute a clinical diagnosis.
        Consult a qualified healthcare professional for formal evaluation.
      </span>
    </p>
  </footer>

</div>


<div id="appPage">

  <header class="app-header">
    <canvas class="ecg-canvas" id="ecgCanvas"></canvas>
    <div class="app-brand">
      <div class="app-icon">
        <img src="https://images.unsplash.com/photo-1559757148-5c350d0d3c56?w=68&h=68&fit=crop&crop=center" alt="RemiGuide"/>
      </div>
      <div>
        <div class="app-name">RemiGuide</div>
      </div>
    </div>
    <div class="app-header-right">
      <div class="model-badge">
        <div class="dot"></div>
        RF + XGBoost + LightGBM · 97% Accuracy
      </div>
      <button class="theme-btn" onclick="toggleTheme()" title="Toggle theme">🌙</button>
      <button class="btn-ghost" onclick="goHome()">&#8592; Home</button>
      <button class="btn-ghost" onclick="newSession()">+ New Assessment</button>
    </div>
  </header>

  <div class="progress-bar" id="progressBar">
    <div class="progress-steps" id="stepDots"></div>
    <div class="progress-track"><div class="progress-fill" id="progressFill"></div></div>
    <div class="progress-label" id="progressLabel">0 / 8 collected</div>
  </div>

  <div class="chat-wrap" id="chatWrap"></div>

  <div class="input-wrap" id="inputWrap">
    <div class="input-box">
      <textarea id="userInput" rows="1"
                placeholder="Type your answer here... (Enter to send)"
                onkeydown="handleKey(event)" oninput="autoResize(this)"></textarea>
      <button class="send-btn" id="sendBtn" onclick="sendMsg()" title="Send">
        <svg width="15" height="15" viewBox="0 0 24 24" fill="currentColor">
          <path d="M2.01 21L23 12 2.01 3 2 10l15 2-15 2z"/>
        </svg>
      </button>
    </div>
    <div class="input-footer">
      <span class="input-hint">Processed locally – never stored or shared.</span>
    </div>
  </div>

</div>

<div class="toast" id="toast"></div>


<script>
let SID = null;
let collectedCount = 0;
const TOTAL = 8;

function toggleTheme(){
  const html = document.documentElement;
  const isDark = html.getAttribute('data-theme') === 'dark';
  html.setAttribute('data-theme', isDark ? 'light' : 'dark');
  document.querySelectorAll('.theme-btn').forEach(b => {
    b.textContent = isDark ? '☀️' : '🌙';
  });
  localStorage.setItem('remiTheme', isDark ? 'light' : 'dark');
}
(function initTheme(){
  const saved = localStorage.getItem('remiTheme');
  if(saved){
    document.documentElement.setAttribute('data-theme', saved);
    document.querySelectorAll('.theme-btn').forEach(b => {
      b.textContent = saved === 'light' ? '☀️' : '🌙';
    });
  }
})();

function toggleMenu(){
  const ham = document.getElementById('hamburger');
  const menu = document.getElementById('mobileMenu');
  ham.classList.toggle('open');
  menu.classList.toggle('open');
}
function closeMenu(){
  document.getElementById('hamburger').classList.remove('open');
  document.getElementById('mobileMenu').classList.remove('open');
}

(function initTypewriter(){
  const phrases = [
    'Diabetes Risk\nin 2 Minutes',
    'Diabetes Risk\nBefore It Is Too Late',
    'Diabetes Risk\nWith Confidence',
    'Diabetes Risk\nToday',
  ];
  const el = document.getElementById('typewriterText');
  if(!el) return;
  let pi = 0, ci = 0, deleting = false;
  function tick(){
    const phrase = phrases[pi];
    if(!deleting){
      ci++;
      el.innerHTML = phrase.slice(0,ci).replace('\n','<br/>');
      if(ci === phrase.length){ deleting = true; setTimeout(tick, 2200); return; }
      setTimeout(tick, 55);
    } else {
      if(ci > 0){ ci--; el.innerHTML = phrase.slice(0,ci).replace('\n','<br/>'); setTimeout(tick, 28); }
      else { deleting = false; pi = (pi + 1) % phrases.length; setTimeout(tick, 400); }
    }
  }
  tick();
})();

function openApp(){
  document.getElementById('landingPage').style.display = 'none';
  const ap = document.getElementById('appPage');
  ap.classList.add('active');
  if(!SID) startAppSession();
  else document.getElementById('userInput').focus();
}
function goHome(){
  document.getElementById('appPage').classList.remove('active');
  document.getElementById('landingPage').style.display = 'flex';
}

(function initECG(){
  const canvas = document.getElementById('ecgCanvas');
  if(!canvas) return;
  const ctx = canvas.getContext('2d');
  let W, H, offset = 0;
  function resize(){ W = canvas.width = canvas.offsetWidth; H = canvas.height = canvas.offsetHeight; }
  resize();
  window.addEventListener('resize', resize);
  function ecgY(x){
    const t = ((x + offset) % W) / W;
    const s = t % 0.15 / 0.15;
    if(s < .3) return H/2;
    else if(s < .38) return H/2 - s*H*.6;
    else if(s < .45) return H/2 + (s-.38)*H*1.4;
    else if(s < .55) return H/2 - (s-.45)*H*.8;
    else if(s < .62) return H/2;
    else return H/2 + Math.sin((s-.62)*Math.PI*4)*4;
  }
  function draw(){
    ctx.clearRect(0,0,W,H);
    ctx.beginPath();
    ctx.strokeStyle = getComputedStyle(document.documentElement).getPropertyValue('--cyan').trim() || '#00d4ff';
    ctx.lineWidth = 1.5;
    for(let x=0;x<W;x++){
      const y = ecgY(x);
      x===0 ? ctx.moveTo(x,y) : ctx.lineTo(x,y);
    }
    ctx.stroke();
    offset = (offset + .6) % W;
    requestAnimationFrame(draw);
  }
  draw();
})();

function $(id){ return document.getElementById(id); }

function buildDots(){
  const c = $('stepDots');
  c.innerHTML = '';
  for(let i=0;i<TOTAL;i++){
    const d = document.createElement('div');
    d.className = 'step-dot';
    d.id = 'dot-'+i;
    c.appendChild(d);
  }
}

function updateProgress(n){
  $('progressFill').style.width = (n/TOTAL*100)+'%';
  $('progressLabel').textContent = n+' / '+TOTAL+' collected';
  for(let i=0;i<TOTAL;i++){
    const d = $('dot-'+i);
    if(!d) continue;
    d.className = 'step-dot' + (i < n ? ' done' : i === n ? ' active' : '');
  }
}

function md(text){
  return text
    .replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;')
    .replace(/\*\*(.*?)\*\*/g,'<strong>$1</strong>')
    .replace(/\*(.*?)\*/g,'<em>$1</em>')
    .replace(/---/g,'<hr style="border:none;border-top:1px solid var(--border);margin:10px 0"/>')
    .replace(/^\* (.+)$/gm,'<li>$1</li>')
    .replace(/(<li>[\s\S]*?<\/li>)+/g, m=>'<ul>'+m+'</ul>')
    .replace(/\n/g,'<br/>');
}

function appendMsg(role, html){
  const wrap = $('chatWrap');
  const avatarSrc = role === 'bot'
    ? 'https://images.unsplash.com/photo-1559757148-5c350d0d3c56?w=68&h=68&fit=crop&crop=center'
    : 'https://images.unsplash.com/photo-1612349317150-e413f6a5b16d?w=68&h=68&fit=crop&crop=faces';
  const div = document.createElement('div');
  div.className = 'msg '+role;
  div.innerHTML = `<div class="avatar"><img src="${avatarSrc}" alt="${role}"/></div><div class="bubble">${html}</div>`;
  wrap.appendChild(div);
  wrap.scrollTop = wrap.scrollHeight;
  return div;
}

function showTyping(){
  return appendMsg('bot','<div class="typing-dots"><span></span><span></span><span></span></div>');
}

function toast(msg, dur=2800){
  const t = $('toast');
  t.textContent = msg;
  t.classList.add('show');
  setTimeout(()=>t.classList.remove('show'), dur);
}

function genSID(){
  return 'xxxxxxxx-xxxx-4xxx-yxxx-xxxxxxxxxxxx'.replace(/[xy]/g,c=>{
    const r=Math.random()*16|0,v=c=='x'?r:(r&0x3|0x8);
    return v.toString(16);
  });
}

function startAppSession(){
  SID = genSID();
  collectedCount = 0;
  buildDots();
  updateProgress(0);
  $('chatWrap').innerHTML = '';
  fetch('/api/start',{
    method:'POST',
    headers:{'Content-Type':'application/json'},
    body:JSON.stringify({session_id:SID})
  }).then(r=>r.json()).then(d=>{
    appendMsg('bot', md(d.reply));
  }).catch(()=>{
    appendMsg('bot','Could not connect. Make sure the server is running.');
  });
  $('userInput').disabled = false;
  $('sendBtn').disabled   = false;
  $('userInput').placeholder = 'Type your answer here... (Enter to send)';
  setTimeout(()=>$('userInput').focus(), 100);
}

function newSession(){
  const wrap = $('chatWrap');
  collectedCount = 0;
  updateProgress(0);
  const div = document.createElement('div');
  div.style.cssText = 'text-align:center;padding:10px 0;font-size:.7rem;color:var(--sub);display:flex;align-items:center;gap:8px';
  div.innerHTML = '<div style="flex:1;height:1px;background:var(--border)"></div>New Assessment<div style="flex:1;height:1px;background:var(--border)"></div>';
  wrap.appendChild(div);
  startAppSession();
}

async function sendMsg(){
  const inp = $('userInput');
  const txt = inp.value.trim();
  if(!txt) return;
  appendMsg('user', md(txt));
  inp.value = '';
  autoResize(inp);

  const typing = showTyping();
  $('sendBtn').disabled = true;

  try{
    const res = await fetch('/api/chat',{
      method:'POST',
      headers:{'Content-Type':'application/json'},
      body:JSON.stringify({session_id:SID, message:txt})
    });
    const data = await res.json();
    typing.remove();

    if(data.collected_count !== undefined){
      collectedCount = data.collected_count;
      updateProgress(collectedCount);
    }

    appendMsg('bot', md(data.reply));

    if(data.ready && data.result){
      appendResultCard(data.result, data.features);
      $('userInput').disabled = true;
      $('sendBtn').disabled   = true;
      $('userInput').placeholder = 'Assessment complete. Start a new session to reassess.';
      return;
    }
  } catch(e){
    typing.remove();
    appendMsg('bot','Connection error. Please try again.');
  }
  $('sendBtn').disabled = false;
  $('userInput').focus();
}

function handleKey(e){
  if(e.key==='Enter'&&!e.shiftKey){e.preventDefault();sendMsg();}
}
function autoResize(el){
  el.style.height = 'auto';
  el.style.height = Math.min(el.scrollHeight, 110)+'px';
}

function appendResultCard(result, features){
  const pct    = (result.probability*100).toFixed(1);
  const isDiab = result.prediction === 1;
  const cls    = isDiab ? 'risk' : 'safe';
  const badge  = isDiab ? 'High Risk' : 'Low Risk';
  const barPct = Math.min(result.probability*100, 100).toFixed(1);
  const smokeL = ['Never','Not Current','Ever','Former','Currently Smoking'];
  const smokeV = smokeL[Math.round(features.smoking_history)] || 'Unknown';
  const resultImgSrc = isDiab
    ? 'https://images.unsplash.com/photo-1576091160550-2173dba999ef?w=104&h=104&fit=crop&crop=center'
    : 'https://images.unsplash.com/photo-1512678080530-7760d81faba6?w=104&h=104&fit=crop&crop=center';

  const wrap = $('chatWrap');
  const row  = document.createElement('div');
  row.className = 'msg bot';
  row.style.maxWidth = '680px';
  row.innerHTML = `
    <div class="avatar"><img src="https://images.unsplash.com/photo-1559757148-5c350d0d3c56?w=68&h=68&fit=crop&crop=center" alt="bot"/></div>
    <div style="flex:1;min-width:0">
      <div class="result-card ${cls}">
        <div class="rc-header">
          <div>
            <div class="rc-badge">${badge}</div>
            <div class="rc-score">${pct}%</div>
            <div class="rc-label">${isDiab?'Diabetes Risk Detected':'No Significant Risk Detected'}</div>
            <div class="rc-meta">Threshold: 94.0% · Model accuracy: 97.0% · ROC-AUC: 0.979</div>
          </div>
          <img class="rc-result-img" src="${resultImgSrc}" alt="result"/>
        </div>
        <div class="rc-bar">
          <div class="rc-bar-fill" id="rcBarFill" style="width:0%"></div>
        </div>
        <div class="rc-metrics">
          <div class="rc-chip"><span>HbA1c</span>${features.hbA1c_level}%</div>
          <div class="rc-chip"><span>Glucose</span>${features.blood_glucose_level} mg/dL</div>
          <div class="rc-chip"><span>BMI</span>${features.bmi}</div>
          <div class="rc-chip"><span>Age</span>${features.age} yrs</div>
          <div class="rc-chip"><span>Hypertension</span>${features.hypertension?'Yes':'No'}${(result.unconfirmed||[]).includes('hypertension')?' (not confirmed)':''}</div>
          <div class="rc-chip"><span>Smoking</span>${smokeV}</div>
        </div>
        <div class="rc-actions">
          <button class="btn-primary" onclick="downloadReport('${encodeReportData(result,features)}')">
            Download PDF Report
          </button>
          <button class="btn-secondary" onclick="newSession()">
            New Assessment
          </button>
        </div>
      </div>
    </div>`;
  wrap.appendChild(row);
  wrap.scrollTop = wrap.scrollHeight;
  setTimeout(()=>{
    const b = document.getElementById('rcBarFill');
    if(b) b.style.width = barPct+'%';
  }, 100);
  toast('Assessment complete!');
}

function encodeReportData(result, features){
  const obj = JSON.stringify({result, features, ts: new Date().toLocaleString()});
  return btoa(unescape(encodeURIComponent(obj)));
}

function downloadReport(b64){
  const {result, features, ts} = JSON.parse(decodeURIComponent(escape(atob(b64))));
  const isDiab  = result.prediction === 1;
  const pct     = (result.probability*100).toFixed(1);
  const smokeL  = ['Never','Not Current','Ever','Former','Currently Smoking'];
  const gendL   = features.gender === 1 ? 'Male' : 'Female';
  const smokeV  = smokeL[Math.round(features.smoking_history)] || 'Unknown';
  const patName = features.patient_name || 'Not provided';

  const hba1cStatus =
    features.hbA1c_level >= 6.5  ? 'Above diagnostic threshold (6.5% and above)' :
    features.hbA1c_level >= 5.7  ? 'Pre-diabetic range (5.7 to 6.4%)' :
                                     'Normal (below 5.7%)';
  const glucStatus =
    features.blood_glucose_level >= 126 ? 'Above diagnostic threshold (126 mg/dL and above)' :
    features.blood_glucose_level >= 100  ? 'Pre-diabetic range (100 to 125 mg/dL)' :
                                            'Normal (below 100 mg/dL)';
  const bmiStatus =
    features.bmi >= 30 ? 'Obese (30 and above)' :
    features.bmi >= 25 ? 'Overweight (25 to 29.9)' :
                          'Healthy (18.5 to 24.9)';

  const riskColor = isDiab ? '#cc2244' : '#009955';
  const riskBg    = isDiab ? '#fff0f2' : '#f0fff8';

  const html = `<!DOCTYPE html>
<html><head><meta charset="UTF-8"/>
<title>RemiGuide Screening Report</title>
<style>
*{box-sizing:border-box;margin:0;padding:0}
body{font-family:'Segoe UI',Arial,sans-serif;color:#1a2035;padding:40px 48px;max-width:720px;margin:0 auto}
.header{display:flex;justify-content:space-between;align-items:flex-start;margin-bottom:28px;padding-bottom:18px;border-bottom:2px solid #e0e8f5}
.logo{display:flex;align-items:center;gap:10px}
.logo-icon{width:42px;height:42px;border-radius:10px;overflow:hidden;flex-shrink:0}
.logo-icon img{width:100%;height:100%;object-fit:cover}
.logo-name{font-size:1.3rem;font-weight:800;color:#001840;letter-spacing:-.02em}
.logo-sub{font-size:.68rem;color:#667;text-transform:uppercase;letter-spacing:.08em}
.header-meta{text-align:right;font-size:.72rem;color:#667;line-height:1.7}
.header-meta strong{color:#334;font-size:.78rem}
.result-box{border-radius:10px;padding:22px 26px;margin-bottom:24px;border:2px solid ${riskColor};background:${riskBg}}
.res-badge{display:inline-block;font-size:.65rem;font-weight:700;text-transform:uppercase;letter-spacing:.08em;padding:3px 10px;border-radius:99px;background:${riskColor};color:#fff;margin-bottom:8px}
.res-score{font-size:2.4rem;font-weight:800;color:${riskColor};letter-spacing:-.04em;line-height:1;margin-bottom:3px}
.res-label{font-size:.9rem;font-weight:600;color:#334;margin-bottom:3px}
.res-meta{font-size:.7rem;color:#889;margin-bottom:12px}
.res-bar{background:#e8eef5;height:9px;border-radius:99px;overflow:hidden}
.res-bar-inner{height:100%;border-radius:99px;width:${Math.min(parseFloat(pct),100)}%;background:linear-gradient(90deg,#00cc77,#ffaa00,#cc2244)}
h3{font-size:.8rem;font-weight:700;color:#334;text-transform:uppercase;letter-spacing:.06em;margin:20px 0 10px;padding-bottom:6px;border-bottom:1px solid #dde4f0}
table{width:100%;border-collapse:collapse;font-size:.82rem}
th{background:#f0f4fb;text-align:left;padding:7px 11px;font-size:.7rem;font-weight:600;color:#556;text-transform:uppercase;letter-spacing:.04em}
td{padding:8px 11px;border-bottom:1px solid #e8edf5;vertical-align:top;color:#334}
td:first-child{font-weight:500;color:#223;width:38%}
.perf-grid{display:grid;grid-template-columns:repeat(4,1fr);gap:10px;margin-bottom:4px}
.perf-box{background:#f5f8ff;border:1px solid #dde4f2;border-radius:7px;padding:10px;text-align:center}
.perf-box .val{font-size:1.2rem;font-weight:800;color:#0044aa}
.perf-box .lbl{font-size:.62rem;color:#778;text-transform:uppercase;letter-spacing:.05em;margin-top:2px}
.disclaimer{background:#fffbe6;border:1px solid #e8c840;border-radius:7px;padding:12px 15px;font-size:.76rem;color:#554400;margin-top:20px;line-height:1.6}
.footer{margin-top:24px;padding-top:12px;border-top:1px solid #dde4f0;font-size:.65rem;color:#aab;text-align:center;line-height:1.8}
@media print{body{padding:24px 32px}.no-print{display:none}}
</style>
</head><body>
<div class="no-print" style="background:#f0f4fb;border:1px solid #dde4f2;border-radius:8px;padding:12px 16px;margin-bottom:20px;font-size:.8rem;color:#445;display:flex;align-items:center;justify-content:space-between;gap:12px">
  <span>Your report is ready. Use your browser's Print dialog to save it as a PDF.</span>
  <button onclick="window.print()" style="background:linear-gradient(135deg,#0088cc,#0055aa);color:#fff;border:none;border-radius:6px;padding:8px 18px;font-size:.78rem;font-weight:700;cursor:pointer">Print / Save as PDF</button>
</div>
<div class="header">
  <div class="logo">
    <div class="logo-icon"><img src="https://images.unsplash.com/photo-1559757148-5c350d0d3c56?w=84&h=84&fit=crop&crop=center" alt="RemiGuide"/></div>
    <div>
      <div class="logo-name">RemiGuide</div>
      <div class="logo-sub">Diabetes Screening System</div>
    </div>
  </div>
  <div class="header-meta">
    <strong>Screening Report</strong><br/>
    Patient: ${patName}<br/>
    ${ts}<br/>
    Bells University of Technology
  </div>
</div>
<div class="result-box">
  <div class="res-badge">${isDiab?'High Diabetes Risk':'Low Diabetes Risk'}</div>
  <div class="res-score">${pct}%</div>
  <div class="res-label">${isDiab?'Diabetes Risk Detected':'No Significant Risk Detected'}</div>
  <div class="res-meta">Classification threshold: 94.0% – Stacking Ensemble (RF + XGBoost + LightGBM)</div>
  <div class="res-bar"><div class="res-bar-inner"></div></div>
</div>
<h3>Patient Health Data</h3>
<table>
  <tr><th>Feature</th><th>Value</th><th>Clinical Reference</th></tr>
  <tr><td>Patient Name</td><td>${patName}</td><td>Self-reported</td></tr>
  <tr><td>Gender</td><td>${gendL}</td><td>Biological sex</td></tr>
  <tr><td>Age</td><td>${features.age} years</td><td>Risk increases significantly after 45</td></tr>
  <tr><td>Hypertension</td><td>${features.hypertension?'Yes':'No'}${(result.unconfirmed||[]).includes('hypertension')?' (not confirmed)':''}</td><td>Associated with insulin resistance</td></tr>
  <tr><td>Heart Disease</td><td>${features.heart_disease?'Yes':'No'}${(result.unconfirmed||[]).includes('heart_disease')?' (not confirmed)':''}</td><td>Cardiovascular comorbidity</td></tr>
  <tr><td>Smoking History</td><td>${smokeV}</td><td>Metabolic risk factor</td></tr>
  <tr><td>BMI</td><td>${features.bmi} kg/m2</td><td>${bmiStatus}</td></tr>
  <tr><td>HbA1c Level</td><td>${features.hbA1c_level}%</td><td>${hba1cStatus}</td></tr>
  <tr><td>Blood Glucose</td><td>${features.blood_glucose_level} mg/dL</td><td>${glucStatus}</td></tr>
</table>
<h3>Model Performance Metrics</h3>
<div class="perf-grid">
  <div class="perf-box"><div class="val">97.0%</div><div class="lbl">Accuracy</div></div>
  <div class="perf-box"><div class="val">91.9%</div><div class="lbl">Precision</div></div>
  <div class="perf-box"><div class="val">71.4%</div><div class="lbl">Recall</div></div>
  <div class="perf-box"><div class="val">0.979</div><div class="lbl">ROC-AUC</div></div>
</div>
<h3>Methodology</h3>
<table>
  <tr><th>Component</th><th>Details</th></tr>
  <tr><td>Architecture</td><td>Stacking Ensemble (Level-0: RF, XGBoost, LightGBM – Level-1: Logistic Regression)</td></tr>
  <tr><td>Training Dataset</td><td>100,000 clinical patient records (iammustafatz, 2023)</td></tr>
  <tr><td>Class Imbalance</td><td>Handled via model-level class weighting (ratio 1:10.8)</td></tr>
  <tr><td>Threshold</td><td>0.940 – tuned via precision-recall curve optimisation</td></tr>
  <tr><td>Validation</td><td>Stratified 75,000/25,000 train-test split</td></tr>
  <tr><td>MCC</td><td>0.798 (robust metric for class imbalance)</td></tr>
</table>
<div class="disclaimer">
  <strong>Medical Disclaimer:</strong> This report was generated by RemiGuide, an ML-powered screening tool
  developed at Bells University of Technology as an academic research project. It is intended for educational
  and early-awareness purposes only and does <strong>not</strong> constitute a clinical diagnosis. The model
  achieves 97% accuracy on held-out test data but has not been validated in a prospective clinical trial.
  Please consult a qualified healthcare professional for a formal evaluation and diagnosis.
</div>
<div class="footer">
  RemiGuide – Badekale Remilekun Oluwasegun – 2021/10681 – Bells University of Technology<br/>
  Supervisor: Mrs Olagunju – Department of Computer Science – ${new Date().getFullYear()}
</div>
</body></html>`;

  const blob = new Blob([html], {type:'text/html;charset=utf-8'});
  const url  = URL.createObjectURL(blob);
  const win  = window.open(url, '_blank');
  if(!win) toast('Pop-up blocked. Please allow pop-ups for this site.');
}
</script>
</body>
</html>"""


@app.get("/", response_class=HTMLResponse)
async def index():
    return HTMLResponse(content=HTML_PAGE)


@app.post("/api/start")
async def api_start(request: Request):
    body  = await request.json()
    sid   = body.get("session_id", str(uuid.uuid4()))
    reply = engine.new_session(sid)
    return JSONResponse({"session_id": sid, "reply": reply})


QUICK_BTNS_MAP = {
    "gender":              ["Male", "Female"],
    "hypertension":        ["Yes", "No", "Not sure"],
    "heart_disease":       ["Yes", "No", "Not sure"],
    "smoking_history":     ["Never", "Former", "Current", "Not current"],
    "bmi":                 [],
    "age":                 [],
    "hbA1c_level":         [],
    "blood_glucose_level": [],
    "patient_name":        [],
}

@app.post("/api/chat")
async def api_chat(request: Request):
    body    = await request.json()
    sid     = body.get("session_id")
    message = body.get("message", "").strip()

    if not message:
        return JSONResponse({"reply": "Please type your response.", "ready": False})

    result = engine.reply(sid, message)
    response_data = {
        "reply":           result["text"],
        "collected_count": len(result["features"]),
        "ready":           result["ready"],
        "features":        result["features"],
        "quick_btns":      [],
        "result":          None,
    }

    if result["ready"] and result["features"]:
        try:
            pred = predict(result["features"])
            unconfirmed = engine.sessions.get(sid, {}).get("unconfirmed", [])
            pred["unconfirmed"] = list(unconfirmed)
            commentary = engine.get_result_commentary(
                result["features"], pred["prediction"], pred["probability"], unconfirmed
            )
            response_data["reply"]  = commentary
            response_data["result"] = pred
        except RuntimeError as e:
            response_data["reply"] = (
                f"Model error: {e}\n\n"
                "Please ensure model.pkl is in the same folder as main.py."
            )
        return JSONResponse(response_data)

    sess     = engine.sessions.get(sid, {})
    step_idx = sess.get("step", 0)
    if step_idx < len(STEPS):
        key = STEPS[step_idx]["key"]
        response_data["quick_btns"] = QUICK_BTNS_MAP.get(key, [])

    return JSONResponse(response_data)


if __name__ == "__main__":
    import uvicorn
    print("\n+======================================+")
    print("|  RemiGuide starting on port 8000     |")
    print("|  Open: http://localhost:8000          |")
    print("+======================================+\n")
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=False)