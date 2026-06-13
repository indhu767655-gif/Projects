import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import base64, os, hashlib, re, random, time
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from datetime import datetime

st.set_page_config(page_title="AI Job Market Analysis", page_icon="🤖", layout="wide", initial_sidebar_state="expanded")

def get_bg():
    for name in ["bg.png","bg.jpg","bg.jpeg"]:
        if os.path.exists(name):
            with open(name,"rb") as f: return base64.b64encode(f.read()).decode(), name.split(".")[-1]
    return None, None

b64, ext = get_bg()
bg_css = f'url("data:image/{ext};base64,{b64}") center/cover no-repeat fixed' if b64 else "linear-gradient(135deg,#a8d8f0 0%,#c8eaf8 40%,#e0f4ff 100%)"

st.markdown(f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Raleway:wght@300;400;600;700;800&family=Josefin+Sans:wght@300;400;600;700&display=swap');
html,body,[data-testid="stAppViewContainer"]{{background:{bg_css};font-family:'Raleway',sans-serif;}}
#MainMenu,footer,header,[data-testid="stToolbar"]{{visibility:hidden;display:none;}}
[data-testid="stSidebar"]{{background:linear-gradient(180deg,rgba(10,60,100,0.92) 0%,rgba(15,80,130,0.92) 100%) !important;border-right:1px solid rgba(100,200,255,0.3) !important;}}
[data-testid="stSidebar"] *{{color:#cceeff !important;}}
[data-testid="stSidebar"] .stSelectbox>div>div{{background:rgba(10,50,90,0.85)!important;border-color:rgba(100,200,255,0.4)!important;}}
.main .block-container{{background:rgba(235,248,255,0.88);border-radius:20px;padding:28px 32px;max-width:1400px;backdrop-filter:blur(8px);border:1px solid rgba(100,180,255,0.25);box-shadow:0 8px 40px rgba(0,100,200,0.12);}}
[data-testid="stTextInput"]>div>div>input,[data-testid="stTextArea"]>div>div>textarea{{background:rgba(220,240,255,0.7)!important;border:1.5px solid rgba(80,160,220,0.5)!important;border-radius:10px!important;color:#0a3a5c!important;font-family:'Raleway',sans-serif!important;caret-color:#0a7ad1;}}
[data-testid="stTextInput"]>div>div>input:focus,[data-testid="stTextArea"]>div>div>textarea:focus{{border-color:#1a90e0!important;box-shadow:0 0 14px rgba(30,140,230,0.25)!important;outline:none!important;background:rgba(210,238,255,0.9)!important;}}
[data-testid="stTextInput"] label,[data-testid="stTextArea"] label{{color:#0a4a7a!important;font-size:.85rem!important;font-weight:600!important;letter-spacing:.5px!important;}}
.stButton>button{{background:linear-gradient(135deg,#1a80c8,#2aabf0)!important;color:#ffffff!important;font-family:'Josefin Sans',sans-serif!important;font-weight:700!important;font-size:.82rem!important;letter-spacing:2px!important;border:none!important;border-radius:12px!important;padding:12px 28px!important;cursor:pointer!important;transition:all .3s!important;box-shadow:0 4px 18px rgba(30,140,230,.35)!important;text-transform:uppercase!important;}}
.stButton>button:hover{{background:linear-gradient(135deg,#1572b6,#1e9fe0)!important;box-shadow:0 6px 26px rgba(20,120,220,.5)!important;transform:translateY(-2px)!important;}}
.card{{background:linear-gradient(135deg,rgba(215,240,255,.95),rgba(235,250,255,.95));border:1px solid rgba(80,160,230,.3);border-radius:16px;padding:20px 22px;margin-bottom:14px;box-shadow:0 4px 16px rgba(0,100,200,.08);}}
.metric-card{{background:linear-gradient(135deg,rgba(200,235,255,.9),rgba(220,245,255,.9));border:1px solid rgba(80,160,230,.35);border-radius:16px;padding:18px 20px;text-align:center;transition:transform .2s;box-shadow:0 4px 16px rgba(0,100,200,.1);}}
.metric-card:hover{{transform:translateY(-3px);box-shadow:0 8px 24px rgba(0,120,220,.18);}}
.metric-val{{font-family:'Josefin Sans',sans-serif;font-size:1.8rem;font-weight:700;color:#0a5fa0;text-shadow:0 1px 8px rgba(0,120,200,.2);}}
.metric-lbl{{font-size:.72rem;color:#4a8ab0;letter-spacing:1.5px;margin-top:4px;font-weight:600;text-transform:uppercase;}}
.section-hdr{{font-family:'Josefin Sans',sans-serif;font-size:.95rem;color:#0a5fa0;border-bottom:2px solid rgba(30,140,230,.3);padding-bottom:8px;margin:24px 0 16px;letter-spacing:2.5px;font-weight:700;text-transform:uppercase;}}
.skill-match{{display:inline-block;background:rgba(30,130,230,.12);border:1.5px solid #1a90e0;color:#0a4a8a;border-radius:20px;padding:4px 14px;font-size:.78rem;margin:3px;font-family:'Raleway',sans-serif;font-weight:600;}}
.skill-miss{{display:inline-block;background:rgba(220,80,60,.1);border:1.5px solid #e05040;color:#8a2a20;border-radius:20px;padding:4px 14px;font-size:.78rem;margin:3px;font-family:'Raleway',sans-serif;font-weight:600;}}
.score-ring{{font-family:'Josefin Sans',sans-serif;font-size:3rem;font-weight:700;text-align:center;padding:20px;border-radius:50%;width:130px;height:130px;display:flex;align-items:center;justify-content:center;margin:0 auto 10px;}}
.score-high{{color:#0a6ea0;border:4px solid #1a90e0;box-shadow:0 0 30px rgba(30,144,230,.4);background:rgba(180,230,255,.4);}}
.score-mid{{color:#8a6000;border:4px solid #f0a800;box-shadow:0 0 30px rgba(240,168,0,.35);background:rgba(255,230,150,.3);}}
.score-low{{color:#8a2020;border:4px solid #e04040;box-shadow:0 0 30px rgba(220,60,60,.35);background:rgba(255,200,200,.3);}}
.suggestion-box{{background:rgba(210,238,255,.65);border:1px solid rgba(80,160,230,.3);border-left:4px solid #1a90e0;border-radius:10px;padding:14px 18px;margin:8px 0;color:#0a3a5c;font-size:.9rem;line-height:1.6;backdrop-filter:blur(4px);}}
.chat-user{{background:rgba(30,140,230,.15);border-radius:14px 14px 4px 14px;padding:10px 16px;margin:6px 0 6px 40px;color:#0a3a5c;font-size:.88rem;text-align:right;}}
.chat-bot{{background:rgba(200,235,255,.7);border-radius:14px 14px 14px 4px;padding:10px 16px;margin:6px 40px 6px 0;color:#0a3a5c;font-size:.88rem;border-left:3px solid #1a90e0;}}
.gap-card{{background:rgba(255,235,200,.7);border:1px solid rgba(240,160,30,.4);border-left:4px solid #f0a800;border-radius:10px;padding:12px 16px;margin:6px 0;color:#5a3800;font-size:.88rem;}}
.filter-box{{background:rgba(210,238,255,.6);border:1px solid rgba(80,160,230,.3);border-radius:14px;padding:16px 20px;margin-bottom:16px;}}
.history-card{{background:rgba(210,238,255,.7);border:1px solid rgba(80,160,230,.3);border-left:4px solid #1a90e0;border-radius:10px;padding:10px 16px;margin:6px 0;color:#0a3a5c;font-size:.85rem;}}
</style>""", unsafe_allow_html=True)

# ── AUTH ───────────────────────────────────────────────────────────────────────
USERS = {
    "admin":   hashlib.sha256(b"admin123").hexdigest(),
    "student": hashlib.sha256(b"bca2024").hexdigest(),
    "demo":    hashlib.sha256(b"demo").hexdigest(),
    "indhu":   hashlib.sha256(b"indhu123").hexdigest(),
}

for k,v in {"logged_in":False,"username":"","resume_text":"","jd_text":"","match_done":False,
            "chat_history":[],"score":0,"matched_sk":[],"missing_sk":[],"jd_skills":[],
            "user_history":{}}.items():
    if k not in st.session_state: st.session_state[k]=v

def log_history(username, action, detail=""):
    if username not in st.session_state.user_history:
        st.session_state.user_history[username] = []
    st.session_state.user_history[username].append({
        "time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "action": action,
        "detail": detail
    })

# ══════════════════════════════════════════════════════════════════════════════ LOGIN
if not st.session_state.logged_in:
    st.markdown("""<style>
    @import url('https://fonts.googleapis.com/css2?family=Raleway:wght@300;400;600;700;800&family=Josefin+Sans:wght@300;400;600;700&display=swap');
    html, body { overflow:hidden !important; height:100vh !important; margin:0 !important; padding:0 !important; }
    [data-testid="stAppViewContainer"] { background: url('https://wallpaperaccess.com/full/8908463.jpg') center/cover no-repeat fixed !important; }
    [data-testid="stMain"], .main { background:transparent !important; }
    .main .block-container { background:transparent !important; padding:0 !important; max-width:100vw !important; border-radius:0 !important; box-shadow:none !important; border:none !important; }
    ::-webkit-scrollbar { display:none !important; } * { scrollbar-width:none !important; }
    [data-testid="stHorizontalBlock"] { justify-content:center !important; }
    [data-testid="stHorizontalBlock"] > div:nth-child(2) { background:transparent !important; border:none !important; box-shadow:none !important; padding:0 !important; margin-top:calc(50vh - 310px) !important; }
    [data-testid="stTextInput"] > label { color:#003a6e !important; font-size:.78rem !important; font-weight:800 !important; letter-spacing:3px !important; font-family:'Josefin Sans',sans-serif !important; text-transform:uppercase !important; text-shadow:0 1px 4px rgba(255,255,255,0.8), 0 0 12px rgba(255,255,255,0.6) !important; }
    [data-testid="stTextInput"] > div > div > input { background:rgba(255,255,255,0.55) !important; border:1.5px solid rgba(30,120,200,0.45) !important; border-radius:14px !important; color:#00264d !important; font-family:'Raleway',sans-serif !important; font-size:.98rem !important; font-weight:600 !important; caret-color:#0a5fa0 !important; backdrop-filter:blur(16px) !important; box-shadow:0 2px 16px rgba(0,100,200,0.15) !important; }
    [data-testid="stTextInput"] > div > div > input:focus { border-color:rgba(10,100,200,0.7) !important; box-shadow:0 0 20px rgba(30,120,220,.3) !important; background:rgba(255,255,255,0.72) !important; }
    [data-testid="stTextInput"] button { background:transparent !important; border:none !important; color:rgba(0,80,160,.65) !important; }
    .stButton > button { width:100% !important; background:linear-gradient(135deg,rgba(10,100,190,0.75),rgba(30,150,240,0.75)) !important; color:#ffffff !important; font-family:'Josefin Sans',sans-serif !important; font-weight:700 !important; font-size:.88rem !important; letter-spacing:4px !important; border:1.5px solid rgba(100,190,255,0.6) !important; border-radius:14px !important; padding:14px !important; margin-top:10px !important; backdrop-filter:blur(16px) !important; box-shadow:0 4px 24px rgba(0,100,220,0.3) !important; transition:all .3s !important; text-transform:uppercase !important; }
    .stButton > button:hover { background:linear-gradient(135deg,rgba(10,110,210,0.92),rgba(40,165,255,0.92)) !important; box-shadow:0 6px 32px rgba(20,140,255,.45) !important; transform:translateY(-2px) !important; }
    [data-testid="stAlert"] { background:rgba(255,255,255,.35) !important; border:1px solid rgba(200,60,60,.4) !important; color:#5a0000 !important; border-radius:10px !important; backdrop-filter:blur(10px) !important; }
    </style>""", unsafe_allow_html=True)
    col_l, col_c, col_r = st.columns([1, 1.3, 1])
    with col_c:
        st.markdown("""<div style="text-align:center; margin-bottom:28px;"><div style="font-size:3rem; filter:drop-shadow(0 2px 12px rgba(0,80,180,0.4));">🤖</div><div style="font-family:'Josefin Sans',sans-serif; font-size:1.9rem; font-weight:700; color:#002f5e; letter-spacing:5px; margin-top:10px; text-shadow:0 2px 20px rgba(255,255,255,0.9), 0 0 40px rgba(180,220,255,.6);">AI JOB MARKET</div><div style="font-family:'Josefin Sans',sans-serif; font-size:.82rem; font-weight:400; color:#004080; letter-spacing:6px; margin-top:6px; text-shadow:0 1px 10px rgba(255,255,255,0.8);">ANALYSIS SYSTEM</div><div style="width:55%; height:2px; background:linear-gradient(90deg,transparent,rgba(10,100,200,0.5),transparent); margin:14px auto 10px;"></div><div style="font-size:.68rem; color:#003a6e; letter-spacing:3px; text-shadow:0 1px 6px rgba(255,255,255,0.7); font-weight:700; font-family:'Josefin Sans',sans-serif;">BCA FINAL YEAR PROJECT &nbsp;·&nbsp; 2024</div></div>""", unsafe_allow_html=True)
        uname = st.text_input("👤  Username", placeholder="")
        pwd   = st.text_input("🔐  Password", type="password", placeholder="")
        if st.button("⚡  LOGIN  →", use_container_width=True):
            h = hashlib.sha256(pwd.strip().encode()).hexdigest()
            if USERS.get(uname.strip()) == h:
                st.session_state.logged_in = True
                st.session_state.username = uname.strip()
                log_history(uname.strip(), "LOGIN", f"Logged in at {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
                st.rerun()
            else: st.error("❌ Invalid credentials")
    st.stop()

# ══════════════════════════════════════════════════════════════════════════════ DATASET
@st.cache_data
def make_dataset():
    np.random.seed(42); N=600
    roles=["ML Engineer","Data Scientist","AI Researcher","NLP Engineer","Computer Vision Eng","Data Analyst","MLOps Engineer","AI Product Manager","Deep Learning Eng","Robotics Engineer"]
    industries=["Technology","Finance","Healthcare","Retail","Automotive","Education","Government","Media","Energy","Consulting"]
    skills=["Python","TensorFlow","PyTorch","SQL","Spark","AWS","Azure","Docker","Kubernetes","Scikit-learn","Hugging Face","LangChain","Power BI","Tableau","Java"]
    exp_lvls=["Entry (0-2 yrs)","Mid (3-5 yrs)","Senior (6-9 yrs)","Lead (10+ yrs)"]
    locs=["Bengaluru","Mumbai","Hyderabad","Chennai","Pune","Delhi NCR","Remote","Kolkata","Ahmedabad","Noida"]
    domains=["AI/ML","Data Engineering","NLP","Computer Vision","MLOps","Analytics","Robotics","GenAI"]
    domain_skills={"AI/ML":["Python","TensorFlow","PyTorch","Scikit-learn","Keras","XGBoost","AutoML"],"Data Engineering":["SQL","Spark","Hadoop","Airflow","Kafka","dbt","BigQuery"],"NLP":["Hugging Face","LangChain","NLTK","spaCy","Transformers","BERT","GPT"],"Computer Vision":["OpenCV","YOLO","CNN","PyTorch","TensorFlow","Detectron2","ResNet"],"MLOps":["Docker","Kubernetes","MLflow","Airflow","AWS","Azure","CI/CD"],"Analytics":["Power BI","Tableau","SQL","Excel","Python","R","Looker"],"Robotics":["ROS","C++","Python","SLAM","OpenCV","Gazebo","Arduino"],"GenAI":["LangChain","OpenAI","LlamaIndex","RAG","Prompt Engineering","Vector DB","HuggingFace"]}
    exp=np.random.choice(exp_lvls,N,p=[0.25,0.35,0.28,0.12])
    sal=np.where(exp=="Lead (10+ yrs)",np.random.uniform(35,80,N),np.where(exp=="Senior (6-9 yrs)",np.random.uniform(18,45,N),np.where(exp=="Mid (3-5 yrs)",np.random.uniform(8,22,N),np.random.uniform(3,10,N))))
    assigned_domains=np.random.choice(domains,N)
    assigned_skills=[random.choice(domain_skills[d]) for d in assigned_domains]
    return pd.DataFrame({"Year":np.random.choice(range(2019,2025),N),"Role":np.random.choice(roles,N),"Industry":np.random.choice(industries,N),"Experience":exp,"Location":np.random.choice(locs,N),"Domain":assigned_domains,"Primary_Skill":assigned_skills,"Salary_LPA":np.round(sal,1),"Job_Openings":np.random.randint(50,2000,N),"Remote_Friendly":np.random.choice(["Yes","No","Hybrid"],N,p=[0.45,0.25,0.30]),"Satisfaction":np.random.randint(55,100,N),"Time_to_Hire":np.random.randint(7,90,N)}), domain_skills

df, DOMAIN_SKILLS = make_dataset()
ALL_MARKET_SKILLS=["python","sql","machine learning","deep learning","tensorflow","pytorch","scikit-learn","nlp","computer vision","aws","azure","gcp","docker","kubernetes","spark","hadoop","tableau","power bi","excel","java","scala","r","data analysis","statistics","hugging face","langchain","mlops","git","api","flask","fastapi","opencv","transformers","llm","data visualization","feature engineering","a/b testing","pandas","numpy","matplotlib","keras","xgboost","airflow","kafka","dbt","ros","openai","rag","bert","gpt","yolo","cnn","mlflow","looker","bigquery","spacy","nltk"]

def sfig(fig, title=""):
    if title: fig.update_layout(title=dict(text=title,font=dict(family="Josefin Sans",size=13,color="#0a5fa0")))
    fig.update_layout(paper_bgcolor="rgba(230,245,255,0.5)",plot_bgcolor="rgba(210,238,255,0.35)",font=dict(color="#0a3a5c",family="Raleway"),margin=dict(l=10,r=10,t=40,b=10),legend=dict(bgcolor="rgba(220,240,255,0.5)"))
    fig.update_xaxes(gridcolor="rgba(30,120,220,.12)",zerolinecolor="rgba(30,120,220,.18)")
    fig.update_yaxes(gridcolor="rgba(30,120,220,.12)",zerolinecolor="rgba(30,120,220,.18)")
    return fig

BLU=px.colors.sequential.Blues[2:]

# ══════════════════════════════════════════════════════════════════════════════ SIDEBAR
with st.sidebar:
    st.markdown(f"""<div style="text-align:center;padding:14px 0 20px"><div style="font-family:'Josefin Sans',sans-serif;font-size:1rem;color:#7dd6ff;font-weight:700;text-shadow:0 0 12px rgba(100,200,255,.5);letter-spacing:3px">🤖 AI JOB MARKET</div><div style="font-size:.7rem;color:#88bbdd;letter-spacing:3px;margin-top:3px;font-family:'Josefin Sans',sans-serif;">ANALYSIS SYSTEM</div><div style="margin-top:10px;background:rgba(30,120,200,.2);border:1px solid rgba(100,180,255,.35);border-radius:8px;padding:7px;font-size:.78rem;color:#aaddff;letter-spacing:2px;">👤 {st.session_state.username.upper()}</div></div>""", unsafe_allow_html=True)
    page = st.selectbox("📊 NAVIGATE",[
        "🏠 Overview Dashboard",
        "📄 Resume Matcher & Scorer",
        "📝 Resume Maker",
        "🛠️ Skills & Demand",
        "🌍 Location Job Insights",
        "📊 Skill Gap Recommender",
        "🎛️ Interactive Filters",
        "💬 Chat Assistant",
        "🕓 User History",
        "📋 Raw Dataset"
    ])
    st.markdown("---")
    st.markdown("<div style='font-size:.73rem;color:#6699bb;letter-spacing:2px;font-family:Josefin Sans,sans-serif;'>⚙ GLOBAL FILTERS</div>",unsafe_allow_html=True)
    sel_year=st.multiselect("Year",sorted(df.Year.unique()),default=sorted(df.Year.unique()))
    sel_role=st.multiselect("Role",sorted(df.Role.unique()),default=sorted(df.Role.unique()))
    sel_loc=st.multiselect("Location",sorted(df.Location.unique()),default=sorted(df.Location.unique()))
    sel_exp=st.multiselect("Experience",df.Experience.unique(),default=df.Experience.unique())
    st.markdown("---")
    if st.button("🚪 Logout"):
        log_history(st.session_state.username, "LOGOUT", f"Logged out at {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        st.session_state.logged_in=False; st.rerun()

dff=df[df.Year.isin(sel_year)&df.Role.isin(sel_role)&df.Location.isin(sel_loc)&df.Experience.isin(sel_exp)]

# ══════════════════════════════════════════════════════════════════════════════ OVERVIEW
if page == "🏠 Overview Dashboard":
    st.markdown('<div class="section-hdr">🏠 OVERVIEW DASHBOARD</div>',unsafe_allow_html=True)
    m1,m2,m3,m4,m5=st.columns(5)
    for col,val,lbl in zip([m1,m2,m3,m4,m5],[len(dff),f"₹{dff.Salary_LPA.mean():.1f}L",f"{dff.Job_Openings.sum():,}",f"{dff.Satisfaction.mean():.0f}/100",f"{dff.Remote_Friendly.value_counts().index[0]}"],["TOTAL RECORDS","AVG SALARY","TOTAL OPENINGS","AVG SATISFACTION","TOP REMOTE POLICY"]):
        col.markdown(f'<div class="metric-card"><div class="metric-val">{val}</div><div class="metric-lbl">{lbl}</div></div>',unsafe_allow_html=True)
    c1,c2=st.columns(2)
    with c1:
        st.markdown('<div class="section-hdr">JOB OPENINGS BY ROLE</div>',unsafe_allow_html=True)
        ro=dff.groupby("Role")["Job_Openings"].sum().sort_values()
        fig=px.bar(ro,orientation="h",color=ro.values,color_continuous_scale="Blues",labels={"value":"Openings","index":"Role"})
        st.plotly_chart(sfig(fig),use_container_width=True)
    with c2:
        st.markdown('<div class="section-hdr">INDUSTRY & REMOTE SPLIT</div>',unsafe_allow_html=True)
        rm=dff.Remote_Friendly.value_counts()
        fig2=px.pie(values=rm.values,names=rm.index,color_discrete_sequence=["#1a90e0","#0a5fa0","#5bbae8"],hole=.45)
        st.plotly_chart(sfig(fig2),use_container_width=True)
    st.markdown('<div class="section-hdr">YEARLY TREND — JOB OPENINGS</div>',unsafe_allow_html=True)
    tr=dff.groupby(["Year","Role"])["Job_Openings"].sum().reset_index()
    ROLE_COLORS=["#1a90e0","#e05c2a","#2ecc71","#f0a800","#9b59b6","#e74c3c","#1abc9c","#f39c12","#e91e8c","#00bcd4"]
    fig3=px.line(tr,x="Year",y="Job_Openings",color="Role",color_discrete_sequence=ROLE_COLORS,markers=True)
    st.plotly_chart(sfig(fig3),use_container_width=True)

# ══════════════════════════════════════════════════════════════════════════════ RESUME MATCHER
elif page == "📄 Resume Matcher & Scorer":
    st.markdown('<div class="section-hdr">📄 RESUME MATCHER & SCORER — AI CORE FEATURE</div>',unsafe_allow_html=True)
    st.markdown('<div class="card"><b style="color:#0a5fa0;font-family:Josefin Sans,sans-serif;font-size:.9rem;letter-spacing:2px;">① UPLOAD RESUME + PASTE JOB DESCRIPTION</b></div>',unsafe_allow_html=True)
    col1,col2=st.columns(2)
    with col1:
        st.markdown("**📁 Upload Resume (PDF / TXT)**")
        uploaded=st.file_uploader("",type=["pdf","txt"],label_visibility="collapsed")
        if uploaded:
            if uploaded.type=="text/plain": st.session_state.resume_text=uploaded.read().decode("utf-8","ignore")
            else:
                try:
                    import pdfplumber,io
                    with pdfplumber.open(io.BytesIO(uploaded.read())) as pdf: st.session_state.resume_text="\n".join(p.extract_text() or "" for p in pdf.pages)
                except: st.session_state.resume_text=uploaded.read().decode("latin-1","ignore")
            st.success(f"✅ Resume loaded — {len(st.session_state.resume_text)} chars")
        if st.session_state.resume_text:
            with st.expander("👁 Preview Resume Text"): st.text(st.session_state.resume_text[:1200]+"...")
    with col2:
        st.markdown("**📋 Paste Job Description**")
        jd=st.text_area("",height=220,placeholder="Paste the full job description here...",label_visibility="collapsed",key="jd_input")
        if jd: st.session_state.jd_text=jd
    if not st.session_state.resume_text:
        st.info("👆 No file uploaded? Type your resume manually below.")
        manual=st.text_area("✏️ Or type your resume here:",height=140,key="manual_resume")
        if manual: st.session_state.resume_text=manual

    st.markdown('<div class="section-hdr">② RESUME MATCHING + SCORING ENGINE</div>',unsafe_allow_html=True)
    if st.button("🎯  ANALYSE & SCORE RESUME  →"):
        if not st.session_state.resume_text or not st.session_state.jd_text:
            st.warning("⚠️ Please provide both resume and job description!")
        else:
            with st.spinner("🤖 Running AI matching engine..."):
                rv=st.session_state.resume_text.lower(); jv=st.session_state.jd_text.lower()
                tfidf=TfidfVectorizer(stop_words="english",ngram_range=(1,2))
                mat=tfidf.fit_transform([rv,jv])
                score=int(cosine_similarity(mat[0:1],mat[1:2])[0][0]*100)
                jd_skills=[s for s in ALL_MARKET_SKILLS if s in jv]
                matched_skills=[s for s in jd_skills if s in rv]
                missing_skills=[s for s in jd_skills if s not in rv]
                has_github="github" in rv; has_projects="project" in rv; has_achievements=any(w in rv for w in ["achieved","improved","built","led","developed","increased"])
                word_count=len(rv.split()); has_email="@" in rv; has_contact=any(w in rv for w in ["phone","mobile","linkedin","+91","contact"])
                quality_score=0
                if has_github: quality_score+=15
                if has_projects: quality_score+=20
                if has_achievements: quality_score+=20
                if word_count>300: quality_score+=15
                if word_count>500: quality_score+=10
                if has_email: quality_score+=10
                if has_contact: quality_score+=10
                quality_score=min(quality_score,100)
                st.session_state.update({"match_done":True,"score":score,"jd_skills":jd_skills,"matched_sk":matched_skills,"missing_sk":missing_skills,"quality_score":quality_score,"has_github":has_github,"has_projects":has_projects,"has_achievements":has_achievements,"word_count":word_count})
                log_history(st.session_state.username, "RESUME MATCHED", f"Match Score: {score}% | Quality: {quality_score}% | Matched Skills: {len(matched_skills)} | Missing: {len(missing_skills)}")

    if st.session_state.match_done:
        score=st.session_state.score; qs=st.session_state.get("quality_score",0)
        ring_cls="score-high" if score>=70 else "score-mid" if score>=45 else "score-low"
        q_cls="score-high" if qs>=70 else "score-mid" if qs>=45 else "score-low"
        grade="EXCELLENT" if score>=70 else "AVERAGE" if score>=45 else "LOW"
        gcol="#0a5fa0" if score>=70 else "#8a6000" if score>=45 else "#8a2020"
        sc1,sc2,sc3,sc4=st.columns(4)
        with sc1:
            st.markdown(f'<div class="metric-card"><div class="{ring_cls} score-ring">{score}%</div><div style="text-align:center;color:{gcol};font-family:Josefin Sans,sans-serif;font-size:.9rem;font-weight:700;letter-spacing:2px;margin-top:8px">{grade} MATCH</div><div style="text-align:center;color:#4a8ab0;font-size:.76rem;margin-top:4px">JD Match Score</div></div>',unsafe_allow_html=True)
        with sc2:
            st.markdown(f'<div class="metric-card"><div class="{q_cls} score-ring">{qs}%</div><div style="text-align:center;color:#0a5fa0;font-family:Josefin Sans,sans-serif;font-size:.9rem;font-weight:700;letter-spacing:2px;margin-top:8px">RESUME QUALITY</div><div style="text-align:center;color:#4a8ab0;font-size:.76rem;margin-top:4px">Content Score</div></div>',unsafe_allow_html=True)
        with sc3:
            st.markdown(f'<div class="metric-card"><div class="metric-val" style="color:#0a6ea0">{len(st.session_state.matched_sk)}</div><div class="metric-lbl">✅ MATCHED SKILLS</div><div class="metric-val" style="color:#c04040;margin-top:10px">{len(st.session_state.missing_sk)}</div><div class="metric-lbl">❌ MISSING SKILLS</div></div>',unsafe_allow_html=True)
        with sc4:
            wc=st.session_state.get("word_count",0)
            checks=["✅ GitHub" if st.session_state.get("has_github") else "❌ GitHub","✅ Projects" if st.session_state.get("has_projects") else "❌ Projects","✅ Achievements" if st.session_state.get("has_achievements") else "❌ Achievements",f"✅ {wc} words" if wc>300 else f"⚠️ {wc} words (short)"]
            chk_html="".join(f'<div style="font-size:.76rem;margin:3px 0;color:#0a4a7a">{c}</div>' for c in checks)
            st.markdown(f'<div class="metric-card"><div class="metric-lbl" style="margin-bottom:8px">RESUME CHECKLIST</div>{chk_html}</div>',unsafe_allow_html=True)

        st.markdown('<div class="section-hdr">③ SKILL BREAKDOWN</div>',unsafe_allow_html=True)
        c1,c2=st.columns(2)
        with c1:
            st.markdown("**✅ Skills You Have:**")
            if st.session_state.matched_sk: st.markdown(f'<div style="line-height:2">{"".join(f"<span class=skill-match>✔ {s}</span>" for s in st.session_state.matched_sk)}</div>',unsafe_allow_html=True)
            else: st.markdown('<span style="color:#c04040">No matching skills found.</span>',unsafe_allow_html=True)
        with c2:
            st.markdown("**❌ Skills You Are Missing:**")
            if st.session_state.missing_sk: st.markdown(f'<div style="line-height:2">{"".join(f"<span class=skill-miss>✘ {s}</span>" for s in st.session_state.missing_sk)}</div>',unsafe_allow_html=True)
            else: st.markdown('<span style="color:#0a6ea0">All required skills found! 🎉</span>',unsafe_allow_html=True)

        if st.session_state.jd_skills:
            st.markdown('<div class="section-hdr">④ VISUAL SCORE ANALYSIS</div>',unsafe_allow_html=True)
            c1,c2=st.columns(2)
            with c1:
                fig_pie=go.Figure(go.Pie(labels=["Matched","Missing"],values=[len(st.session_state.matched_sk),max(1,len(st.session_state.missing_sk))],hole=0.5,marker_colors=["#1a90e0","#e04040"],textfont=dict(family="Raleway",color="white",size=13)))
                fig_pie.update_layout(annotations=[dict(text=f"{score}%",font=dict(size=22,family="Josefin Sans",color="#0a5fa0"),showarrow=False)])
                st.plotly_chart(sfig(fig_pie,"Skills: Matched vs Missing"),use_container_width=True)
            with c2:
                cats=["JD Match","Resume Quality","Skills Coverage"]
                vals=[score,qs,int(len(st.session_state.matched_sk)/max(len(st.session_state.jd_skills),1)*100)]
                fig_rad=go.Figure(go.Scatterpolar(r=vals+[vals[0]],theta=cats+[cats[0]],fill='toself',marker_color="#1a90e0",line_color="#0a5fa0"))
                fig_rad.update_layout(polar=dict(radialaxis=dict(visible=True,range=[0,100])),paper_bgcolor="rgba(230,245,255,0.5)",font=dict(color="#0a3a5c"),margin=dict(l=30,r=30,t=40,b=30),title=dict(text="Overall Score Radar",font=dict(family="Josefin Sans",size=13,color="#0a5fa0")))
                st.plotly_chart(fig_rad,use_container_width=True)

        st.markdown('<div class="section-hdr">⑤ SMART SUGGESTIONS</div>',unsafe_allow_html=True)
        suggestions=[]
        if score<45: suggestions.append("🔴 Low match — tailor your resume keywords to exactly mirror the JD.")
        elif score<70: suggestions.append("🟡 Decent match! Add more specific technical terms from the JD to boost your score.")
        else: suggestions.append("🟢 Excellent match! You're a strong candidate — apply with confidence.")
        for sk in st.session_state.missing_sk[:5]: suggestions.append(f"📚 Learn & add <b>{sk.title()}</b> to your skillset — it's required for this role.")
        if not st.session_state.get("has_github"): suggestions.append("🔗 Add your <b>GitHub profile</b> link to stand out to recruiters.")
        if not st.session_state.get("has_projects"): suggestions.append("💼 Include at least 2-3 <b>project descriptions</b> with tech stack details.")
        if not st.session_state.get("has_achievements"): suggestions.append("🏆 Add <b>quantifiable achievements</b> (e.g. 'Improved model accuracy by 15%').")
        if st.session_state.get("word_count",0)<300: suggestions.append("📝 Your resume seems short. Add more project details, achievements and keywords.")
        for s in suggestions: st.markdown(f'<div class="suggestion-box">💡 {s}</div>',unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════════════════════════ RESUME MAKER
elif page == "📝 Resume Maker":
    st.markdown('<div class="section-hdr">📝 RESUME MAKER — BUILD & DOWNLOAD YOUR RESUME</div>', unsafe_allow_html=True)
    st.markdown('<div class="card"><b style="color:#0a5fa0;font-family:Josefin Sans,sans-serif;font-size:.9rem;letter-spacing:2px;">Fill in your details below and download your resume as TXT or PNG image.</b></div>', unsafe_allow_html=True)

    st.markdown('<div class="section-hdr">① PERSONAL INFORMATION</div>', unsafe_allow_html=True)
    pi1, pi2 = st.columns(2)
    with pi1:
        rm_name      = st.text_input("Full Name *", placeholder="e.g. Indhu Priya", key="rm_name")
        rm_email     = st.text_input("Email Address *", placeholder="e.g. indhu@email.com", key="rm_email")
        rm_phone     = st.text_input("Phone Number", placeholder="e.g. +91 9876543210", key="rm_phone")
    with pi2:
        rm_linkedin  = st.text_input("LinkedIn URL", placeholder="linkedin.com/in/yourprofile", key="rm_linkedin")
        rm_github    = st.text_input("GitHub URL", placeholder="github.com/yourusername", key="rm_github")
        rm_location  = st.text_input("Location / City", placeholder="e.g. Bengaluru, India", key="rm_location")

    st.markdown('<div class="section-hdr">② CAREER OBJECTIVE</div>', unsafe_allow_html=True)
    rm_objective = st.text_area("Career Objective / Summary", height=90,
        placeholder="e.g. Motivated BCA graduate seeking an AI/ML role to leverage data skills...",
        key="rm_objective")

    st.markdown('<div class="section-hdr">③ EDUCATION</div>', unsafe_allow_html=True)
    ed1, ed2 = st.columns(2)
    with ed1:
        rm_degree    = st.text_input("Degree / Course *", placeholder="e.g. BCA", key="rm_degree")
        rm_college   = st.text_input("College / University *", placeholder="e.g. XYZ College of Arts & Science", key="rm_college")
    with ed2:
        rm_ed_year   = st.text_input("Year of Passing", placeholder="e.g. 2024", key="rm_ed_year")
        rm_ed_grade  = st.text_input("Percentage / CGPA", placeholder="e.g. 85% / 8.5 CGPA", key="rm_ed_grade")
    rm_ed_extra  = st.text_area("Additional Education (12th, 10th, etc.)", height=70,
        placeholder="12th — ABC School, 2021, 90%\n10th — ABC School, 2019, 92%", key="rm_ed_extra")

    st.markdown('<div class="section-hdr">④ WORK EXPERIENCE</div>', unsafe_allow_html=True)
    rm_exp = st.text_area("Work Experience (each entry on a new line)", height=110,
        placeholder="ML Intern — ABC Tech, Jun 2023–Aug 2023\n  - Built a sentiment analysis model using BERT with 88% accuracy\n  - Deployed model on AWS Lambda\n\n(Leave blank if fresher)", key="rm_exp")

    st.markdown('<div class="section-hdr">⑤ PROJECTS</div>', unsafe_allow_html=True)
    rm_projects = st.text_area("Projects (each project on separate lines)", height=130,
        placeholder="1. AI Job Market Analyser\n   Tech Stack: Python, Streamlit, Scikit-learn\n   Description: Built a web app to analyse AI job trends and match resumes to JDs.\n\n2. Image Classifier\n   Tech Stack: PyTorch, CNN\n   Description: Trained a CNN on CIFAR-10 achieving 91% accuracy.",
        key="rm_projects")

    st.markdown('<div class="section-hdr">⑥ SKILLS</div>', unsafe_allow_html=True)
    sk1, sk2 = st.columns(2)
    with sk1:
        rm_tech_skills = st.text_area("Technical Skills (comma separated)", height=80,
            placeholder="Python, SQL, TensorFlow, PyTorch, Pandas, NumPy, Scikit-learn, Git, Docker",
            key="rm_tech_skills")
    with sk2:
        rm_soft_skills = st.text_area("Soft Skills (comma separated)", height=80,
            placeholder="Problem Solving, Team Collaboration, Communication, Time Management",
            key="rm_soft_skills")

    st.markdown('<div class="section-hdr">⑦ CERTIFICATIONS</div>', unsafe_allow_html=True)
    rm_certs = st.text_area("Certifications (each on a new line)", height=80,
        placeholder="Machine Learning Specialization — Coursera (2023)\nAWS Cloud Practitioner — Amazon (2023)\nDeep Learning Nanodegree — Udacity (2024)",
        key="rm_certs")

    st.markdown('<div class="section-hdr">⑧ ACHIEVEMENTS & AWARDS</div>', unsafe_allow_html=True)
    rm_achievements = st.text_area("Achievements / Awards (each on a new line)", height=80,
        placeholder="🏆 Best Project Award — College Tech Fest 2023\n🥇 Top 5% in Kaggle Titanic Competition\n📜 State-level Python Olympiad Winner 2022",
        key="rm_achievements")

    st.markdown('<div class="section-hdr">⑨ HOBBIES & INTERESTS</div>', unsafe_allow_html=True)
    rm_hobbies = st.text_input("Hobbies / Interests (comma separated)",
        placeholder="Reading AI research papers, Open-source contributing, Chess, Blogging",
        key="rm_hobbies")

    st.markdown('<div class="section-hdr">⑩ LANGUAGES KNOWN</div>', unsafe_allow_html=True)
    rm_languages = st.text_input("Languages Known (comma separated)",
        placeholder="English, Tamil, Hindi",
        key="rm_languages")

    st.markdown("---")

    def build_resume_text():
        sep = "=" * 60
        lines = []
        lines.append(sep)
        lines.append(f"  {rm_name.upper() if rm_name else 'YOUR NAME'}")
        if rm_location: lines.append(f"  📍 {rm_location}")
        contact_parts = []
        if rm_email:    contact_parts.append(f"✉ {rm_email}")
        if rm_phone:    contact_parts.append(f"📞 {rm_phone}")
        if contact_parts: lines.append("  " + "  |  ".join(contact_parts))
        link_parts = []
        if rm_linkedin: link_parts.append(f"LinkedIn: {rm_linkedin}")
        if rm_github:   link_parts.append(f"GitHub: {rm_github}")
        if link_parts:  lines.append("  " + "  |  ".join(link_parts))
        lines.append(sep)

        if rm_objective.strip():
            lines.append("\nCAREER OBJECTIVE")
            lines.append("-" * 40)
            lines.append(rm_objective.strip())

        if rm_degree.strip() or rm_college.strip():
            lines.append("\nEDUCATION")
            lines.append("-" * 40)
            edu_line = rm_degree
            if rm_college:  edu_line += f" — {rm_college}"
            if rm_ed_year:  edu_line += f"  ({rm_ed_year})"
            if rm_ed_grade: edu_line += f"  |  {rm_ed_grade}"
            lines.append(edu_line)
            if rm_ed_extra.strip():
                for el in rm_ed_extra.strip().split("\n"):
                    lines.append(el)

        if rm_exp.strip():
            lines.append("\nWORK EXPERIENCE")
            lines.append("-" * 40)
            lines.append(rm_exp.strip())

        if rm_projects.strip():
            lines.append("\nPROJECTS")
            lines.append("-" * 40)
            lines.append(rm_projects.strip())

        if rm_tech_skills.strip() or rm_soft_skills.strip():
            lines.append("\nSKILLS")
            lines.append("-" * 40)
            if rm_tech_skills.strip():
                lines.append(f"Technical : {rm_tech_skills.strip()}")
            if rm_soft_skills.strip():
                lines.append(f"Soft Skills: {rm_soft_skills.strip()}")

        if rm_certs.strip():
            lines.append("\nCERTIFICATIONS")
            lines.append("-" * 40)
            lines.append(rm_certs.strip())

        if rm_achievements.strip():
            lines.append("\nACHIEVEMENTS & AWARDS")
            lines.append("-" * 40)
            lines.append(rm_achievements.strip())

        if rm_hobbies.strip():
            lines.append("\nHOBBIES & INTERESTS")
            lines.append("-" * 40)
            lines.append(rm_hobbies.strip())

        if rm_languages.strip():
            lines.append("\nLANGUAGES KNOWN")
            lines.append("-" * 40)
            lines.append(rm_languages.strip())

        lines.append(f"\n{sep}")
        lines.append(f"  Generated by AI Job Market Analysis System | {datetime.now().strftime('%d %b %Y')}")
        lines.append(sep)
        return "\n".join(lines)

    def build_resume_html_for_image():
        def sec(title, content):
            if not content.strip(): return ""
            rows = "".join(f"<div style='margin:2px 0;font-size:12px;color:#1a1a2e;line-height:1.55;white-space:pre-wrap;'>{l}</div>" for l in content.strip().split("\n"))
            return f"""
            <div style='margin-bottom:12px;'>
              <div style='font-family:Georgia,serif;font-size:13px;font-weight:700;color:#0a5fa0;
                          border-bottom:1.5px solid #1a90e0;padding-bottom:3px;margin-bottom:6px;
                          letter-spacing:1.5px;text-transform:uppercase;'>{title}</div>
              {rows}
            </div>"""

        edu_text = rm_degree
        if rm_college:  edu_text += f" — {rm_college}"
        if rm_ed_year:  edu_text += f"  ({rm_ed_year})"
        if rm_ed_grade: edu_text += f"  |  {rm_ed_grade}"
        if rm_ed_extra.strip(): edu_text += "\n" + rm_ed_extra.strip()

        skills_text = ""
        if rm_tech_skills.strip(): skills_text += f"Technical : {rm_tech_skills.strip()}"
        if rm_soft_skills.strip(): skills_text += ("\n" if skills_text else "") + f"Soft Skills: {rm_soft_skills.strip()}"

        contact_items = []
        if rm_email:    contact_items.append(f"✉ {rm_email}")
        if rm_phone:    contact_items.append(f"📞 {rm_phone}")
        if rm_linkedin: contact_items.append(f"🔗 {rm_linkedin}")
        if rm_github:   contact_items.append(f"💻 {rm_github}")
        if rm_location: contact_items.append(f"📍 {rm_location}")
        contact_html = "  &nbsp;|&nbsp;  ".join(contact_items)

        html = f"""
        <div style='font-family:Arial,sans-serif;background:#f0f8ff;padding:36px 44px;width:750px;
                    box-sizing:border-box;border:2px solid #1a90e0;border-radius:10px;'>
          <div style='text-align:center;margin-bottom:18px;padding-bottom:14px;
                      border-bottom:2px solid #1a90e0;'>
            <div style='font-family:Georgia,serif;font-size:26px;font-weight:700;
                        color:#0a3a6e;letter-spacing:3px;text-transform:uppercase;'>{rm_name or "YOUR NAME"}</div>
            <div style='font-size:11px;color:#4a7aaa;margin-top:7px;letter-spacing:0.5px;'>{contact_html}</div>
          </div>
          {sec("Career Objective", rm_objective)}
          {sec("Education", edu_text)}
          {sec("Work Experience", rm_exp)}
          {sec("Projects", rm_projects)}
          {sec("Skills", skills_text)}
          {sec("Certifications", rm_certs)}
          {sec("Achievements & Awards", rm_achievements)}
          {sec("Hobbies & Interests", rm_hobbies)}
          {sec("Languages Known", rm_languages)}
          <div style='text-align:right;font-size:9px;color:#aaaaaa;margin-top:16px;border-top:1px solid #cce0f0;padding-top:8px;'>
            Generated by AI Job Market Analysis System · {datetime.now().strftime("%d %b %Y")}
          </div>
        </div>"""
        return html

    bc1, bc2, bc3 = st.columns([1, 1, 2])
    with bc1:
        if st.button("👁️  PREVIEW RESUME"):
            if not rm_name.strip():
                st.warning("⚠️ Please enter at least your Full Name.")
            else:
                resume_txt = build_resume_text()
                st.markdown('<div class="section-hdr">RESUME PREVIEW</div>', unsafe_allow_html=True)
                st.code(resume_txt, language=None)
                log_history(st.session_state.username, "RESUME MAKER PREVIEW", f"Name: {rm_name}")

    with bc2:
        if st.button("⬇️  DOWNLOAD AS TXT"):
            if not rm_name.strip():
                st.warning("⚠️ Please enter at least your Full Name.")
            else:
                resume_txt = build_resume_text()
                fname = f"resume_{rm_name.replace(' ','_').lower()}_{datetime.now().strftime('%Y%m%d')}.txt"
                st.download_button(
                    label="📄 Click to Download TXT",
                    data=resume_txt.encode("utf-8"),
                    file_name=fname,
                    mime="text/plain",
                    key="dl_txt_btn"
                )
                log_history(st.session_state.username, "RESUME MAKER DOWNLOAD TXT", f"Name: {rm_name}")

    with bc3:
        if st.button("🖼️  DOWNLOAD AS PNG IMAGE"):
            if not rm_name.strip():
                st.warning("⚠️ Please enter at least your Full Name.")
            else:
                resume_html = build_resume_html_for_image()
                full_html = f"""<!DOCTYPE html>
<html><head><meta charset='UTF-8'>
<style>body{{margin:0;padding:20px;background:#e8f4fd;}}</style>
</head><body>{resume_html}</body></html>"""
                fname_html = f"resume_{rm_name.replace(' ','_').lower()}_{datetime.now().strftime('%Y%m%d')}.html"
                st.download_button(
                    label="🖼️ Download as HTML (open & Save as Image via browser Print→Save as PDF/PNG)",
                    data=full_html.encode("utf-8"),
                    file_name=fname_html,
                    mime="text/html",
                    key="dl_img_btn"
                )
                st.info("💡 **How to get PNG:** Open the downloaded HTML file in Chrome → Press **Ctrl+P** (Print) → Select **'Save as PDF'** or use a browser extension to save as PNG.")
                log_history(st.session_state.username, "RESUME MAKER DOWNLOAD HTML/PNG", f"Name: {rm_name}")

    if rm_name.strip():
        st.markdown('<div class="section-hdr">🎨 LIVE STYLED PREVIEW</div>', unsafe_allow_html=True)
        st.markdown(build_resume_html_for_image(), unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════════════════════════ SKILLS & DEMAND
elif page == "🛠️ Skills & Demand":
    st.markdown('<div class="section-hdr">🛠️ INTERACTIVE SKILLS & DEMAND BY DOMAIN</div>',unsafe_allow_html=True)
    st.markdown('<div class="filter-box">',unsafe_allow_html=True)
    domains=list(DOMAIN_SKILLS.keys())
    col_d1,col_d2=st.columns([2,1])
    with col_d1:
        sel_domain=st.selectbox("🎯 Select Domain / Tech Track",domains,index=0)
    with col_d2:
        chart_type=st.radio("📊 Chart Type",["Bar","Radar","Treemap"],horizontal=True)
    st.markdown('</div>',unsafe_allow_html=True)
    domain_df=dff[dff.Domain==sel_domain] if sel_domain in dff.Domain.values else dff
    sk=domain_df.Primary_Skill.value_counts().reset_index(); sk.columns=["Skill","Count"]
    sk_sal=domain_df.groupby("Primary_Skill")["Salary_LPA"].mean().reset_index(); sk_sal.columns=["Skill","Avg_Salary"]
    if chart_type=="Bar":
        fig1=px.bar(sk,x="Skill",y="Count",color="Count",color_continuous_scale="Blues",title=f"📊 Skill Demand — {sel_domain}",text="Count")
        fig1.update_traces(textposition="outside"); st.plotly_chart(sfig(fig1),use_container_width=True)
    elif chart_type=="Radar":
        fig1=go.Figure(go.Scatterpolar(r=sk["Count"].tolist()+[sk["Count"].iloc[0]],theta=sk["Skill"].tolist()+[sk["Skill"].iloc[0]],fill="toself",marker_color="#1a90e0"))
        fig1.update_layout(polar=dict(radialaxis=dict(visible=True)),paper_bgcolor="rgba(230,245,255,0.5)",font=dict(color="#0a3a5c"),title=dict(text=f"Skill Demand Radar — {sel_domain}",font=dict(family="Josefin Sans",size=13,color="#0a5fa0")))
        st.plotly_chart(fig1,use_container_width=True)
    else:
        fig1=px.treemap(sk,path=["Skill"],values="Count",color="Count",color_continuous_scale="Blues",title=f"Skill Treemap — {sel_domain}")
        st.plotly_chart(sfig(fig1),use_container_width=True)
    st.markdown(f'<div class="section-hdr">SALARY BY SKILL — {sel_domain}</div>',unsafe_allow_html=True)
    fig2=px.bar(sk_sal.sort_values("Avg_Salary",ascending=False),x="Skill",y="Avg_Salary",color="Avg_Salary",color_continuous_scale="Blues",title=f"💰 Avg Salary by Skill — {sel_domain}",text=sk_sal.sort_values("Avg_Salary",ascending=False)["Avg_Salary"].round(1))
    fig2.update_traces(textposition="outside"); st.plotly_chart(sfig(fig2),use_container_width=True)
    col_m1,col_m2,col_m3=st.columns(3)
    col_m1.markdown(f'<div class="metric-card"><div class="metric-val">{len(domain_df)}</div><div class="metric-lbl">Records in Domain</div></div>',unsafe_allow_html=True)
    col_m2.markdown(f'<div class="metric-card"><div class="metric-val">₹{domain_df.Salary_LPA.mean():.1f}L</div><div class="metric-lbl">Avg Salary</div></div>',unsafe_allow_html=True)
    col_m3.markdown(f'<div class="metric-card"><div class="metric-val">{domain_df.Job_Openings.sum():,}</div><div class="metric-lbl">Total Openings</div></div>',unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════════════════════════ LOCATION INSIGHTS
elif page == "🌍 Location Job Insights":
    st.markdown('<div class="section-hdr">🌍 LOCATION-BASED JOB INSIGHTS</div>',unsafe_allow_html=True)
    st.markdown('<div class="filter-box">',unsafe_allow_html=True)
    all_cities=sorted(df.Location.unique())
    c1,c2=st.columns([2,1])
    with c1: sel_city=st.selectbox("📍 Select City",all_cities,index=0)
    with c2: vis_type=st.radio("📊 View",["Roles","Salary Range","Remote Split"],horizontal=True)
    st.markdown('</div>',unsafe_allow_html=True)
    city_df=df[df.Location==sel_city]
    col_m1,col_m2,col_m3,col_m4=st.columns(4)
    col_m1.markdown(f'<div class="metric-card"><div class="metric-val">{city_df.Job_Openings.sum():,}</div><div class="metric-lbl">Total Openings</div></div>',unsafe_allow_html=True)
    col_m2.markdown(f'<div class="metric-card"><div class="metric-val">₹{city_df.Salary_LPA.mean():.1f}L</div><div class="metric-lbl">Avg Salary</div></div>',unsafe_allow_html=True)
    col_m3.markdown(f'<div class="metric-card"><div class="metric-val">₹{city_df.Salary_LPA.max():.0f}L</div><div class="metric-lbl">Max Salary</div></div>',unsafe_allow_html=True)
    col_m4.markdown(f'<div class="metric-card"><div class="metric-val">{city_df.Role.nunique()}</div><div class="metric-lbl">Unique Roles</div></div>',unsafe_allow_html=True)
    st.markdown(f'<div class="section-hdr">📊 {vis_type.upper()} IN {sel_city.upper()}</div>',unsafe_allow_html=True)
    if vis_type=="Roles":
        rc=city_df.groupby("Role")["Job_Openings"].sum().sort_values(ascending=False).reset_index()
        fig1=px.bar(rc,x="Role",y="Job_Openings",color="Job_Openings",color_continuous_scale="Blues",title=f"Job Demand by Role in {sel_city}",text="Job_Openings")
        fig1.update_traces(textposition="outside"); st.plotly_chart(sfig(fig1),use_container_width=True)
        fig2=px.pie(city_df,names="Industry",color_discrete_sequence=BLU,title=f"Industry Distribution — {sel_city}",hole=.4)
        st.plotly_chart(sfig(fig2),use_container_width=True)
    elif vis_type=="Salary Range":
        fig1=px.box(city_df,x="Role",y="Salary_LPA",color="Experience",color_discrete_sequence=BLU,title=f"Salary Range by Role — {sel_city}")
        fig1.update_layout(xaxis_tickangle=-35); st.plotly_chart(sfig(fig1),use_container_width=True)
        sal_exp=city_df.groupby("Experience")["Salary_LPA"].agg(["min","mean","max"]).reset_index()
        sal_exp.columns=["Experience","Min","Mean","Max"]
        fig2=go.Figure()
        for col,clr in zip(["Min","Mean","Max"],["#5bbae8","#1a90e0","#0a5fa0"]):
            fig2.add_trace(go.Bar(name=col,x=sal_exp["Experience"],y=sal_exp[col],marker_color=clr))
        fig2.update_layout(barmode="group"); st.plotly_chart(sfig(fig2,f"Salary Min/Mean/Max by Experience — {sel_city}"),use_container_width=True)
    else:
        rm=city_df.Remote_Friendly.value_counts()
        fig1=px.pie(values=rm.values,names=rm.index,color_discrete_sequence=["#1a90e0","#0a5fa0","#5bbae8"],title=f"Remote Policy — {sel_city}",hole=.45)
        st.plotly_chart(sfig(fig1),use_container_width=True)
        fig2=px.histogram(city_df,x="Salary_LPA",color="Remote_Friendly",nbins=20,color_discrete_sequence=["#1a90e0","#0a5fa0","#5bbae8"],title=f"Salary Distribution by Remote Policy — {sel_city}",barmode="overlay",opacity=0.7)
        st.plotly_chart(sfig(fig2),use_container_width=True)

# ══════════════════════════════════════════════════════════════════════════════ SKILL GAP
elif page == "📊 Skill Gap Recommender":
    st.markdown('<div class="section-hdr">📊 SKILL GAP RECOMMENDER</div>',unsafe_allow_html=True)
    st.markdown('<div class="filter-box">',unsafe_allow_html=True)
    cg1,cg2=st.columns(2)
    with cg1: target_role=st.selectbox("🎯 Target Role",sorted(df.Role.unique()))
    with cg2: target_exp=st.selectbox("📈 Target Experience Level",df.Experience.unique())
    user_skills_input=st.text_input("🧠 Enter Your Current Skills (comma-separated)","python, sql, pandas, matplotlib")
    st.markdown('</div>',unsafe_allow_html=True)
    if st.button("🔍 ANALYSE SKILL GAP →"):
        role_df=df[(df.Role==target_role)&(df.Experience==target_exp)]
        top_skills=role_df.Primary_Skill.value_counts().head(8)
        user_skills_list=[s.strip().lower() for s in user_skills_input.split(",")]
        domain_for_role=role_df.Domain.mode()[0] if len(role_df)>0 else "AI/ML"
        recommended=list(DOMAIN_SKILLS.get(domain_for_role,[]))
        matched_gap=[s for s in recommended if s.lower() in user_skills_list]
        missing_gap=[s for s in recommended if s.lower() not in user_skills_list]
        log_history(st.session_state.username, "SKILL GAP ANALYSED", f"Role: {target_role} | Exp: {target_exp} | Missing: {len(missing_gap)} skills")
        st.markdown('<div class="section-hdr">SKILL GAP ANALYSIS RESULTS</div>',unsafe_allow_html=True)
        col_g1,col_g2=st.columns(2)
        with col_g1:
            st.markdown("**✅ Skills You Already Have (relevant to role):**")
            if matched_gap: st.markdown("".join(f'<span class="skill-match">✔ {s}</span>' for s in matched_gap),unsafe_allow_html=True)
            else: st.markdown('<span style="color:#c04040">None of your skills match this domain yet.</span>',unsafe_allow_html=True)
        with col_g2:
            st.markdown("**📚 Skills to Learn for This Role:**")
            if missing_gap: st.markdown("".join(f'<span class="skill-miss">📖 {s}</span>' for s in missing_gap),unsafe_allow_html=True)
            else: st.markdown('<span style="color:#0a6ea0">You already cover all recommended skills! 🎉</span>',unsafe_allow_html=True)
        cgap_pct=int(len(matched_gap)/max(len(recommended),1)*100)
        cg1,cg2=st.columns(2)
        with cg1:
            fig_gauge=go.Figure(go.Indicator(mode="gauge+number+delta",value=cgap_pct,title={"text":f"Skill Readiness for {target_role}","font":{"family":"Josefin Sans","color":"#0a5fa0"}},gauge={"axis":{"range":[0,100]},"bar":{"color":"#1a90e0"},"steps":[{"range":[0,40],"color":"rgba(220,80,60,.2)"},{"range":[40,70],"color":"rgba(240,168,0,.2)"},{"range":[70,100],"color":"rgba(30,140,230,.2)"}],"threshold":{"line":{"color":"#0a5fa0","width":4},"thickness":0.75,"value":cgap_pct}}))
            fig_gauge.update_layout(paper_bgcolor="rgba(230,245,255,0.5)",font=dict(color="#0a3a5c"),margin=dict(l=20,r=20,t=40,b=20))
            st.plotly_chart(fig_gauge,use_container_width=True)
        with cg2:
            pie_data=[("✅ Have",len(matched_gap)),("📖 To Learn",max(len(missing_gap),1))]
            fig_p=go.Figure(go.Pie(labels=[p[0] for p in pie_data],values=[p[1] for p in pie_data],hole=.5,marker_colors=["#1a90e0","#f0a800"]))
            st.plotly_chart(sfig(fig_p,"Skill Coverage Breakdown"),use_container_width=True)
        st.markdown('<div class="section-hdr">📋 PERSONALISED LEARNING ROADMAP</div>',unsafe_allow_html=True)
        roadmap_map={"AI/ML":{"Python":["Coursera ML Specialization","fast.ai"],"TensorFlow":["TF Official Docs","DeepLearning.AI"],"PyTorch":["PyTorch Tutorials","Udemy"],"Scikit-learn":["Scikit-learn Docs","Kaggle Courses"]},"NLP":{"Hugging Face":["HuggingFace Course (free)","NLP with Transformers book"],"LangChain":["LangChain Docs","Build LLM Apps on YouTube"],"BERT":["BERT Paper + Annotations","Fast.ai NLP"]},"Data Engineering":{"SQL":["Mode SQL Tutorial","SQLZoo"],"Spark":["Databricks Academy","Learning Spark O'Reilly"],"Airflow":["Astronomer Academy","Apache Docs"]},"MLOps":{"Docker":["Docker for ML (Coursera)","Docker Docs"],"Kubernetes":["KubeAcademy","CKA Course"]},"Analytics":{"Power BI":["Microsoft Learn","Guy in a Cube YT"],"Tableau":["Tableau Public","Coursera Tableau"]},"Computer Vision":{"OpenCV":["OpenCV Python Tutorial","PyImageSearch"],"YOLO":["Ultralytics Docs","YOLO YouTube series"]},"Robotics":{"ROS":["ROS Tutorials","The Construct"],"C++":["LearnCpp.com","Udemy C++"]},"GenAI":{"LangChain":["LangChain Docs","Building LLM Apps (DeepLearning.AI)"],"OpenAI":["OpenAI Cookbook","Prompt Engineering Guide"]}}
        for sk in missing_gap[:6]:
            resources=roadmap_map.get(domain_for_role,{}).get(sk,[f"Search '{sk} tutorial' on Coursera/YouTube",f"Practice {sk} on Kaggle/GitHub"])
            res_str=" | ".join(f"<b>{r}</b>" for r in resources)
            st.markdown(f'<div class="gap-card">📌 <b>{sk}</b> → {res_str}</div>',unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════════════════════════ INTERACTIVE FILTERS
elif page == "🎛️ Interactive Filters":
    st.markdown('<div class="section-hdr">🎛️ INTERACTIVE FILTERS — ROLE & EXPERIENCE EXPLORER</div>',unsafe_allow_html=True)
    st.markdown('<div class="filter-box">',unsafe_allow_html=True)
    fi1,fi2,fi3=st.columns(3)
    with fi1: fi_role=st.selectbox("👔 Select Role",["All Roles"]+sorted(df.Role.unique().tolist()))
    with fi2: fi_exp=st.selectbox("📊 Experience Level",["All Levels"]+list(df.Experience.unique()))
    with fi3: fi_ind=st.selectbox("🏭 Industry",["All Industries"]+sorted(df.Industry.unique().tolist()))
    fi4,fi5=st.columns(2)
    with fi4: sal_range=st.slider("💰 Salary Range (LPA)",float(df.Salary_LPA.min()),float(df.Salary_LPA.max()),(float(df.Salary_LPA.min()),float(df.Salary_LPA.max())))
    with fi5: fi_remote=st.multiselect("🌐 Remote Policy",["Yes","No","Hybrid"],default=["Yes","No","Hybrid"])
    st.markdown('</div>',unsafe_allow_html=True)
    fdf=df.copy()
    if fi_role!="All Roles": fdf=fdf[fdf.Role==fi_role]
    if fi_exp!="All Levels": fdf=fdf[fdf.Experience==fi_exp]
    if fi_ind!="All Industries": fdf=fdf[fdf.Industry==fi_ind]
    fdf=fdf[(fdf.Salary_LPA>=sal_range[0])&(fdf.Salary_LPA<=sal_range[1])&(fdf.Remote_Friendly.isin(fi_remote))]
    st.markdown(f'<div style="background:rgba(30,140,230,.08);border-radius:10px;padding:10px 16px;margin-bottom:12px;color:#0a4a7a;font-weight:600;font-family:Josefin Sans,sans-serif;letter-spacing:1px;">🔍 SHOWING <span style="color:#1a90e0;font-size:1.2rem">{len(fdf)}</span> RECORDS · AVG SALARY: <span style="color:#1a90e0">₹{fdf.Salary_LPA.mean():.1f}L</span> · TOTAL OPENINGS: <span style="color:#1a90e0">{fdf.Job_Openings.sum():,}</span></div>',unsafe_allow_html=True)
    if len(fdf)>0:
        cfi1,cfi2=st.columns(2)
        with cfi1:
            if fi_role=="All Roles":
                top_roles=fdf.groupby("Role")["Job_Openings"].sum().sort_values(ascending=False)
                fig_fi1=px.bar(top_roles,orientation="h",color=top_roles.values,color_continuous_scale="Blues",title="🏆 Top Roles by Openings",labels={"value":"Openings","index":"Role"})
            else:
                exp_sal=fdf.groupby("Experience")["Salary_LPA"].mean()
                fig_fi1=px.bar(exp_sal,color=exp_sal.values,color_continuous_scale="Blues",title=f"💰 Salary by Experience — {fi_role}",labels={"value":"Avg LPA","index":"Experience"})
            st.plotly_chart(sfig(fig_fi1),use_container_width=True)
        with cfi2:
            fig_fi2=px.histogram(fdf,x="Salary_LPA",color="Experience",nbins=25,color_discrete_sequence=BLU,title="📊 Salary Distribution",barmode="overlay",opacity=0.75)
            st.plotly_chart(sfig(fig_fi2),use_container_width=True)
        st.markdown('<div class="section-hdr">FILTERED DATA PREVIEW</div>',unsafe_allow_html=True)
        st.dataframe(fdf[["Role","Experience","Location","Industry","Domain","Primary_Skill","Salary_LPA","Job_Openings","Remote_Friendly"]].head(30),use_container_width=True,height=300)
    else:
        st.warning("⚠️ No records match the current filters. Try adjusting your selections.")

# ══════════════════════════════════════════════════════════════════════════════ CHATBOT
elif page == "💬 Chat Assistant":
    st.markdown('<div class="section-hdr">💬 AI CHAT ASSISTANT — JOB MARKET EXPERT</div>',unsafe_allow_html=True)
    st.markdown('<div class="card"><b style="color:#0a5fa0;font-family:Josefin Sans,sans-serif;font-size:.85rem;letter-spacing:2px;">🤖 Ask me anything about the AI job market — salaries, skills, roles, cities, resume tips!</b></div>',unsafe_allow_html=True)
    chat_container=st.container()
    with chat_container:
        for msg in st.session_state.chat_history:
            if msg["role"]=="user": st.markdown(f'<div class="chat-user">👤 {msg["content"]}</div>',unsafe_allow_html=True)
            else: st.markdown(f'<div class="chat-bot">🤖 {msg["content"]}</div>',unsafe_allow_html=True)
    col_ci,col_cb=st.columns([5,1])
    with col_ci: user_input=st.text_input("",placeholder="Ask: What salary can I expect as an ML Engineer in Bengaluru?",label_visibility="collapsed",key="chat_input")
    with col_cb:
        send=st.button("Send →",use_container_width=True)
        clear=st.button("Clear",use_container_width=True)
    if clear: st.session_state.chat_history=[]; st.rerun()
    if send and user_input.strip():
        q=user_input.strip().lower()
        def bot_reply(q):
            if any(w in q for w in ["salary","pay","earn","lpa","package"]):
                if any(c in q for c in [c.lower() for c in df.Location.unique()]):
                    for city in df.Location.unique():
                        if city.lower() in q:
                            avg=df[df.Location==city].Salary_LPA.mean()
                            mx=df[df.Location==city].Salary_LPA.max()
                            return f"In {city}, the average AI/ML salary is ₹{avg:.1f} LPA, with top roles reaching ₹{mx:.0f} LPA. Senior and Lead engineers earn the most in this market."
                if any(r.lower() in q for r in df.Role.unique()):
                    for role in df.Role.unique():
                        if role.lower() in q:
                            avg=df[df.Role==role].Salary_LPA.mean()
                            return f"As a {role}, the average salary is ₹{avg:.1f} LPA. Lead-level positions can reach ₹{df[df.Role==role].Salary_LPA.max():.0f} LPA."
                overall=df.Salary_LPA.mean()
                return f"The overall average AI/ML salary in the dataset is ₹{overall:.1f} LPA. Senior roles (6-9 yrs) average ₹{df[df.Experience=='Senior (6-9 yrs)'].Salary_LPA.mean():.1f}L and Lead (10+ yrs) can go up to ₹{df[df.Experience=='Lead (10+ yrs)'].Salary_LPA.max():.0f}L."
            elif any(w in q for w in ["skill","learn","technology","tech stack","tool"]):
                top=df.Primary_Skill.value_counts().head(5).index.tolist()
                return f"The top in-demand skills are: {', '.join(top)}. Python and SQL remain the most versatile. For GenAI roles, add LangChain and HuggingFace. For MLOps, focus on Docker and Kubernetes."
            elif any(w in q for w in ["city","location","where","place","bengaluru","mumbai","hyderabad","delhi","chennai","pune"]):
                top_city=df.groupby("Location")["Job_Openings"].sum().idxmax()
                top_sal_city=df.groupby("Location")["Salary_LPA"].mean().idxmax()
                return f"🏙️ {top_city} has the most AI/ML job openings. {top_sal_city} offers the highest average salaries. Bengaluru, Hyderabad and Pune are the top tech hiring hubs in India."
            elif any(w in q for w in ["role","job","position","career","which job"]):
                top_role=df.groupby("Role")["Job_Openings"].sum().idxmax()
                return f"The highest demand role is '{top_role}'. Data Scientists and ML Engineers consistently have the most openings. AI Product Manager roles are growing fast with strong salaries."
            elif any(w in q for w in ["remote","wfh","work from home","hybrid"]):
                pct=df[df.Remote_Friendly=="Yes"].shape[0]/len(df)*100
                return f"About {pct:.0f}% of AI/ML roles in the dataset are fully remote. Another 30% offer Hybrid options. Bengaluru and Remote listings dominate the remote-friendly market."
            elif any(w in q for w in ["resume","cv","interview","apply","tip"]):
                return "📝 Resume tips: (1) Add quantifiable achievements like 'improved accuracy by 15%'. (2) Include GitHub profile. (3) List tech stack in each project. (4) Use keywords directly from the JD. (5) Keep resume ATS-friendly — use simple formatting. Use the Resume Matcher page to score your resume!"
            elif any(w in q for w in ["best","top","highest","recommend"]):
                best_sal_role=df.groupby("Role")["Salary_LPA"].mean().idxmax()
                return f"💡 For highest salaries, target '{best_sal_role}'. For most openings, aim for Data Scientist or ML Engineer roles. Bengaluru offers the best combination of openings and pay."
            elif any(w in q for w in ["entry","fresher","beginner","0 year","junior"]):
                avg_entry=df[df.Experience=="Entry (0-2 yrs)"].Salary_LPA.mean()
                return f"For entry-level AI/ML roles, expect ₹{avg_entry:.1f} LPA on average. Focus on Python, SQL, and one ML framework (TensorFlow or PyTorch). Build 2-3 Kaggle projects and a GitHub portfolio to stand out."
            elif any(w in q for w in ["hello","hi","hey","namaste","hii"]):
                return "👋 Hello! I'm your AI Job Market Assistant. Ask me about salaries, skills, cities, roles, or resume tips. I'm here to help you navigate the AI job market!"
            elif any(w in q for w in ["help","what can","what do","capability","features"]):
                return "🤖 I can help you with: 💰 Salary queries by city/role/experience | 🛠️ Top in-demand skills | 🌍 Best cities for AI jobs | 👔 Role comparisons | 📄 Resume tips | 🔍 Entry-level advice | 📊 Market trends. Just ask!"
            else:
                return f"That's a great question about '{user_input[:40]}...'! 🤔 I specialize in AI job market data. Try asking about: salary ranges, top skills, best cities, role demand, remote work stats, or resume tips. Use the sidebar pages for detailed charts!"
        reply=bot_reply(q)
        st.session_state.chat_history.append({"role":"user","content":user_input})
        st.session_state.chat_history.append({"role":"bot","content":reply})
        log_history(st.session_state.username, "CHAT", f"Q: {user_input[:60]}")
        st.rerun()
    if not st.session_state.chat_history:
        st.markdown('<div style="text-align:center;padding:20px;color:#4a8ab0;font-size:.85rem;">💡 Try asking: <b>"What is the average salary for ML Engineer in Bengaluru?"</b> or <b>"What skills should I learn for NLP?"</b> or <b>"Resume tips"</b></div>',unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════════════════════════ USER HISTORY
elif page == "🕓 User History":
    st.markdown('<div class="section-hdr">🕓 USER ACTIVITY HISTORY</div>', unsafe_allow_html=True)
    uname = st.session_state.username
    history = st.session_state.user_history.get(uname, [])
    if not history:
        st.info("📭 No activity recorded yet for this session. Start using the app and your actions will appear here.")
    else:
        st.markdown(f'<div class="card"><b style="color:#0a5fa0;font-family:Josefin Sans,sans-serif;font-size:.9rem;letter-spacing:2px;">👤 Activity log for: {uname.upper()} &nbsp;|&nbsp; {len(history)} events this session</b></div>', unsafe_allow_html=True)
        action_counts = {}
        for h in history:
            a = h["action"]
            action_counts[a] = action_counts.get(a, 0) + 1
        h1, h2, h3 = st.columns(3)
        h1.markdown(f'<div class="metric-card"><div class="metric-val">{len(history)}</div><div class="metric-lbl">Total Actions</div></div>', unsafe_allow_html=True)
        h2.markdown(f'<div class="metric-card"><div class="metric-val">{len(action_counts)}</div><div class="metric-lbl">Unique Action Types</div></div>', unsafe_allow_html=True)
        last_time = history[-1]["time"] if history else "—"
        h3.markdown(f'<div class="metric-card"><div class="metric-val" style="font-size:1rem;">{last_time}</div><div class="metric-lbl">Last Activity</div></div>', unsafe_allow_html=True)
        st.markdown('<div class="section-hdr">ACTIVITY LOG (MOST RECENT FIRST)</div>', unsafe_allow_html=True)
        for entry in reversed(history):
            icon_map = {
                "LOGIN": "🔐", "LOGOUT": "🚪",
                "RESUME MATCHED": "📄", "RESUME MAKER PREVIEW": "📝",
                "RESUME MAKER DOWNLOAD TXT": "⬇️", "RESUME MAKER DOWNLOAD HTML/PNG": "🖼️",
                "SKILL GAP ANALYSED": "📊", "CHAT": "💬"
            }
            icon = icon_map.get(entry["action"], "🔹")
            detail_html = f'<span style="color:#4a7aaa;font-size:.8rem;"> — {entry["detail"]}</span>' if entry["detail"] else ""
            st.markdown(
                f'<div class="history-card">{icon} <b style="color:#0a5fa0;">{entry["action"]}</b>{detail_html}'
                f'<span style="float:right;color:#88aacc;font-size:.78rem;">{entry["time"]}</span></div>',
                unsafe_allow_html=True
            )
        st.markdown('<div class="section-hdr">ACTION BREAKDOWN CHART</div>', unsafe_allow_html=True)
        if len(action_counts) > 1:
            fig_h = px.bar(
                x=list(action_counts.keys()), y=list(action_counts.values()),
                color=list(action_counts.values()), color_continuous_scale="Blues",
                labels={"x": "Action", "y": "Count"}, text=list(action_counts.values())
            )
            fig_h.update_traces(textposition="outside")
            st.plotly_chart(sfig(fig_h, "Actions Performed This Session"), use_container_width=True)
        hist_df = pd.DataFrame(history)
        st.download_button(
            "⬇️ Download History as CSV",
            hist_df.to_csv(index=False).encode(),
            f"history_{uname}_{datetime.now().strftime('%Y%m%d')}.csv",
            "text/csv"
        )

# ══════════════════════════════════════════════════════════════════════════════ RAW DATA
elif page == "📋 Raw Dataset":
    st.markdown('<div class="section-hdr">📋 RAW DATASET</div>',unsafe_allow_html=True)
    st.markdown(f"**{len(dff)} records** (filtered) &nbsp;|&nbsp; **{len(df)} total rows** &nbsp;|&nbsp; {df.shape[1]} columns")
    st.dataframe(dff,use_container_width=True,height=500)
    st.download_button("⬇️ Download CSV",dff.to_csv(index=False).encode(),"ai_job_market.csv","text/csv")