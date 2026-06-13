# 🤖 AI Job Market Analysis — BCA Final Year Project

## 📁 Project Structure
```
project/
├── app.py              ← Main Streamlit application
├── requirements.txt    ← Python dependencies
├── bg.png              ← Your nature background image (rename your image to bg.png)
└── README.md
```

## ⚙️ Setup (VS Code)

1. **Create & activate virtual environment**
   ```bash
   python -m venv venv
   venv\Scripts\activate        # Windows
   source venv/bin/activate     # Mac/Linux
   ```

2. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

3. **Place background image**
   - Rename your green nature image to `bg.png`
   - Put it in the same folder as `app.py`

4. **Run the app**
   ```bash
   streamlit run app.py
   ```

## 🔑 Demo Login Credentials
| Username | Password  |
|----------|-----------|
| admin    | admin123  |
| student  | bca2024   |
| demo     | demo      |

## 📊 Dashboard Pages
| Page | Description |
|------|-------------|
| 🏠 Overview | KPI cards, openings by role, industry pie, remote policy, yearly trend |
| 📈 Salary Analysis | Box plots, role salary bars, scatter bubble, area trend |
| 🛠️ Skills & Demand | Skill demand bar, salary by skill, heatmap, hire time |
| 🌍 Location Insights | City openings, salary by city, remote breakdown, sunburst |
| ⚠️ Automation Risk | Risk by role, distribution histogram, risk vs salary, trend |
| 📋 Raw Dataset | Filterable table + CSV download + summary stats |

## 🎨 Tech Stack
- **Frontend**: Streamlit + Custom CSS (Orbitron + Exo 2 fonts)
- **Charts**: Plotly Express & Graph Objects
- **Data**: Synthetically generated (500 rows, realistic distributions)
- **Auth**: SHA-256 hashed password check
