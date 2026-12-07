# Project 01: Exploratory Data Analysis (EDA) on Titanic
**InternCircle | Data Science & AI Track**

---

## 📋 Project Overview
This project performs a comprehensive exploratory data analysis on the classic Titanic passenger dataset using Pandas, Seaborn, and Matplotlib. It strictly follows the 8-step project guide and fulfills all submission requirements.

---

## 🎯 Three Initial Questions
1. **Did female passengers have a significantly higher survival rate than male passengers?**
2. **Did ticket class (socio-economic status: 1st, 2nd, 3rd) correlate strongly with survival?**
3. **How was age related to survival—did children have a higher survival rate across age bands?**

---

## 📊 Summary of Three Findings (With Real Numbers)

1. **Gender Finding**:
   > **Women survived at about 74.20% (233 out of 314 female passengers survived) compared with about 18.89% (109 out of 577 male passengers survived) for men.**  
   This proves the strict enforcement of the historical "women and children first" maritime evacuation protocol.

2. **Ticket Class Finding**:
   > **First-class passengers survived at 62.96% (136 of 216), compared to 47.28% (87 of 184) for second class and only 24.24% (119 of 491) for third class.**  
   Passengers in 1st class were more than 2.5 times as likely to survive as those in 3rd class, reflecting cabin proximity to lifeboat decks and socio-economic priority during the disaster.

3. **Age Band Finding**:
   > **Children (ages 0–12) had the highest survival rate across all age groups at 57.97% (40 of 69), while teenagers survived at 42.86% (30 of 70), middle-aged passengers at 39.06% (50 of 128), adults at 36.05% (217 of 602), and seniors (ages 60+) had the lowest survival rate at 22.73% (5 of 22).**  
   Age prioritization protected younger children, while older passengers faced significant mobility and survival disadvantages.

---

## 🧹 Data Cleaning Summary & Rationale
- **`age` (177 missing, 19.87%)**: Imputed using the median age grouped by `pclass` and `sex` (`df["age"] = df["age"].fillna(df.groupby(["pclass", "sex"])["age"].transform("median"))`). This avoids distortion from extreme outliers while respecting class- and sex-based demographic distributions.
- **`deck` (688 missing, 77.22%)**: Dropped entirely (`df.drop(columns=["deck"])`) because over 77% of entries were missing; imputing would inject artificial bias and noise.
- **`embarked` & `embark_town` (2 missing, 0.22%)**: Imputed with the mode (`'S'` / `'Southampton'`), preserving sample size without altering the distribution.
- **Duplicates (118 rows)**: Retained because rows without passenger names represent distinct individuals who shared demographic and ticket properties in third class.

---

## 📁 Project Deliverables

| File | Description |
|:---|:---|
| [`titanic_eda.ipynb`](./titanic_eda.ipynb) | Fully executed Jupyter Notebook with markdown narratives, outputs, and embedded visualizations |
| [`titanic_eda.html`](./titanic_eda.html) | Standalone, publication-ready exported HTML report |
| [`titanic_eda.py`](./titanic_eda.py) | Standalone executable Python analysis script |
| [`images/survival_analysis_charts.png`](./images/survival_analysis_charts.png) | High-resolution multi-panel visualization figure |
| [`README.md`](./README.md) | Official project documentation and written summary |

---

## ✅ Submission Checklist Verification
- [x] **Three clear questions are written at the start**
- [x] **Missing values are handled and the reasons explained**
- [x] **Groupings compare survival by at least three factors (Sex, Class, Age Band)**
- [x] **Each question has a one-sentence answer with a number**
- [x] **The notebook runs from top to bottom without errors**
- [x] **Headings and notes make it easy to follow**
