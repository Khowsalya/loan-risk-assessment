import streamlit as st
import pandas as pd

# Load pre-calculated risk categories
df = pd.read_csv('loan_applications_with_risk_assessment.csv')

st.write("Data loaded successfully!")
st.write(f"Total records: {len(df)}")
st.write(f"Columns: {len(df.columns)}")

st.set_page_config(layout="centered", page_title="Loan Risk Categorizer")
st.title("✅ Loan Risk Categorizer")

# 1. RISK CATEGORY DISTRIBUTION (Primary)
col1, col2 = st.columns([2, 1])
with col1:
    risk_counts = df['risk_category'].value_counts()
    st.metric("Applications Categorized", f"{len(df):,}")
    st.progress(risk_counts['LOW_RISK']/len(df), 
                text=f"LOW RISK: {risk_counts.get('LOW_RISK',0)} apps")

# 2. APPROVAL ACTIONS (Operational)
st.subheader("📋 Today's Actions")
actions = df['approval_recommendation'].value_counts()
for action, count in actions.items():
    color = {"AUTO_APPROVE":"#28a745", "STANDARD_APPROVE":"#ffc107", 
             "MANUAL_REVIEW":"#fd7e14", "REJECT":"#dc3545"}[action]
    st.markdown(f"""
    <div style="background-color:{color}15; padding:10px; border-radius:5px; margin:5px 0">
        <b>{action.replace('_',' ')}</b>: {count} applications
    </div>
    """, unsafe_allow_html=True)

# 3. EXCEPTION ALERTS (Critical only)
high_risk = df[df['risk_category']=='HIGH_RISK']
if len(high_risk) > 0:
    st.warning(f"⚠️ {len(high_risk)} HIGH RISK applications require review", icon="⚠️")
    with st.expander("View rejection triggers"):
        triggers = [
            (len(high_risk[high_risk['credit_score']<600]), "Credit Score < 600"),
            (len(high_risk[high_risk['existing_dti']>55]), "DTI > 55%"),
            (len(high_risk[(high_risk['income_variance_percent']>40) & 
                          (high_risk['existing_loan_count']>=3)]), 
             "High variance + 3+ loans")
        ]
        for count, reason in triggers:
            if count > 0:
                st.markdown(f"• {count} apps: {reason}")

# 4. RISK ASSESSMENT RULES
st.subheader("📊 Risk Assessment Rules")
st.markdown("""
**Risk Score Calculation (0-18 points):**

**Credit Score:**
- ≥750: 0 points (Excellent)
- 680-749: 2 points (Good)  
- 620-679: 4 points (Fair)
- <620: 6 points (Poor)

**Debt-to-Income Ratio:**
- ≤30%: 0 points
- 31-40%: 2 points
- 41-50%: 4 points
- >50%: 6 points

**Income Variance:**
- ≤20%: 0 points (Stable)
- 21-30%: 2 points
- 31-40%: 4 points
- >40%: 6 points (Volatile)

**Employment Years:**
- ≥5 years: 0 points
- 3-4 years: 2 points
- <3 years: 4 points

**Existing Loans:**
- 0-1 loans: 0 points
- 2 loans: 2 points
- 3+ loans: 4 points

**Risk Categories:**
- **LOW RISK** (0-4 points): Auto-approve at 9% interest
- **MEDIUM-LOW RISK** (5-8 points): Standard approve at 10.5% interest
- **MEDIUM RISK** (9-12 points): Manual review at 12% interest
- **HIGH RISK** (13-18 points): Reject at 14% interest
""")

# 5. TOP 5 RISK RULES DISTRIBUTION
st.subheader("📈 Top 5 Risk Rules Distribution")

# Credit Score Distribution
st.markdown("**1. Credit Score Distribution:**")
credit_bins = pd.cut(df['credit_score'], 
                     bins=[0, 619, 679, 749, 900], 
                     labels=['<620 (Poor)', '620-679 (Fair)', '680-749 (Good)', '≥750 (Excellent)'])
credit_dist = credit_bins.value_counts().sort_index()
credit_pct = (credit_dist / len(df) * 100).round(1)
credit_table = pd.DataFrame({'Count': credit_dist, 'Percentage': credit_pct})
st.table(credit_table)

# DTI Distribution
st.markdown("**2. Debt-to-Income Ratio Distribution:**")
dti_bins = pd.cut(df['existing_dti'], 
                  bins=[0, 30, 40, 50, 200], 
                  labels=['≤30% (Low)', '31-40% (Medium)', '41-50% (High)', '>50% (Very High)'])
dti_dist = dti_bins.value_counts().sort_index()
dti_pct = (dti_dist / len(df) * 100).round(1)
dti_table = pd.DataFrame({'Count': dti_dist, 'Percentage': dti_pct})
st.table(dti_table)

# Income Variance Distribution
st.markdown("**3. Income Variance Distribution:**")
var_bins = pd.cut(df['income_variance_percent'], 
                  bins=[0, 20, 30, 40, 100], 
                  labels=['≤20% (Stable)', '21-30% (Moderate)', '31-40% (Variable)', '>40% (Volatile)'])
var_dist = var_bins.value_counts().sort_index()
var_pct = (var_dist / len(df) * 100).round(1)
var_table = pd.DataFrame({'Count': var_dist, 'Percentage': var_pct})
st.table(var_table)

# Employment Years Distribution
st.markdown("**4. Employment Years Distribution:**")
emp_bins = pd.cut(df['employment_years'], 
                  bins=[0, 2, 4, 30], 
                  labels=['<3 years (Entry)', '3-4 years (Mid)', '≥5 years (Senior)'])
emp_dist = emp_bins.value_counts().sort_index()
emp_pct = (emp_dist / len(df) * 100).round(1)
emp_table = pd.DataFrame({'Count': emp_dist, 'Percentage': emp_pct})
st.table(emp_table)

# Existing Loans Distribution
st.markdown("**5. Existing Loans Distribution:**")
loan_bins = pd.cut(df['existing_loan_count'], 
                   bins=[-1, 0, 1, 2, 10], 
                   labels=['0 loans', '1 loan', '2 loans', '3+ loans'])
loan_dist = loan_bins.value_counts().sort_index()
loan_pct = (loan_dist / len(df) * 100).round(1)
loan_table = pd.DataFrame({'Count': loan_dist, 'Percentage': loan_pct})
st.table(loan_table)