"""
Complete EDA for Loan Risk Assessment - Rule-Based System
Part 2: Bivariate, Multivariate, and Outlier Analysis
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats

# Load data
df = pd.read_csv('loan_applications_5000.csv')

# ============================================================================
# CALCULATE DERIVED METRICS
# ============================================================================
print("\n[CALCULATING DERIVED METRICS]")
print("="*80)

# DTI Ratio (existing)
df['existing_dti'] = (df['existing_total_emi'] / df['avg_monthly_income_12m']) * 100
df['existing_dti'] = df['existing_dti'].round(2)

# Loan-to-Annual-Income Ratio
df['loan_to_annual_income'] = df['requested_loan_amount'] / (df['avg_monthly_income_12m'] * 12)
df['loan_to_annual_income'] = df['loan_to_annual_income'].round(2)

# Experience Ratio
df['experience_ratio'] = df['employment_years'] / (df['age'] - 21)
df['experience_ratio'] = df['experience_ratio'].fillna(0).round(2)

# Income Stability Score
df['income_stability_score'] = 100 - df['income_variance_percent']

print("[OK] Calculated:")
print("  - existing_dti (Debt-to-Income Ratio)")
print("  - loan_to_annual_income")
print("  - experience_ratio")
print("  - income_stability_score")

# ============================================================================
# STEP 3B: BIVARIATE ANALYSIS
# ============================================================================
print("\n\n[STEP 3B] BIVARIATE ANALYSIS")
print("="*80)

# 1. DTI ANALYSIS
print("\n📊 1. DTI (DEBT-TO-INCOME) DISTRIBUTION:")
print("-" * 60)
dti_ranges = [
    ('Excellent', 0, 20),
    ('Good', 20, 30),
    ('Acceptable', 30, 40),
    ('High', 40, 50),
    ('Very High', 50, 200)
]

for label, low, high in dti_ranges:
    count = len(df[(df['existing_dti'] >= low) & (df['existing_dti'] < high)])
    pct = (count / len(df)) * 100
    print(f"  {label:12s} (<{high}%): {count:5d} ({pct:5.2f}%)")

print(f"\n  Mean DTI: {df['existing_dti'].mean():.2f}%")
print(f"  Median DTI: {df['existing_dti'].median():.2f}%")

# 2. EMPLOYMENT TYPE VS VARIANCE
print("\n\n📊 2. INCOME VARIANCE BY EMPLOYMENT TYPE:")
print("-" * 60)
variance_emp = df.groupby('employment_type')['income_variance_percent'].agg(
    ['mean', 'median', 'std', 'min', 'max']
).round(2)
print(variance_emp)

# 3. CREDIT SCORE VS INCOME CORRELATION
print("\n\n📊 3. CREDIT SCORE VS INCOME:")
print("-" * 60)
corr = df['credit_score'].corr(df['avg_monthly_income_12m'])
print(f"  Correlation: {corr:.4f}")
if abs(corr) > 0.5:
    print(f"  → Strong {'positive' if corr > 0 else 'negative'} relationship")
elif abs(corr) > 0.3:
    print(f"  → Moderate {'positive' if corr > 0 else 'negative'} relationship")
else:
    print(f"  → Weak relationship")

# 4. CREDIT SCORE BY LOAN COUNT
print("\n\n📊 4. CREDIT SCORE BY EXISTING LOAN COUNT:")
print("-" * 60)
score_loans = df.groupby('existing_loan_count')['credit_score'].agg(
    ['mean', 'median', 'count']
).round(2)
print(score_loans)

# 5. CREDIT SCORE BY EMPLOYMENT TYPE
print("\n\n📊 5. CREDIT SCORE BY EMPLOYMENT TYPE:")
print("-" * 60)
score_emp = df.groupby('employment_type')['credit_score'].agg(
    ['mean', 'median', 'std', 'count']
).round(2)
print(score_emp)

# 6. INCOME BY OCCUPATION
print("\n\n📊 6. INCOME BY OCCUPATION:")
print("-" * 60)
income_occ = df.groupby('occupation')['avg_monthly_income_12m'].agg(
    ['mean', 'median', 'std', 'count']
).sort_values('mean', ascending=False).round(0)
print(income_occ)

# 7. LOAN-TO-INCOME RATIO
print("\n\n📊 7. LOAN-TO-ANNUAL-INCOME RATIO:")
print("-" * 60)
for label, low, high in [('Conservative', 0, 2), ('Moderate', 2, 3), 
                          ('Aggressive', 3, 5), ('Very Aggressive', 5, 7), 
                          ('Extreme', 7, 100)]:
    count = len(df[(df['loan_to_annual_income'] >= low) & 
                   (df['loan_to_annual_income'] < high)])
    pct = (count / len(df)) * 100
    print(f"  {label:18s} ({low}-{high}x): {count:5d} ({pct:5.2f}%)")

# BIVARIATE VISUALIZATIONS
print("\n\nCreating Bivariate Visualizations...")

# Figure 4: Scatter Plots
fig, axes = plt.subplots(2, 3, figsize=(20, 12))
fig.suptitle('Bivariate Analysis - Scatter Plots', fontsize=16, fontweight='bold')

# Income vs Existing EMI
axes[0, 0].scatter(df['avg_monthly_income_12m'], df['existing_total_emi'], 
                   alpha=0.5, s=20)
axes[0, 0].set_title('Income vs Existing EMI', fontweight='bold')
axes[0, 0].set_xlabel('Monthly Income (₹)')
axes[0, 0].set_ylabel('Existing EMI (₹)')
axes[0, 0].grid(alpha=0.3)

# Credit Score vs Income
axes[0, 1].scatter(df['avg_monthly_income_12m'], df['credit_score'], 
                   alpha=0.5, s=20, color='green')
axes[0, 1].set_title('Credit Score vs Income', fontweight='bold')
axes[0, 1].set_xlabel('Monthly Income (₹)')
axes[0, 1].set_ylabel('Credit Score')
axes[0, 1].grid(alpha=0.3)

# Age vs Employment Years
axes[0, 2].scatter(df['age'], df['employment_years'], alpha=0.5, s=20, color='orange')
axes[0, 2].plot([21, 60], [0, 39], 'r--', linewidth=2, label='Max Possible')
axes[0, 2].set_title('Age vs Employment Years', fontweight='bold')
axes[0, 2].set_xlabel('Age')
axes[0, 2].set_ylabel('Employment Years')
axes[0, 2].legend()
axes[0, 2].grid(alpha=0.3)

# Income vs Loan Amount
axes[1, 0].scatter(df['avg_monthly_income_12m'], df['requested_loan_amount'], 
                   alpha=0.5, s=20, color='purple')
axes[1, 0].set_title('Income vs Requested Loan Amount', fontweight='bold')
axes[1, 0].set_xlabel('Monthly Income (₹)')
axes[1, 0].set_ylabel('Loan Amount (₹)')
axes[1, 0].grid(alpha=0.3)

# Credit Score by Loan Count
df.boxplot(column='credit_score', by='existing_loan_count', ax=axes[1, 1])
axes[1, 1].set_title('Credit Score by Loan Count', fontweight='bold')
axes[1, 1].set_xlabel('Existing Loan Count')
axes[1, 1].set_ylabel('Credit Score')
plt.sca(axes[1, 1])
plt.xticks(rotation=0)

# Variance vs Credit Score
axes[1, 2].scatter(df['income_variance_percent'], df['credit_score'], 
                   alpha=0.5, s=20, color='red')
axes[1, 2].set_title('Income Variance vs Credit Score', fontweight='bold')
axes[1, 2].set_xlabel('Income Variance (%)')
axes[1, 2].set_ylabel('Credit Score')
axes[1, 2].grid(alpha=0.3)

plt.tight_layout()
plt.savefig('4_bivariate_scatterplots.png', dpi=300, bbox_inches='tight')
print("  [OK] Saved: 4_bivariate_scatterplots.png")
plt.close()

# Figure 5: Box Plots
fig, axes = plt.subplots(2, 3, figsize=(20, 12))
fig.suptitle('Bivariate Analysis - Box Plots', fontsize=16, fontweight='bold')

# Employment Type vs Income
df.boxplot(column='avg_monthly_income_12m', by='employment_type', ax=axes[0, 0])
axes[0, 0].set_title('Income by Employment Type', fontweight='bold')
axes[0, 0].set_xlabel('Employment Type')
axes[0, 0].set_ylabel('Income (₹)')

# Employment Type vs Variance
df.boxplot(column='income_variance_percent', by='employment_type', ax=axes[0, 1])
axes[0, 1].set_title('Variance by Employment Type', fontweight='bold')
axes[0, 1].set_xlabel('Employment Type')
axes[0, 1].set_ylabel('Variance (%)')

# Employment Type vs Credit Score
df.boxplot(column='credit_score', by='employment_type', ax=axes[0, 2])
axes[0, 2].set_title('Credit Score by Employment Type', fontweight='bold')
axes[0, 2].set_xlabel('Employment Type')
axes[0, 2].set_ylabel('Credit Score')

# Occupation vs Income
df.boxplot(column='avg_monthly_income_12m', by='occupation', ax=axes[1, 0])
axes[1, 0].set_title('Income by Occupation', fontweight='bold')
axes[1, 0].set_xlabel('Occupation')
axes[1, 0].set_ylabel('Income (₹)')
plt.sca(axes[1, 0])
plt.xticks(rotation=45)

# Region vs Income
df.boxplot(column='avg_monthly_income_12m', by='region', ax=axes[1, 1])
axes[1, 1].set_title('Income by Region', fontweight='bold')
axes[1, 1].set_xlabel('Region')
axes[1, 1].set_ylabel('Income (₹)')

# Region vs Credit Score
df.boxplot(column='credit_score', by='region', ax=axes[1, 2])
axes[1, 2].set_title('Credit Score by Region', fontweight='bold')
axes[1, 2].set_xlabel('Region')
axes[1, 2].set_ylabel('Credit Score')

plt.tight_layout()
plt.savefig('5_bivariate_boxplots.png', dpi=300, bbox_inches='tight')
print("  [OK] Saved: 5_bivariate_boxplots.png")
plt.close()

# ============================================================================
# STEP 3C: MULTIVARIATE ANALYSIS
# ============================================================================
print("\n\n[STEP 3C] MULTIVARIATE ANALYSIS")
print("="*80)

# CORRELATION MATRIX
print("\n3C.1 Correlation Matrix:")
print("-" * 60)
corr_cols = ['age', 'avg_monthly_income_12m', 'income_variance_percent', 
             'employment_years', 'credit_score', 'existing_loan_count',
             'existing_total_emi', 'requested_loan_amount', 'existing_dti']

corr_matrix = df[corr_cols].corr()
print(corr_matrix.round(3))

# Correlation Heatmap
plt.figure(figsize=(14, 10))
sns.heatmap(corr_matrix, annot=True, fmt='.2f', cmap='coolwarm', 
            center=0, square=True, linewidths=1, cbar_kws={"shrink": 0.8})
plt.title('Correlation Matrix', fontsize=16, fontweight='bold', pad=20)
plt.tight_layout()
plt.savefig('6_correlation_matrix.png', dpi=300, bbox_inches='tight')
print("\n  [OK] Saved: 6_correlation_matrix.png")
plt.close()

# EMPLOYMENT × OCCUPATION MATRIX
print("\n\n3C.2 Employment Type × Occupation Matrix:")
print("-" * 60)
emp_occ = df.groupby(['employment_type', 'occupation']).agg({
    'customer_id': 'count',
    'credit_score': 'mean',
    'avg_monthly_income_12m': 'mean',
    'income_variance_percent': 'mean'
}).round(2)
emp_occ.columns = ['Count', 'Avg_Credit', 'Avg_Income', 'Avg_Variance']
print(emp_occ)

# Heatmaps
fig, axes = plt.subplots(1, 2, figsize=(18, 6))
fig.suptitle('Employment Type × Occupation Analysis', 
             fontsize=16, fontweight='bold')

# Credit Score Heatmap
credit_pivot = df.pivot_table(values='credit_score', index='employment_type', 
                               columns='occupation', aggfunc='mean')
sns.heatmap(credit_pivot, annot=True, fmt='.0f', cmap='RdYlGn', ax=axes[0])
axes[0].set_title('Average Credit Score', fontweight='bold')

# Income Heatmap
income_pivot = df.pivot_table(values='avg_monthly_income_12m', 
                               index='employment_type', 
                               columns='occupation', aggfunc='mean')
sns.heatmap(income_pivot, annot=True, fmt='.0f', cmap='YlOrRd', ax=axes[1])
axes[1].set_title('Average Income (₹)', fontweight='bold')

plt.tight_layout()
plt.savefig('7_multivariate_emp_occ.png', dpi=300, bbox_inches='tight')
print("\n  [OK] Saved: 7_multivariate_emp_occ.png")
plt.close()

# RISK SEGMENTATION
print("\n\n3C.3 Multi-Factor Risk Segmentation:")
print("="*80)

# Premium (Low Risk)
premium = df[
    (df['credit_score'] >= 750) &
    (df['existing_dti'] < 30) &
    (df['income_variance_percent'] < 20) &
    (df['employment_years'] >= 5) &
    (df['existing_loan_count'] <= 1)
]

# Standard (Medium-Low Risk)
standard = df[
    (df['credit_score'].between(680, 749)) &
    (df['existing_dti'] < 40) &
    (df['income_variance_percent'] < 30) &
    (df['employment_years'] >= 3) &
    (df['existing_loan_count'] <= 2) &
    (~df.index.isin(premium.index))
]

# Subprime (Medium-High Risk)
subprime = df[
    (df['credit_score'].between(620, 679)) &
    (df['existing_dti'] < 50) &
    (df['employment_years'] >= 2) &
    (~df.index.isin(premium.index)) &
    (~df.index.isin(standard.index))
]

# High Risk
high_risk = df[
    (df['credit_score'] < 620) |
    (df['existing_dti'] >= 50) |
    ((df['income_variance_percent'] > 35) & (df['existing_loan_count'] >= 3))
]
high_risk = high_risk[~high_risk.index.isin(premium.index.union(standard.index).union(subprime.index))]

print(f"  Premium (Low Risk):         {len(premium):5d} ({len(premium)/len(df)*100:5.2f}%)")
print(f"  Standard (Medium-Low):      {len(standard):5d} ({len(standard)/len(df)*100:5.2f}%)")
print(f"  Subprime (Medium-High):     {len(subprime):5d} ({len(subprime)/len(df)*100:5.2f}%)")
print(f"  High Risk:                  {len(high_risk):5d} ({len(high_risk)/len(df)*100:5.2f}%)")

# ============================================================================
# STEP 3D: OUTLIER/ANOMALY DETECTION
# ============================================================================
print("\n\n[STEP 3D] OUTLIER & ANOMALY DETECTION")
print("="*80)

print("\n3D.1 Statistical Outliers (IQR Method):")
print("-" * 60)

outlier_summary = {}
for col in ['age', 'avg_monthly_income_12m', 'credit_score', 'existing_total_emi', 
            'requested_loan_amount']:
    Q1 = df[col].quantile(0.25)
    Q3 = df[col].quantile(0.75)
    IQR = Q3 - Q1
    lower_bound = Q1 - 1.5 * IQR
    upper_bound = Q3 + 1.5 * IQR
    
    outliers = df[(df[col] < lower_bound) | (df[col] > upper_bound)]
    outlier_summary[col] = len(outliers)
    print(f"  {col:30s}: {len(outliers):5d} outliers ({len(outliers)/len(df)*100:.2f}%)")

print("\n\n3D.2 Business Logic Violations:")
print("-" * 60)

# Violation 1: Experience > Age-21
v1 = df[df['employment_years'] > (df['age'] - 21)]
print(f"  employment_years > (age-21):     {len(v1):5d}")

# Violation 2: Loan count 0 but EMI > 0
v2 = df[(df['existing_loan_count'] == 0) & (df['existing_total_emi'] > 0)]
print(f"  loan_count=0 but emi>0:          {len(v2):5d}")

# Violation 3: EMI > Income
v3 = df[df['existing_total_emi'] > df['avg_monthly_income_12m']]
print(f"  emi > income:                    {len(v3):5d}")

# Violation 4: Wrong variance for employment type
v4_sal = df[(df['employment_type'] == 'Salaried') & (df['income_variance_percent'] > 20)]
v4_free = df[(df['employment_type'] == 'Freelancer') & (df['income_variance_percent'] < 15)]
print(f"  Salaried with variance >20%:     {len(v4_sal):5d}")
print(f"  Freelancer with variance <15%:   {len(v4_free):5d}")

print("\n\n3D.3 Extreme Combinations (Manual Review Needed):")
print("-" * 60)

# High income + Low credit
extreme1 = df[(df['avg_monthly_income_12m'] > 100000) & (df['credit_score'] < 600)]
print(f"  High income (>₹100K) + Poor credit (<600):      {len(extreme1):5d}")

# Low income + Large loan request
extreme2 = df[(df['avg_monthly_income_12m'] < 30000) & (df['requested_loan_amount'] > 1000000)]
print(f"  Low income (<₹30K) + Large loan (>₹10L):        {len(extreme2):5d}")

# Excellent credit + Many loans
extreme3 = df[(df['credit_score'] > 850) & (df['existing_loan_count'] >= 3)]
print(f"  Excellent credit (>850) + Many loans (≥3):      {len(extreme3):5d}")

# Old age + Long tenure
extreme4 = df[(df['age'] > 55) & (df['requested_loan_tenure_years'] >= 15)]
print(f"  Age >55 + Long tenure (≥15 years):              {len(extreme4):5d}")

print("\n" + "="*80)
print("[OK] EDA COMPLETE!")
print("="*80)
print("\nNext: Run Part 3 for Rule Creation & Summary")