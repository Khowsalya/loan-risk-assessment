"""
Complete EDA for Loan Risk Assessment - Rule-Based System
Part 1: Data Loading, Cleaning, and Univariate Analysis
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
import warnings
warnings.filterwarnings('ignore')

# Set display options
pd.set_option('display.max_columns', None)
pd.set_option('display.width', None)
pd.set_option('display.max_rows', 100)

# Set visualization style
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (12, 6)

print("="*80)
print("LOAN RISK ASSESSMENT - EXPLORATORY DATA ANALYSIS")
print("="*80)

# ============================================================================
# STEP 1: LOAD DATA
# ============================================================================
print("\n[STEP 1] LOADING DATA")
print("="*80)

# Load CSV
df = pd.read_csv('loan_applications_5000.csv')

print(f"✓ Dataset loaded: {len(df):,} records, {len(df.columns)} columns")
print("\nFirst 5 records:")
print(df.head())

# ============================================================================
# STEP 2: DATA CLEANING & VALIDATION
# ============================================================================
print("\n\n[STEP 2] DATA CLEANING & VALIDATION")
print("="*80)

print("\n2.1 Dataset Info:")
print(df.info())

print("\n2.2 Missing Values:")
missing = df.isnull().sum()
if missing.sum() == 0:
    print("✓ No missing values")
else:
    print(missing[missing > 0])

print(f"\n2.3 Duplicates: {df.duplicated().sum()}")

print("\n2.4 Range Validation:")
checks = {
    'age': (21, 60),
    'credit_score': (300, 900),
    'income_variance_percent': (5, 40),
    'employment_years': (0, 25),
    'existing_loan_count': (0, 4),
}

for col, (min_val, max_val) in checks.items():
    invalid = df[(df[col] < min_val) | (df[col] > max_val)]
    status = "✓" if len(invalid) == 0 else "⚠"
    print(f"  {status} {col}: {len(invalid)} out of range")

print("\n2.5 Logical Consistency:")
invalid_exp = df[df['employment_years'] > (df['age'] - 21)]
invalid_emi = df[(df['existing_loan_count'] == 0) & (df['existing_total_emi'] > 0)]
invalid_dti = df[df['existing_total_emi'] > df['avg_monthly_income_12m']]

print(f"  employment_years > (age-21): {len(invalid_exp)}")
print(f"  loan_count=0 but emi>0: {len(invalid_emi)}")
print(f"  emi > income: {len(invalid_dti)}")

# ============================================================================
# STEP 3A: UNIVARIATE ANALYSIS
# ============================================================================
print("\n\n[STEP 3A] UNIVARIATE ANALYSIS")
print("="*80)

numerical_cols = ['age', 'avg_monthly_income_12m', 'income_variance_percent', 
                  'employment_years', 'credit_score', 'existing_loan_count',
                  'existing_total_emi', 'requested_loan_amount', 
                  'requested_loan_tenure_years']

categorical_cols = ['region', 'employment_type', 'occupation']

print("\n3A.1 Summary Statistics:")
print(df[numerical_cols].describe().T.round(2))

# CREDIT SCORE ANALYSIS
print("\n\n📊 CREDIT SCORE BREAKDOWN:")
print("-" * 60)
credit_ranges = [
    ('Poor', 300, 550),
    ('Fair', 551, 650),
    ('Good', 651, 750),
    ('Very Good', 751, 850),
    ('Excellent', 851, 900)
]

for label, low, high in credit_ranges:
    count = len(df[(df['credit_score'] >= low) & (df['credit_score'] <= high)])
    pct = (count / len(df)) * 100
    print(f"  {label:12s} ({low:3d}-{high:3d}): {count:5d} ({pct:5.2f}%)")

print(f"\n  Mean: {df['credit_score'].mean():.2f}")
print(f"  Median: {df['credit_score'].median():.2f}")

# INCOME ANALYSIS
print("\n\n💰 INCOME BREAKDOWN:")
print("-" * 60)
income_brackets = [
    ('Low', 0, 40000),
    ('Lower-Middle', 40000, 60000),
    ('Middle', 60000, 80000),
    ('Upper-Middle', 80000, 100000),
    ('High', 100000, 300000)
]

for label, low, high in income_brackets:
    count = len(df[(df['avg_monthly_income_12m'] >= low) & 
                   (df['avg_monthly_income_12m'] < high)])
    pct = (count / len(df)) * 100
    print(f"  {label:15s} (₹{low//1000:3d}K-{high//1000:3d}K): {count:5d} ({pct:5.2f}%)")

print(f"\n  Mean: ₹{df['avg_monthly_income_12m'].mean():,.0f}")
print(f"  Median: ₹{df['avg_monthly_income_12m'].median():,.0f}")

# INCOME VARIANCE ANALYSIS
print("\n\n📈 INCOME VARIANCE BREAKDOWN:")
print("-" * 60)
for label, low, high in [('Very Stable', 0, 15), ('Stable', 15, 25), 
                          ('Moderate', 25, 35), ('Volatile', 35, 50)]:
    count = len(df[(df['income_variance_percent'] >= low) & 
                   (df['income_variance_percent'] < high)])
    pct = (count / len(df)) * 100
    print(f"  {label:12s} (<{high}%): {count:5d} ({pct:5.2f}%)")

# EMPLOYMENT YEARS ANALYSIS
print("\n\n👔 EMPLOYMENT EXPERIENCE:")
print("-" * 60)
for label, low, high in [('Entry', 0, 2), ('Early Career', 3, 5), 
                          ('Mid Career', 6, 10), ('Senior', 11, 15), 
                          ('Expert', 16, 30)]:
    count = len(df[(df['employment_years'] >= low) & 
                   (df['employment_years'] <= high)])
    pct = (count / len(df)) * 100
    print(f"  {label:15s} ({low:2d}-{high:2d} yrs): {count:5d} ({pct:5.2f}%)")

# EXISTING LOANS ANALYSIS
print("\n\n💳 EXISTING LOAN COUNT:")
print("-" * 60)
for i in range(5):
    count = len(df[df['existing_loan_count'] == i])
    pct = (count / len(df)) * 100
    print(f"  {i} loans: {count:5d} ({pct:5.2f}%)")

# CATEGORICAL ANALYSIS
print("\n\n3A.2 Categorical Variables:")
print("="*80)

for col in categorical_cols:
    print(f"\n📌 {col.upper()}:")
    print("-" * 60)
    freq = df[col].value_counts()
    for val, count in freq.items():
        pct = (count / len(df)) * 100
        print(f"  {val:20s}: {count:5d} ({pct:5.2f}%)")

# VISUALIZATIONS
print("\n\n3A.3 Creating Visualizations...")

# Figure 1: Distributions
fig, axes = plt.subplots(3, 3, figsize=(18, 14))
fig.suptitle('Univariate Analysis - Distributions', fontsize=16, fontweight='bold')

for idx, col in enumerate(numerical_cols):
    row, col_idx = idx // 3, idx % 3
    ax = axes[row, col_idx]
    ax.hist(df[col], bins=30, edgecolor='black', alpha=0.7, color='steelblue')
    ax.set_title(col.replace('_', ' ').title(), fontweight='bold')
    ax.set_xlabel('')
    ax.set_ylabel('Frequency')
    ax.grid(axis='y', alpha=0.3)

plt.tight_layout()
plt.savefig('1_univariate_distributions.png', dpi=300, bbox_inches='tight')
print("  ✓ Saved: 1_univariate_distributions.png")
plt.close()

# Figure 2: Box Plots
fig, axes = plt.subplots(3, 3, figsize=(18, 14))
fig.suptitle('Univariate Analysis - Box Plots (Outlier Detection)', 
             fontsize=16, fontweight='bold')

for idx, col in enumerate(numerical_cols):
    row, col_idx = idx // 3, idx % 3
    ax = axes[row, col_idx]
    ax.boxplot(df[col], vert=True)
    ax.set_title(col.replace('_', ' ').title(), fontweight='bold')
    ax.set_ylabel('')
    ax.grid(axis='y', alpha=0.3)

plt.tight_layout()
plt.savefig('2_univariate_boxplots.png', dpi=300, bbox_inches='tight')
print("  ✓ Saved: 2_univariate_boxplots.png")
plt.close()

# Figure 3: Categorical
fig, axes = plt.subplots(1, 3, figsize=(18, 6))
fig.suptitle('Univariate Analysis - Categorical Variables', 
             fontsize=16, fontweight='bold')

for idx, col in enumerate(categorical_cols):
    df[col].value_counts().plot(kind='bar', ax=axes[idx], 
                                 color='steelblue', edgecolor='black')
    axes[idx].set_title(col.replace('_', ' ').title(), fontweight='bold')
    axes[idx].set_xlabel('')
    axes[idx].set_ylabel('Count')
    axes[idx].tick_params(axis='x', rotation=45)
    axes[idx].grid(axis='y', alpha=0.3)

plt.tight_layout()
plt.savefig('3_univariate_categorical.png', dpi=300, bbox_inches='tight')
print("  ✓ Saved: 3_univariate_categorical.png")
plt.close()

print("\n" + "="*80)
print("✓ UNIVARIATE ANALYSIS COMPLETE!")
print("="*80)
print("\nNext: Run Part 2 for Bivariate & Multivariate Analysis")