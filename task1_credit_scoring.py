"""
CodeAlpha Machine Learning Internship
TASK 1: Credit Scoring Model
Objective: Predict an individual's creditworthiness using past financial data
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import (classification_report, confusion_matrix, 
                             accuracy_score, precision_score, recall_score, 
                             f1_score, roc_auc_score, roc_curve)
import warnings
warnings.filterwarnings('ignore')

print("="*70)
print(" "*15 + "CREDIT SCORING MODEL")
print("="*70)

# Generate synthetic credit data (In real scenario, use actual datasets)
np.random.seed(42)

def generate_credit_data(n_samples=2000):
    """Generate synthetic credit data for demonstration"""
    
    data = {
        'age': np.random.randint(18, 70, n_samples),
        'income': np.random.randint(20000, 200000, n_samples),
        'loan_amount': np.random.randint(5000, 100000, n_samples),
        'credit_history_months': np.random.randint(0, 240, n_samples),
        'num_credit_accounts': np.random.randint(0, 15, n_samples),
        'num_late_payments': np.random.randint(0, 10, n_samples),
        'debt_to_income_ratio': np.random.uniform(0, 1, n_samples),
        'employment_length': np.random.randint(0, 30, n_samples),
        'num_credit_inquiries': np.random.randint(0, 8, n_samples),
        'total_debt': np.random.randint(0, 150000, n_samples),
    }
    
    df = pd.DataFrame(data)
    
    # Create target variable based on logical rules
    df['credit_score'] = (
        (df['income'] > 50000).astype(int) * 30 +
        (df['num_late_payments'] < 2).astype(int) * 25 +
        (df['debt_to_income_ratio'] < 0.4).astype(int) * 20 +
        (df['credit_history_months'] > 24).astype(int) * 15 +
        (df['employment_length'] > 2).astype(int) * 10 +
        np.random.randint(-10, 10, n_samples)
    )
    
    # Binary classification: Good (1) or Bad (0) credit
    df['creditworthy'] = (df['credit_score'] > 50).astype(int)
    df = df.drop('credit_score', axis=1)
    
    return df

# Load/Generate data
print("\n[1] Loading Credit Data...")
df = generate_credit_data(2000)
print(f"Dataset shape: {df.shape}")
print(f"\nFirst few records:\n{df.head()}")

# Exploratory Data Analysis
print("\n[2] Exploratory Data Analysis...")
print(f"\nDataset Info:")
print(df.info())
print(f"\nStatistical Summary:")
print(df.describe())
print(f"\nTarget Distribution:")
print(df['creditworthy'].value_counts())
print(f"Creditworthy: {df['creditworthy'].sum()} ({df['creditworthy'].mean()*100:.2f}%)")
print(f"Not Creditworthy: {(1-df['creditworthy']).sum()} ({(1-df['creditworthy'].mean())*100:.2f}%)")

# Check for missing values
print(f"\nMissing Values:\n{df.isnull().sum()}")

# Feature Engineering
print("\n[3] Feature Engineering...")
df['income_to_loan_ratio'] = df['income'] / (df['loan_amount'] + 1)
df['avg_debt_per_account'] = df['total_debt'] / (df['num_credit_accounts'] + 1)
df['payment_reliability'] = 1 / (df['num_late_payments'] + 1)
print("Created new features: income_to_loan_ratio, avg_debt_per_account, payment_reliability")

# Prepare features and target
X = df.drop('creditworthy', axis=1)
y = df['creditworthy']

# Split the data
print("\n[4] Splitting Data...")
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
print(f"Training set: {X_train.shape}")
print(f"Testing set: {X_test.shape}")

# Feature Scaling
print("\n[5] Scaling Features...")
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)
print("Features scaled using StandardScaler")

# Model Training and Evaluation
print("\n[6] Training Multiple Models...")
print("="*70)

models = {
    'Logistic Regression': LogisticRegression(random_state=42, max_iter=1000),
    'Decision Tree': DecisionTreeClassifier(random_state=42, max_depth=10),
    'Random Forest': RandomForestClassifier(n_estimators=100, random_state=42),
    'Gradient Boosting': GradientBoostingClassifier(n_estimators=100, random_state=42)
}

results = {}

for name, model in models.items():
    print(f"\n--- {name} ---")
    
    # Train model
    if name == 'Logistic Regression':
        model.fit(X_train_scaled, y_train)
        y_pred = model.predict(X_test_scaled)
        y_pred_proba = model.predict_proba(X_test_scaled)[:, 1]
    else:
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        y_pred_proba = model.predict_proba(X_test)[:, 1]
    
    # Calculate metrics
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred)
    recall = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    roc_auc = roc_auc_score(y_test, y_pred_proba)
    
    # Cross-validation score
    if name == 'Logistic Regression':
        cv_scores = cross_val_score(model, X_train_scaled, y_train, cv=5)
    else:
        cv_scores = cross_val_score(model, X_train, y_train, cv=5)
    
    results[name] = {
        'model': model,
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1_score': f1,
        'roc_auc': roc_auc,
        'cv_mean': cv_scores.mean(),
        'cv_std': cv_scores.std(),
        'y_pred': y_pred,
        'y_pred_proba': y_pred_proba
    }
    
    print(f"Accuracy:  {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall:    {recall:.4f}")
    print(f"F1-Score:  {f1:.4f}")
    print(f"ROC-AUC:   {roc_auc:.4f}")
    print(f"CV Score:  {cv_scores.mean():.4f} (+/- {cv_scores.std():.4f})")

# Model Comparison
print("\n" + "="*70)
print(" "*20 + "MODEL COMPARISON")
print("="*70)

comparison_df = pd.DataFrame({
    'Model': list(results.keys()),
    'Accuracy': [results[m]['accuracy'] for m in results.keys()],
    'Precision': [results[m]['precision'] for m in results.keys()],
    'Recall': [results[m]['recall'] for m in results.keys()],
    'F1-Score': [results[m]['f1_score'] for m in results.keys()],
    'ROC-AUC': [results[m]['roc_auc'] for m in results.keys()],
})

print("\n", comparison_df.to_string(index=False))

# Find best model
best_model_name = max(results.keys(), key=lambda x: results[x]['roc_auc'])
best_model = results[best_model_name]['model']

print(f"\n🏆 Best Model: {best_model_name}")
print(f"   ROC-AUC Score: {results[best_model_name]['roc_auc']:.4f}")

# Detailed Classification Report for Best Model
print(f"\n[7] Detailed Classification Report - {best_model_name}")
print("="*70)
print(classification_report(y_test, results[best_model_name]['y_pred'], 
                          target_names=['Not Creditworthy', 'Creditworthy']))

# Confusion Matrix
print("\n[8] Confusion Matrix")
cm = confusion_matrix(y_test, results[best_model_name]['y_pred'])
print(cm)
print(f"\nTrue Negatives:  {cm[0][0]}")
print(f"False Positives: {cm[0][1]}")
print(f"False Negatives: {cm[1][0]}")
print(f"True Positives:  {cm[1][1]}")

# Feature Importance (for tree-based models)
if best_model_name in ['Decision Tree', 'Random Forest', 'Gradient Boosting']:
    print(f"\n[9] Feature Importance - {best_model_name}")
    print("="*70)
    
    feature_importance = pd.DataFrame({
        'Feature': X.columns,
        'Importance': best_model.feature_importances_
    }).sort_values('Importance', ascending=False)
    
    print(feature_importance.to_string(index=False))
    
    print("\nTop 5 Most Important Features:")
    for idx, row in feature_importance.head().iterrows():
        print(f"  {row['Feature']}: {row['Importance']:.4f}")

# Sample Predictions
print("\n[10] Sample Predictions")
print("="*70)
sample_indices = np.random.choice(len(X_test), 5, replace=False)

for idx in sample_indices:
    actual = y_test.iloc[idx]
    if best_model_name == 'Logistic Regression':
        predicted = results[best_model_name]['model'].predict(X_test_scaled[idx:idx+1])[0]
        probability = results[best_model_name]['model'].predict_proba(X_test_scaled[idx:idx+1])[0]
    else:
        predicted = results[best_model_name]['model'].predict(X_test.iloc[idx:idx+1])[0]
        probability = results[best_model_name]['model'].predict_proba(X_test.iloc[idx:idx+1])[0]
    
    print(f"\nSample {idx}:")
    print(f"  Income: ${X_test.iloc[idx]['income']:,.0f}")
    print(f"  Loan Amount: ${X_test.iloc[idx]['loan_amount']:,.0f}")
    print(f"  Late Payments: {X_test.iloc[idx]['num_late_payments']}")
    print(f"  Debt-to-Income: {X_test.iloc[idx]['debt_to_income_ratio']:.2f}")
    print(f"  Actual: {'Creditworthy' if actual == 1 else 'Not Creditworthy'}")
    print(f"  Predicted: {'Creditworthy' if predicted == 1 else 'Not Creditworthy'}")
    print(f"  Confidence: {probability[predicted]*100:.2f}%")
    print(f"  Status: {'✓ Correct' if actual == predicted else '✗ Incorrect'}")

# Visualization
print("\n[11] Generating Visualizations...")

# Create figure with subplots
fig, axes = plt.subplots(2, 2, figsize=(15, 12))

# 1. Model Comparison
ax1 = axes[0, 0]
metrics = ['Accuracy', 'Precision', 'Recall', 'F1-Score', 'ROC-AUC']
x = np.arange(len(models))
width = 0.15

for i, metric in enumerate(metrics):
    values = [results[m][metric.lower().replace('-', '_')] for m in results.keys()]
    ax1.bar(x + i*width, values, width, label=metric)

ax1.set_xlabel('Models')
ax1.set_ylabel('Score')
ax1.set_title('Model Performance Comparison')
ax1.set_xticks(x + width * 2)
ax1.set_xticklabels(results.keys(), rotation=45, ha='right')
ax1.legend()
ax1.grid(True, alpha=0.3)

# 2. Confusion Matrix Heatmap
ax2 = axes[0, 1]
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax2)
ax2.set_title(f'Confusion Matrix - {best_model_name}')
ax2.set_ylabel('Actual')
ax2.set_xlabel('Predicted')

# 3. ROC Curve
ax3 = axes[1, 0]
for name in results.keys():
    fpr, tpr, _ = roc_curve(y_test, results[name]['y_pred_proba'])
    ax3.plot(fpr, tpr, label=f"{name} (AUC = {results[name]['roc_auc']:.3f})")

ax3.plot([0, 1], [0, 1], 'k--', label='Random Classifier')
ax3.set_xlabel('False Positive Rate')
ax3.set_ylabel('True Positive Rate')
ax3.set_title('ROC Curves - All Models')
ax3.legend()
ax3.grid(True, alpha=0.3)

# 4. Feature Importance (if applicable)
ax4 = axes[1, 1]
if best_model_name in ['Decision Tree', 'Random Forest', 'Gradient Boosting']:
    top_features = feature_importance.head(10)
    ax4.barh(top_features['Feature'], top_features['Importance'])
    ax4.set_xlabel('Importance')
    ax4.set_title(f'Top 10 Feature Importance - {best_model_name}')
    ax4.invert_yaxis()
else:
    # Distribution of predictions
    ax4.hist([results[best_model_name]['y_pred_proba'][y_test == 0], 
              results[best_model_name]['y_pred_proba'][y_test == 1]], 
             bins=30, label=['Not Creditworthy', 'Creditworthy'], alpha=0.7)
    ax4.set_xlabel('Predicted Probability')
    ax4.set_ylabel('Frequency')
    ax4.set_title('Prediction Probability Distribution')
    ax4.legend()

plt.tight_layout()
plt.savefig('/mnt/user-data/outputs/credit_scoring_analysis.png', dpi=300, bbox_inches='tight')
print("✓ Visualizations saved as 'credit_scoring_analysis.png'")

# Save model
import pickle
model_filename = '/mnt/user-data/outputs/best_credit_model.pkl'
with open(model_filename, 'wb') as f:
    pickle.dump(best_model, f)
print(f"✓ Best model saved as 'best_credit_model.pkl'")

# Save results summary
summary = pd.DataFrame({
    'Metric': ['Best Model', 'Accuracy', 'Precision', 'Recall', 'F1-Score', 'ROC-AUC'],
    'Value': [
        best_model_name,
        f"{results[best_model_name]['accuracy']:.4f}",
        f"{results[best_model_name]['precision']:.4f}",
        f"{results[best_model_name]['recall']:.4f}",
        f"{results[best_model_name]['f1_score']:.4f}",
        f"{results[best_model_name]['roc_auc']:.4f}"
    ]
})

summary.to_csv('/mnt/user-data/outputs/credit_model_summary.csv', index=False)
print("✓ Summary saved as 'credit_model_summary.csv'")

print("\n" + "="*70)
print(" "*15 + "ANALYSIS COMPLETE!")
print("="*70)
print(f"\n📊 Key Findings:")
print(f"   • Best performing model: {best_model_name}")
print(f"   • Overall accuracy: {results[best_model_name]['accuracy']*100:.2f}%")
print(f"   • ROC-AUC score: {results[best_model_name]['roc_auc']:.4f}")
print(f"   • The model can effectively predict creditworthiness")
print(f"\n📁 Generated Files:")
print(f"   • credit_scoring_analysis.png - Visualization plots")
print(f"   • best_credit_model.pkl - Trained model")
print(f"   • credit_model_summary.csv - Performance summary")
print("\n" + "="*70)
