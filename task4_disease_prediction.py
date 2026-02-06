"""
CodeAlpha Machine Learning Internship
TASK 4: Disease Prediction from Medical Data
Objective: Predict the possibility of diseases based on patient data
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier
from sklearn.metrics import (classification_report, confusion_matrix, 
                             accuracy_score, precision_score, recall_score, 
                             f1_score, roc_auc_score, roc_curve)
import warnings
warnings.filterwarnings('ignore')

print("="*70)
print(" "*15 + "DISEASE PREDICTION MODEL")
print("="*70)

# Generate synthetic medical data (In real scenario, use UCI ML Repository datasets)
np.random.seed(42)

def generate_heart_disease_data(n_samples=1000):
    """
    Generate synthetic heart disease dataset
    In production, use actual datasets from UCI ML Repository
    Features inspired by Cleveland Heart Disease dataset
    """
    
    data = {
        'age': np.random.randint(29, 80, n_samples),
        'sex': np.random.randint(0, 2, n_samples),  # 0: female, 1: male
        'chest_pain_type': np.random.randint(0, 4, n_samples),  # 0-3: different types
        'resting_blood_pressure': np.random.randint(90, 200, n_samples),
        'cholesterol': np.random.randint(120, 400, n_samples),
        'fasting_blood_sugar': np.random.randint(0, 2, n_samples),  # >120 mg/dl
        'resting_ecg': np.random.randint(0, 3, n_samples),
        'max_heart_rate': np.random.randint(70, 210, n_samples),
        'exercise_induced_angina': np.random.randint(0, 2, n_samples),
        'st_depression': np.random.uniform(0, 6, n_samples),
        'st_slope': np.random.randint(0, 3, n_samples),
        'num_major_vessels': np.random.randint(0, 4, n_samples),
        'thalassemia': np.random.randint(0, 4, n_samples),
    }
    
    df = pd.DataFrame(data)
    
    # Create target based on logical medical rules
    risk_score = (
        (df['age'] > 55).astype(int) * 20 +
        (df['sex'] == 1).astype(int) * 15 +
        (df['chest_pain_type'] > 0).astype(int) * 25 +
        (df['resting_blood_pressure'] > 140).astype(int) * 20 +
        (df['cholesterol'] > 240).astype(int) * 15 +
        (df['fasting_blood_sugar'] == 1).astype(int) * 10 +
        (df['max_heart_rate'] < 120).astype(int) * 15 +
        (df['exercise_induced_angina'] == 1).astype(int) * 20 +
        (df['st_depression'] > 2).astype(int) * 25 +
        np.random.randint(-15, 15, n_samples)
    )
    
    # Binary: 0 = No disease, 1 = Disease
    df['heart_disease'] = (risk_score > 65).astype(int)
    
    return df

def generate_diabetes_data(n_samples=800):
    """Generate synthetic diabetes dataset (Pima Indians inspired)"""
    
    data = {
        'pregnancies': np.random.randint(0, 17, n_samples),
        'glucose': np.random.randint(40, 200, n_samples),
        'blood_pressure': np.random.randint(40, 120, n_samples),
        'skin_thickness': np.random.randint(10, 100, n_samples),
        'insulin': np.random.randint(0, 850, n_samples),
        'bmi': np.random.uniform(15, 70, n_samples),
        'diabetes_pedigree': np.random.uniform(0.05, 2.5, n_samples),
        'age': np.random.randint(21, 82, n_samples),
    }
    
    df = pd.DataFrame(data)
    
    # Create target
    risk_score = (
        (df['glucose'] > 140).astype(int) * 30 +
        (df['bmi'] > 30).astype(int) * 20 +
        (df['age'] > 45).astype(int) * 15 +
        (df['diabetes_pedigree'] > 0.5).astype(int) * 20 +
        (df['pregnancies'] > 5).astype(int) * 10 +
        np.random.randint(-10, 10, n_samples)
    )
    
    df['diabetes'] = (risk_score > 50).astype(int)
    
    return df

# Choose disease type
print("\n[1] Generating Medical Data...")
print("Disease Type: Heart Disease")

df = generate_heart_disease_data(1000)
target_column = 'heart_disease'
disease_name = "Heart Disease"

print(f"Dataset shape: {df.shape}")
print(f"\nFirst few records:\n{df.head()}")

# Exploratory Data Analysis
print("\n[2] Exploratory Data Analysis...")
print("="*70)

print(f"\nDataset Info:")
print(df.info())

print(f"\nStatistical Summary:")
print(df.describe())

print(f"\nTarget Distribution:")
print(df[target_column].value_counts())
disease_rate = df[target_column].mean()
print(f"Disease Present: {df[target_column].sum()} ({disease_rate*100:.2f}%)")
print(f"No Disease: {(1-df[target_column]).sum()} ({(1-disease_rate)*100:.2f}%)")

# Check for missing values
print(f"\nMissing Values:\n{df.isnull().sum().sum()} total missing values")

# Feature correlations
print("\n[3] Analyzing Feature Correlations...")
correlation_with_target = df.corr()[target_column].sort_values(ascending=False)
print(f"\nTop features correlated with {disease_name}:")
print(correlation_with_target.head(6))

# Prepare features and target
X = df.drop(target_column, axis=1)
y = df[target_column]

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
print("✓ Features scaled using StandardScaler")

# Model Training and Evaluation
print("\n[6] Training Multiple ML Models...")
print("="*70)

models = {
    'Logistic Regression': LogisticRegression(random_state=42, max_iter=1000),
    'Support Vector Machine': SVC(probability=True, random_state=42),
    'Decision Tree': DecisionTreeClassifier(random_state=42, max_depth=10),
    'Random Forest': RandomForestClassifier(n_estimators=100, random_state=42),
    'Gradient Boosting': GradientBoostingClassifier(n_estimators=100, random_state=42),
    'XGBoost': XGBClassifier(n_estimators=100, random_state=42, use_label_encoder=False, eval_metric='logloss')
}

results = {}

for name, model in models.items():
    print(f"\n--- {name} ---")
    
    # Train model
    model.fit(X_train_scaled, y_train)
    
    # Predictions
    y_pred = model.predict(X_test_scaled)
    y_pred_proba = model.predict_proba(X_test_scaled)[:, 1]
    
    # Calculate metrics
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred)
    recall = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    roc_auc = roc_auc_score(y_test, y_pred_proba)
    
    # Cross-validation
    cv_scores = cross_val_score(model, X_train_scaled, y_train, cv=5)
    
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

# Detailed Classification Report
print(f"\n[7] Detailed Classification Report - {best_model_name}")
print("="*70)
print(classification_report(y_test, results[best_model_name]['y_pred'],
                          target_names=['No Disease', 'Disease Present']))

# Confusion Matrix
print("\n[8] Confusion Matrix")
cm = confusion_matrix(y_test, results[best_model_name]['y_pred'])
print(cm)
print(f"\nTrue Negatives (Correctly predicted No Disease):  {cm[0][0]}")
print(f"False Positives (Incorrectly predicted Disease): {cm[0][1]}")
print(f"False Negatives (Missed Disease cases): {cm[1][0]}")
print(f"True Positives (Correctly predicted Disease):  {cm[1][1]}")

# Feature Importance
if best_model_name in ['Decision Tree', 'Random Forest', 'Gradient Boosting', 'XGBoost']:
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

# Hyperparameter Tuning for Best Model
print(f"\n[10] Hyperparameter Tuning - {best_model_name}")
print("="*70)

if best_model_name == 'Random Forest':
    param_grid = {
        'n_estimators': [100, 200],
        'max_depth': [10, 20, None],
        'min_samples_split': [2, 5]
    }
elif best_model_name == 'XGBoost':
    param_grid = {
        'n_estimators': [100, 200],
        'max_depth': [3, 5, 7],
        'learning_rate': [0.01, 0.1]
    }
elif best_model_name == 'Support Vector Machine':
    param_grid = {
        'C': [0.1, 1, 10],
        'kernel': ['rbf', 'linear']
    }
else:
    param_grid = None

if param_grid:
    print(f"Performing Grid Search with parameters: {param_grid}")
    grid_search = GridSearchCV(best_model, param_grid, cv=3, scoring='roc_auc', n_jobs=-1)
    grid_search.fit(X_train_scaled, y_train)
    
    print(f"\nBest Parameters: {grid_search.best_params_}")
    print(f"Best CV Score: {grid_search.best_score_:.4f}")
    
    # Update best model
    best_model = grid_search.best_estimator_
    y_pred_tuned = best_model.predict(X_test_scaled)
    y_pred_proba_tuned = best_model.predict_proba(X_test_scaled)[:, 1]
    
    accuracy_tuned = accuracy_score(y_test, y_pred_tuned)
    roc_auc_tuned = roc_auc_score(y_test, y_pred_proba_tuned)
    
    print(f"Tuned Model Accuracy: {accuracy_tuned:.4f}")
    print(f"Tuned Model ROC-AUC: {roc_auc_tuned:.4f}")
else:
    print("No hyperparameter tuning performed for this model type")

# Sample Predictions
print("\n[11] Sample Predictions")
print("="*70)

sample_indices = np.random.choice(len(X_test), 10, replace=False)

for idx in sample_indices:
    actual = y_test.iloc[idx]
    predicted = results[best_model_name]['model'].predict(X_test_scaled[idx:idx+1])[0]
    probability = results[best_model_name]['model'].predict_proba(X_test_scaled[idx:idx+1])[0]
    
    print(f"\nPatient {idx}:")
    print(f"  Age: {X_test.iloc[idx]['age']}")
    print(f"  Cholesterol: {X_test.iloc[idx]['cholesterol']}")
    print(f"  Max Heart Rate: {X_test.iloc[idx]['max_heart_rate']}")
    print(f"  Actual: {'Disease' if actual == 1 else 'No Disease'}")
    print(f"  Predicted: {'Disease' if predicted == 1 else 'No Disease'}")
    print(f"  Confidence: {probability[predicted]*100:.2f}%")
    print(f"  Status: {'✓ Correct' if actual == predicted else '✗ Incorrect'}")

# Visualizations
print("\n[12] Generating Visualizations...")

fig = plt.figure(figsize=(18, 12))
gs = fig.add_gridspec(3, 3, hspace=0.3, wspace=0.3)

# 1. Model Performance Comparison
ax1 = fig.add_subplot(gs[0, :2])
metrics = ['Accuracy', 'Precision', 'Recall', 'F1-Score', 'ROC-AUC']
x = np.arange(len(models))
width = 0.15

for i, metric in enumerate(metrics):
    values = [results[m][metric.lower().replace('-', '_')] for m in results.keys()]
    ax1.bar(x + i*width, values, width, label=metric, alpha=0.8)

ax1.set_xlabel('Models')
ax1.set_ylabel('Score')
ax1.set_title('Model Performance Comparison', fontweight='bold', fontsize=12)
ax1.set_xticks(x + width * 2)
ax1.set_xticklabels(results.keys(), rotation=45, ha='right')
ax1.legend(loc='lower right')
ax1.grid(True, alpha=0.3, axis='y')

# 2. Confusion Matrix
ax2 = fig.add_subplot(gs[0, 2])
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar_kws={'label': 'Count'}, ax=ax2)
ax2.set_title(f'Confusion Matrix\n{best_model_name}', fontweight='bold')
ax2.set_ylabel('Actual')
ax2.set_xlabel('Predicted')

# 3. ROC Curves
ax3 = fig.add_subplot(gs[1, :])
for name in results.keys():
    fpr, tpr, _ = roc_curve(y_test, results[name]['y_pred_proba'])
    ax3.plot(fpr, tpr, label=f"{name} (AUC = {results[name]['roc_auc']:.3f})", linewidth=2)

ax3.plot([0, 1], [0, 1], 'k--', label='Random Classifier', linewidth=2)
ax3.set_xlabel('False Positive Rate')
ax3.set_ylabel('True Positive Rate')
ax3.set_title('ROC Curves - All Models', fontweight='bold', fontsize=12)
ax3.legend(loc='lower right')
ax3.grid(True, alpha=0.3)

# 4. Feature Importance
ax4 = fig.add_subplot(gs[2, :])
if best_model_name in ['Decision Tree', 'Random Forest', 'Gradient Boosting', 'XGBoost']:
    top_features = feature_importance.head(10)
    bars = ax4.barh(top_features['Feature'], top_features['Importance'], color='coral', alpha=0.7)
    ax4.set_xlabel('Importance Score')
    ax4.set_title(f'Top 10 Feature Importance - {best_model_name}', fontweight='bold', fontsize=12)
    ax4.invert_yaxis()
    ax4.grid(True, alpha=0.3, axis='x')
else:
    # Correlation heatmap
    corr_matrix = df.corr()
    sns.heatmap(corr_matrix, annot=False, cmap='coolwarm', center=0, ax=ax4)
    ax4.set_title('Feature Correlation Heatmap', fontweight='bold', fontsize=12)

plt.savefig('/mnt/user-data/outputs/disease_prediction_analysis.png', dpi=300, bbox_inches='tight')
print("✓ Visualizations saved as 'disease_prediction_analysis.png'")
plt.close()

# Additional: Distribution plots
fig2, axes = plt.subplots(2, 3, figsize=(15, 10))
axes = axes.flatten()

numerical_features = ['age', 'cholesterol', 'max_heart_rate', 'resting_blood_pressure', 
                     'st_depression', 'num_major_vessels']

for idx, feature in enumerate(numerical_features):
    if feature in df.columns:
        for disease_status in [0, 1]:
            data = df[df[target_column] == disease_status][feature]
            axes[idx].hist(data, alpha=0.6, 
                          label='Disease' if disease_status == 1 else 'No Disease',
                          bins=20)
        axes[idx].set_xlabel(feature)
        axes[idx].set_ylabel('Frequency')
        axes[idx].set_title(f'{feature} Distribution')
        axes[idx].legend()
        axes[idx].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('/mnt/user-data/outputs/feature_distributions.png', dpi=300, bbox_inches='tight')
print("✓ Feature distributions saved as 'feature_distributions.png'")
plt.close()

# Save models and results
import pickle

model_filename = '/mnt/user-data/outputs/best_disease_model.pkl'
with open(model_filename, 'wb') as f:
    pickle.dump(best_model, f)
print(f"✓ Best model saved as 'best_disease_model.pkl'")

scaler_filename = '/mnt/user-data/outputs/feature_scaler.pkl'
with open(scaler_filename, 'wb') as f:
    pickle.dump(scaler, f)
print(f"✓ Feature scaler saved as 'feature_scaler.pkl'")

# Save results summary
summary = pd.DataFrame({
    'Metric': ['Best Model', 'Accuracy', 'Precision', 'Recall', 'F1-Score', 'ROC-AUC', 'Disease Rate'],
    'Value': [
        best_model_name,
        f"{results[best_model_name]['accuracy']:.4f}",
        f"{results[best_model_name]['precision']:.4f}",
        f"{results[best_model_name]['recall']:.4f}",
        f"{results[best_model_name]['f1_score']:.4f}",
        f"{results[best_model_name]['roc_auc']:.4f}",
        f"{disease_rate*100:.2f}%"
    ]
})

summary.to_csv('/mnt/user-data/outputs/disease_prediction_summary.csv', index=False)
print("✓ Summary saved as 'disease_prediction_summary.csv'")

comparison_df.to_csv('/mnt/user-data/outputs/model_comparison.csv', index=False)
print("✓ Model comparison saved as 'model_comparison.csv'")

print("\n" + "="*70)
print(" "*15 + "ANALYSIS COMPLETE!")
print("="*70)
print(f"\n📊 Key Findings:")
print(f"   • Disease: {disease_name}")
print(f"   • Best performing model: {best_model_name}")
print(f"   • Overall accuracy: {results[best_model_name]['accuracy']*100:.2f}%")
print(f"   • ROC-AUC score: {results[best_model_name]['roc_auc']:.4f}")
print(f"   • Precision (predicted disease accuracy): {results[best_model_name]['precision']*100:.2f}%")
print(f"   • Recall (disease detection rate): {results[best_model_name]['recall']*100:.2f}%")
print(f"\n⚕️ Clinical Insights:")
print(f"   • Model can effectively predict {disease_name} risk")
print(f"   • False Negatives (missed cases): {cm[1][0]} - Critical for healthcare!")
print(f"   • False Positives (false alarms): {cm[0][1]}")
print(f"   • High recall is crucial in medical diagnosis")
print(f"\n📁 Generated Files:")
print(f"   • disease_prediction_analysis.png - Comprehensive visualizations")
print(f"   • feature_distributions.png - Feature distribution plots")
print(f"   • best_disease_model.pkl - Trained model")
print(f"   • feature_scaler.pkl - Feature scaler for preprocessing")
print(f"   • disease_prediction_summary.csv - Performance summary")
print(f"   • model_comparison.csv - All models comparison")
print("\n💡 Usage Instructions:")
print(f"   1. Load the model and scaler")
print(f"   2. Preprocess new patient data using the scaler")
print(f"   3. Make predictions with confidence scores")
print(f"   4. Use probability thresholds based on clinical needs")
print("\n" + "="*70)
