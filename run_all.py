import os
import sys
from src.preprocess import full_pipeline
from src.train import train_all_models, save_artifacts
from src.evaluate import compare_models, get_feature_importance
import joblib

print("=" * 60)
print("🛡️  IDS - INTRUSION DETECTION SYSTEM")
print("=" * 60)

# Check if data files exist
if not os.path.exists('data/KDDTrain+.csv') or not os.path.exists('data/KDDTest+.csv'):
    print("\n❌ ERROR: Dataset files not found!")
    print("Please download NSL-KDD dataset:")
    print("   - KDDTrain+.csv")
    print("   - KDDTest+.csv")
    print("Place them in the 'data/' folder")
    sys.exit(1)

print("\n✅ Step 1: Loading and Preprocessing Data...")
X_train, X_test, y_train, y_test, encoders, scaler, feature_names = full_pipeline('data/KDDTrain+.csv', 'data/KDDTest+.csv')

print("\n✅ Step 2: Training Models...")
models = train_all_models(X_train, y_train)

print("\n✅ Step 3: Saving Models...")
save_artifacts(models, encoders, scaler, feature_names)

print("\n✅ Step 4: Evaluating Models...")
comparison_df = compare_models(models, X_test, y_test)
get_feature_importance(models['Random Forest'], feature_names)

print("\n" + "=" * 60)
print("✨ TRAINING COMPLETE!")
print("=" * 60)
print("\nModel Performance Summary:")
print(comparison_df.to_string(index=False))
print("\n📊 Next: Launch dashboard with:")
print("   streamlit run app.py")
print("=" * 60)