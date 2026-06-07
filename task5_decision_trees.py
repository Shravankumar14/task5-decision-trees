import numpy as np
import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.tree import DecisionTreeClassifier, export_text, plot_tree
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import matplotlib.pyplot as plt


def main():
    # Load dataset
    data = load_breast_cancer()
    X = pd.DataFrame(data.data, columns=data.feature_names)
    y = pd.Series(data.target, name='target')

    print("Dataset summary")
    print("---------------")
    print(f"Samples: {X.shape[0]}")
    print(f"Features: {X.shape[1]}")
    print(f"Classes: {np.unique(y).tolist()}")
    print(f"Class distribution:\n{y.value_counts().sort_index().to_string()}\n")

    # Train/test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y
    )

    # Decision tree: unpruned
    dt_unpruned = DecisionTreeClassifier(random_state=42)
    dt_unpruned.fit(X_train, y_train)
    y_pred_train = dt_unpruned.predict(X_train)
    y_pred_test = dt_unpruned.predict(X_test)

    print("Decision Tree (unpruned)")
    print("------------------------")
    print(f"Train accuracy: {accuracy_score(y_train, y_pred_train):.4f}")
    print(f"Test accuracy:  {accuracy_score(y_test, y_pred_test):.4f}\n")

    # Decision tree: limited depth to reduce overfitting
    dt_pruned = DecisionTreeClassifier(max_depth=3, random_state=42)
    dt_pruned.fit(X_train, y_train)
    y_pred_train_pruned = dt_pruned.predict(X_train)
    y_pred_test_pruned = dt_pruned.predict(X_test)

    print("Decision Tree (max_depth=3)")
    print("----------------------------")
    print(f"Train accuracy: {accuracy_score(y_train, y_pred_train_pruned):.4f}")
    print(f"Test accuracy:  {accuracy_score(y_test, y_pred_test_pruned):.4f}\n")

    # Random forest
    rf = RandomForestClassifier(n_estimators=100, random_state=42)
    rf.fit(X_train, y_train)
    y_pred_test_rf = rf.predict(X_test)

    print("Random Forest")
    print("-------------")
    print(f"Test accuracy: {accuracy_score(y_test, y_pred_test_rf):.4f}\n")

    # Cross-validation
    scores_dt = cross_val_score(dt_pruned, X, y, cv=5, scoring='accuracy')
    scores_rf = cross_val_score(rf, X, y, cv=5, scoring='accuracy')

    print("5-fold cross-validation")
    print("-----------------------")
    print(f"Decision Tree (max_depth=3): mean={scores_dt.mean():.4f}, std={scores_dt.std():.4f}")
    print(f"Random Forest:            mean={scores_rf.mean():.4f}, std={scores_rf.std():.4f}\n")

    # Feature importances
    importances = pd.Series(rf.feature_importances_, index=X.columns)
    top_importances = importances.sort_values(ascending=False).head(10)

    print("Top 10 feature importances from Random Forest")
    print(top_importances.to_string())
    print()

    # Tree structure text
    print("Decision tree structure (max_depth=3):")
    print(export_text(dt_pruned, feature_names=list(X.columns)))

    # Plot the pruned decision tree
    plt.figure(figsize=(20, 12))
    plot_tree(
        dt_pruned,
        feature_names=X.columns,
        class_names=data.target_names,
        filled=True,
        rounded=True,
        fontsize=10,
    )
    plt.title('Decision Tree (max_depth=3)')
    plt.tight_layout()
    plt.savefig('decision_tree_plot.png', dpi=150)
    print("Saved decision_tree_plot.png")

    # Plot feature importances
    plt.figure(figsize=(10, 6))
    top_importances.sort_values().plot(kind='barh', color='tab:blue')
    plt.title('Top 10 Random Forest Feature Importances')
    plt.xlabel('Importance')
    plt.tight_layout()
    plt.savefig('feature_importances.png', dpi=150)
    print("Saved feature_importances.png")

    print("\nClassification report for random forest on test set")
    print("-----------------------------------------------")
    print(classification_report(y_test, y_pred_test_rf, target_names=data.target_names))
    print("Confusion matrix:")
    print(confusion_matrix(y_test, y_pred_test_rf))


if __name__ == '__main__':
    main()
