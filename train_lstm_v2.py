import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, precision_score, recall_score, f1_score

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Input, LSTM, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping


# ==========================================
# 1. LOAD DATA
# ==========================================

X = np.load("X.npy")
Y = np.load("Y.npy")

print("X Shape:", X.shape)
print("Y Shape:", Y.shape)

print("\nTotal Sequences:", len(Y))
print("Legitimate:", np.sum(Y == 0))
print("Fraud:", np.sum(Y == 1))


# ==========================================
# 2. CHECK DATA
# ==========================================

print("\nNaN Values:", np.isnan(X).sum())
print("Infinite Values:", np.isinf(X).sum())


# ==========================================
# 3. TRAIN / TEST SPLIT
# ==========================================

X_train, X_test, Y_train, Y_test = train_test_split(
    X,
    Y,
    test_size=0.20,
    random_state=42,
    stratify=Y
)

print("\nTraining Samples:", len(Y_train))
print("Testing Samples:", len(Y_test))

print("Training Legitimate:", np.sum(Y_train == 0))
print("Training Fraud:", np.sum(Y_train == 1))

print("Testing Legitimate:", np.sum(Y_test == 0))
print("Testing Fraud:", np.sum(Y_test == 1))


# ==========================================
# 4. CLASS WEIGHTS
# ==========================================

classes = np.unique(Y_train)

weights = compute_class_weight(
    class_weight="balanced",
    classes=classes,
    y=Y_train
)

class_weights = dict(zip(classes, weights))

# Limit fraud weight to avoid too many false alarms
class_weights[0] = 0.55
class_weights[1] = 5.0

print("\nClass Weights:", class_weights)


# ==========================================
# 5. BUILD LSTM MODEL
# ==========================================

model = Sequential()

model.add(Input(shape=(5, 4)))

model.add(
    LSTM(
        32,
        return_sequences=False
    )
)

model.add(Dropout(0.30))

model.add(Dense(16, activation="relu"))

model.add(Dropout(0.20))

model.add(Dense(1, activation="sigmoid"))


# ==========================================
# 6. COMPILE
# ==========================================

model.compile(
    optimizer="adam",
    loss="binary_crossentropy",
    metrics=["accuracy"]
)


# ==========================================
# 7. TRAIN
# ==========================================

print("\n======================================")
print("       STARTING LSTM TRAINING")
print("======================================")

early_stop = EarlyStopping(
    monitor="val_loss",
    patience=5,
    restore_best_weights=True
)

history = model.fit(
    X_train,
    Y_train,
    epochs=30,
    batch_size=32,
    validation_split=0.20,
    class_weight=class_weights,
    callbacks=[early_stop],
    verbose=1
)


# ==========================================
# 8. PREDICTION
# ==========================================

probabilities = model.predict(
    X_test,
    verbose=0
).ravel()


# ==========================================
# 9. FIND BEST THRESHOLD
# ==========================================

print("\n======================================")
print("        THRESHOLD ANALYSIS")
print("======================================")

best_threshold = 0.5
best_f1 = 0

for threshold in np.arange(0.10, 0.51, 0.05):

    predictions = (
        probabilities >= threshold
    ).astype(int)

    precision = precision_score(
        Y_test,
        predictions,
        zero_division=0
    )

    recall = recall_score(
        Y_test,
        predictions,
        zero_division=0
    )

    f1 = f1_score(
        Y_test,
        predictions,
        zero_division=0
    )

    print(
        f"Threshold: {threshold:.2f} | "
        f"Precision: {precision*100:.2f}% | "
        f"Recall: {recall*100:.2f}% | "
        f"F1: {f1*100:.2f}%"
    )

    if f1 > best_f1:
        best_f1 = f1
        best_threshold = threshold


print("\nBest Threshold:", round(best_threshold, 2))


# ==========================================
# 10. FINAL PREDICTION
# ==========================================

final_predictions = (
    probabilities >= best_threshold
).astype(int)


# ==========================================
# 11. PERFORMANCE
# ==========================================

accuracy = accuracy_score(
    Y_test,
    final_predictions
)

precision = precision_score(
    Y_test,
    final_predictions,
    zero_division=0
)

recall = recall_score(
    Y_test,
    final_predictions,
    zero_division=0
)

f1 = f1_score(
    Y_test,
    final_predictions,
    zero_division=0
)

cm = confusion_matrix(
    Y_test,
    final_predictions
)


print("\n======================================")
print("       FINAL MODEL PERFORMANCE")
print("======================================")

print(f"Accuracy  : {accuracy*100:.2f}%")
print(f"Precision : {precision*100:.2f}%")
print(f"Recall    : {recall*100:.2f}%")
print(f"F1 Score  : {f1*100:.2f}%")

print("\nConfusion Matrix:")
print(cm)

print("\nClassification Report:")
print(
    classification_report(
        Y_test,
        final_predictions,
        target_names=["Legitimate", "Fraud"],
        zero_division=0
    )
)

print("\nPredicted Legitimate:",
      np.sum(final_predictions == 0))

print("Predicted Fraud:",
      np.sum(final_predictions == 1))

print("\nActual Legitimate:",
      np.sum(Y_test == 0))

print("Actual Fraud:",
      np.sum(Y_test == 1))


# ==========================================
# 12. SAVE MODEL
# ==========================================

model.save("sequence_lstm_v2.keras")

# Save threshold for Flask
with open("threshold.txt", "w") as f:
    f.write(str(best_threshold))

print("\n======================================")
print("Model Saved Successfully")
print("Threshold Saved Successfully")
print("======================================")