# ML_Assignment_Iris_MNIST_spaCy.py
# Combined notebook-style Python script implementing:
# - Part 2 Task 1: Iris (Scikit-learn) Decision Tree
# - Part 2 Task 2: MNIST CNN (TensorFlow)
# - Part 2 Task 3: spaCy NER + Rule-based sentiment on sample Amazon reviews
# The script is formatted like a Jupyter notebook (use in VS Code or Jupyter). Each section
# has explanation comments. Run cells sequentially.

# %%
"""Part 2 - Task 1: Classical ML with Scikit-learn (Iris)
Preprocess, handle missing values, encode labels, train DecisionTreeClassifier, evaluate.
"""
import numpy as np
import pandas as pd
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, classification_report
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import LabelEncoder

# Load dataset
iris = load_iris(as_frame=True)
X = iris.data.copy()
y = iris.target.copy()

# Introduce a tiny chance of missing values (for demonstration) - in real task the dataset has none
rng = np.random.default_rng(42)
mask = rng.random(X.shape) < 0.01
X_masked = X.mask(mask)

# Handle missing values with mean imputation
imputer = SimpleImputer(strategy='mean')
X_imputed = pd.DataFrame(imputer.fit_transform(X_masked), columns=X.columns)

# Labels: already numeric, but show encoding pipeline in case labels were strings
le = LabelEncoder()
y_encoded = le.fit_transform(iris.target_names[y])  # transform to string names then encode back

# Train/test split
X_train, X_test, y_train, y_test = train_test_split(X_imputed, y_encoded, test_size=0.2, random_state=42, stratify=y_encoded)

# Train Decision Tree
clf = DecisionTreeClassifier(max_depth=4, random_state=42)
clf.fit(X_train, y_train)

# Predict & evaluate
y_pred = clf.predict(X_test)
acc = accuracy_score(y_test, y_pred)
prec = precision_score(y_test, y_pred, average='macro', zero_division=0)
rec = recall_score(y_test, y_pred, average='macro', zero_division=0)

print('Iris Decision Tree results:')
print(f'Accuracy: {acc:.4f}')
print(f'Precision (macro): {prec:.4f}')
print(f'Recall (macro): {rec:.4f}')
print('\nClassification report:\n', classification_report(y_test, y_pred, target_names=le.classes_))

# %%
"""Part 2 - Task 2: MNIST CNN with TensorFlow
Build a CNN, train to >95% test accuracy, visualize predictions on 5 samples.
"""
import tensorflow as tf
from tensorflow.keras import layers, models
import matplotlib.pyplot as plt

# Load MNIST from Keras datasets
(mnist_x_train, mnist_y_train), (mnist_x_test, mnist_y_test) = tf.keras.datasets.mnist.load_data()

# Preprocess: normalize and add channel dim
x_train = mnist_x_train.astype('float32') / 255.0
x_test = mnist_x_test.astype('float32') / 255.0
x_train = x_train[..., None]
x_test = x_test[..., None]

# Build model
def create_mnist_cnn():
    model = models.Sequential([
        layers.Conv2D(32, (3, 3), activation='relu', input_shape=(28, 28, 1)),
        layers.MaxPooling2D((2, 2)),
        layers.Conv2D(64, (3, 3), activation='relu'),
        layers.MaxPooling2D((2, 2)),
        layers.Flatten(),
        layers.Dropout(0.5),
        layers.Dense(128, activation='relu'),
        layers.Dense(10, activation='softmax')
    ])
    return model

model = create_mnist_cnn()
model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])

# Train the model - epochs tuned to reach >95% (typically around 5-10 epochs)
history = model.fit(x_train, mnist_y_train, epochs=8, batch_size=128, validation_split=0.1)

# Evaluate
test_loss, test_acc = model.evaluate(x_test, mnist_y_test, verbose=0)
print(f'MNIST test accuracy: {test_acc:.4f}')

# Visualize predictions on 5 random test images
rng = np.random.default_rng(123)
indices = rng.choice(len(x_test), size=5, replace=False)
sample_images = x_test[indices]
sample_labels = mnist_y_test[indices]
preds = model.predict(sample_images)
pred_classes = preds.argmax(axis=1)

fig, axes = plt.subplots(1, 5, figsize=(12, 3))
for i, ax in enumerate(axes):
    ax.imshow(sample_images[i].squeeze(), cmap='gray')
    ax.set_title(f'True: {sample_labels[i]}\nPred: {pred_classes[i]}')
    ax.axis('off')
plt.tight_layout()
plt.show()

# %%
"""Part 2 - Task 3: spaCy NER + Rule-based sentiment on Amazon reviews
Using spaCy for tokenization/NER + a simple Matcher to extract product names/brands.
"""
import spacy
from spacy.matcher import Matcher

# Load small English model
try:
    nlp = spacy.load('en_core_web_sm')
except Exception:
    # If model missing, attempt to download (in notebook environment this might fail if offline)
    import subprocess
    subprocess.run(['python', '-m', 'spacy', 'download', 'en_core_web_sm'], check=False)
    nlp = spacy.load('en_core_web_sm')

# Sample Amazon-like reviews (short list for demo)
reviews = [
    "I bought the Acme Turbo Blender last week. The power is great and it crushed ice in seconds. Highly recommend!",
    "The FooTech X200 headphones stopped working after two days. Terrible quality and poor customer service.",
    "Love the Zenix Coffee Maker — makes perfect espresso. The Zenix brand really nailed it.",
    "Not happy with the battery life on the SkyPhone 5. Battery dies fast and the screen scratches easily.",
]

# Build a simple matcher to find product names/brands heuristically:
matcher = Matcher(nlp.vocab)
# Pattern: Proper Noun(s) possibly followed by model tokens (e.g., FooTech X200, SkyPhone 5)
pattern = [
    {"POS": "PROPN", "OP": "+"},
    {"IS_ASCII": True, "IS_PUNCT": False, "OP": "?"},
    {"IS_ALPHA": False, "OP": "?"}  # allow alphanumeric model tokens
]
matcher.add('PRODUCT_BRAND', [pattern])

positive_words = set(["love", "great", "perfect", "recommend", "excellent", "highly"])
negative_words = set(["terrible", "stopped", "not", "poor", "bad", "hate", "dies"])

results = []
for text in reviews:
    doc = nlp(text)
    matches = matcher(doc)
    entities = []
    for match_id, start, end in matches:
        span = doc[start:end]
        entities.append(span.text)
    # Also include spaCy's built-in ents (may catch ORG/PRODUCT sometimes)
    entities += [ent.text for ent in doc.ents if ent.label_ in ("ORG", "PRODUCT", "PERSON")] 

    # Simple rule-based sentiment: count positive vs negative tokens
    tokens = [tok.lemma_.lower() for tok in doc if not tok.is_stop and tok.is_alpha]
    pos_count = sum(1 for t in tokens if t in positive_words)
    neg_count = sum(1 for t in tokens if t in negative_words)
    sentiment = 'neutral'
    if pos_count > neg_count:
        sentiment = 'positive'
    elif neg_count > pos_count:
        sentiment = 'negative'

    results.append({'text': text, 'entities': list(set(entities)), 'sentiment': sentiment})

# Print results
for r in results:
    print('\nReview: ', r['text'])
    print('Extracted entities (heuristic):', r['entities'])
    print('Sentiment (rule-based):', r['sentiment'])

# %%
"""End of deliverables. The code above is a linear script suitable for a Jupyter notebook.
Notes & reproducibility:
- The MNIST training uses CPU/GPU depending on your environment; on CPU it may take longer.
- spaCy's matcher is heuristic — real-world NER for brands/products benefits from fine-tuned models or gazetteers.
"""
