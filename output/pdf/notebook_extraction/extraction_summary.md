# Notebook extraction summary

Code cells: 12
Stdout outputs: 16
Embedded PNG outputs: 4


## Code cell 1

```python
pip install tensorflow
```

### stdout 1.1

```text
Collecting tensorflow
  Downloading tensorflow-2.20.0-cp312-cp312-manylinux_2_17_x86_64.manylinux2014_x86_64.whl.metadata (4.5 kB)
Requirement already satisfied: absl-py>=1.0.0 in /usr/local/lib/python3.12/dist-packages (from tensorflow) (1.4.0)
Collecting astunparse>=1.6.0 (from tensorflow)
  Downloading astunparse-1.6.3-py2.py3-none-any.whl.metadata (4.4 kB)
Collecting flatbuffers>=24.3.25 (from tensorflow)
  Downloading flatbuffers-25.9.23-py2.py3-none-any.whl.metadata (875 bytes)
Requirement already satisfied: gast!=0.5.0,!=0.5.1,!=0.5.2,>=0.2.1 in /usr/local/lib/python3.12/dist-packages (from tensorflow) (0.6.0)
Collecting google_pasta>=0.1.1 (from tensorflow)
  Downloading google_pasta-0.2.0-py3-none-any.whl.metadata (814 bytes)
Collecting libclang>=13.0.0 (from tensorflow)
  Downloading libclang-18.1.1-py2.py3-none-manylinux2010_x86_64.whl.metadata (5.2 kB)
Requirement already satisfied: opt_einsum>=2.3.2 in /usr/local/lib/python3.12/dist-packages (from tensorflow) (3.4.0)
Requirement already satisfied: packaging in /usr/local/lib/python3.12/dist-packages (from tensorflow) (25.0)
Requirement already satisfied: protobuf>=5.28.0 in /usr/local/lib/python3.12/dist-packages (from tensorflow) (6.32.1)
Requirement already satisfied: requests<3,>=2.21.0 in /usr/local/lib/python3.12/dist-packages (from tensorflow) (2.32.4)
Requirement already satisfied: setuptools in /usr/local/lib/python3.12/dist-packages (from tensorflow) (75.2.0)
Requirement already satisfied: six>=1.12.0 in /usr/local/lib/python3.12/dist-packages (from tensorflow) (1.17.0)
Requirement already satisfied: termcolor>=1.1.0 in /usr/local/lib/python3.12/dist-packages (from tensorflow) (3.1.0)
Requirement already satisfied: typing_extensions>=3.6.6 in /usr/local/lib/python3.12/dist-packages (from tensorflow) (4.15.0)
Requirement already satisfied: wrapt>=1.11.0 in /usr/local/lib/python3.12/dist-packages (from tensorflow) (1.17.3)
Requirement already satisfied: grpcio<2.0,>=1.24.3 in /usr/local/lib/python3.12/dist-packages (from tensorflow) (1.75.1)
Collecting tensorboard~=2.20.0 (from tensorflow)
  Downloading tensorboard-2.20.0-py3-none-any.whl.metadata (1.8 kB)
Requirement already satisfied: keras>=3.10.0 in /usr/local/lib/python3.12/dist-packages (from tensorflow) (3.10.0)
Requirement already satisfied: numpy>=1.26.0 in /usr/local/lib/python3.12/dist-packages (from tensorflow) (2.0.2)
Requirement already satisfied: h5py>=3.11.0 in /usr/local/lib/python3.12/dist-packages (from tensorflow) (3.14.0)
Requirement already satisfied: ml_dtypes<1.0.0,>=0.5.1 in /usr/local/lib/python3.12/dist-packages (from tensorflow) (0.5.3)
Collecting wheel<1.0,>=0.23.0 (from astunparse>=1.6.0->tensorflow)
  Downloading wheel-0.45.1-py3-none-any.whl.metadata (2.3 kB)
Requirement already satisfied: rich in /usr/local/lib/python3.12/dist-packages (from keras>=3.10.0->tensorflow) (14.1.0)
Requirement already satisfied: namex in /usr/local/lib/python3.12/dist-packages (from keras>=3.10.0->tensorflow) (0.1.0)
Requirement already satisfied: optree in /usr/local/lib/python3.12/dist-packages (from keras>=3.10.0->tensorflow) (0.17.0)
Requirement already satisfied: charset_normalizer<4,>=2 in /usr/local/lib/python3.12/dist-packages (from requests<3,>=2.21.0->tensorflow) (3.4.3)
Requirement already satisfied: idna<4,>=2.5 in /usr/local/lib/python3.12/dist-packages (from requests<3,>=2.21.0->tensorflow) (3.10)
Requirement already satisfied: urllib3<3,>=1.21.1 in /usr/local/lib/python3.12/dist-packages (from requests<3,>=2.21.0->tensorflow) (2.5.0)
Requirement already satisfied: certifi>=2017.4.17 in /usr/local/lib/python3.12/dist-packages (from requests<3,>=2.21.0->tensorflow) (2025.10.5)
Requirement already satisfied: markdown>=2.6.8 in /usr/lib/python3/dist-packages (from tensorboard~=2.20.0->tensorflow) (3.3.6)
Requirement already satisfied: pillow in /usr/local/lib/python3.12/dist-packages (from tensorboard~=2.20.0->tensorflow) (11.3.0)
Collecting tensorboard-data-server<0.8.0,>=0.7.0 (from tensorboard~=2.20.0->tensorflow)
  Downloading tensorboard_data_server-0.7.2-py3-none-manylinux_2_31_x86_64.whl.metadata (1.1 kB)
Collecting werkzeug>=1.0.1 (from tensorboard~=2.20.0->tensorflow)
  Downloading werkzeug-3.1.3-py3-none-any.whl.metadata (3.7 kB)
Requirement already satisfied: MarkupSafe>=2.1.1 in /usr/local/lib/python3.12/dist-packages (from werkzeug>=1.0.1->tensorboard~=2.20.0->tensorflow) (3.0.3)
Requirement already satisfied: markdown-it-py>=2.2.0 in /usr/local/lib/python3.12/dist-packages (from rich->keras>=3.10.0->tensorflow) (4.0.0)
Requirement already satisfied: pygments<3.0.0,>=2.13.0 in /usr/local/lib/python3.12/dist-packages (from rich->keras>=3.10.0->tensorflow) (2.19.2)
Requirement already satisfied: mdurl~=0.1 in /usr/local/lib/python3.12/dist-packages (from markdown-it-py>=2.2.0->rich->keras>=3.10.0->tensorflow) (0.1.2)
Downloading tensorflow-2.20.0-cp312-cp312-manylinux_2_17_x86_64.manylinux2014_x86_64.whl (620.7 MB)
[2K   [90m━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━[0m [32m620.7/620.7 MB[0m [31m844.7 kB/s[0m eta [36m0:00:00[0m
[?25hDownloading astunparse-1.6.3-py2.py3-none-any.whl (12 kB)
Downloading flatbuffers-25.9.23-py2.py3-none-any.whl (30 kB)
Downloading google_pasta-0.2.0-py3-none-any.whl (57 kB)
[2K   [90m━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━[0m [32m57.5/57.5 kB[0m [31m5.7 MB/s[0m eta [36m0:00:00[0m
[?25hDownloading libclang-18.1.1-py2.py3-none-manylinux2010_x86_64.whl (24.5 MB)
[2K   [90m━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━[0m [32m24.5/24.5 MB[0m [31m85.7 MB/s[0m eta [36m0:00:00[0m
[?25hDownloading tensorboard-2.20.0-py3-none-any.whl (5.5 MB)
[2K   [90m━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━[0m [32m5.5/5.5 MB[0m [31m105.0 MB/s[0m eta [36m0:00:00[0m
[?25hDownloading tensorboard_data_server-0.7.2-py3-none-manylinux_2_31_x86_64.whl (6.6 MB)
[2K   [90m━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━[0m [32m6.6/6.6 MB[0m [31m119.0 MB/s[0m eta [36m0:00:00[0m
[?25hDownloading werkzeug-3.1.3-py3-none-any.whl (224 kB)
[2K   [90m━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━[0m [32m224.5/224.5 kB[0m [31m19.3 MB/s[0m eta [36m0:00:00[0m
[?25hDownloading wheel-0.45.1-py3-none-any.whl (72 kB)
[2K   [90m━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━[0m [32m72.5/72.5 kB[0m [31m6.7 MB/s[0m eta [36m0:00:00[0m
[?25hInstalling collected packages: libclang, flatbuffers, wheel, werkzeug, tensorboard-data-server, google_pasta, tensorboard, astunparse, tensorflow
Successfully installed astunparse-1.6.3 flatbuffers-25.9.23 google_pasta-0.2.0 libclang-18.1.1 tensorboard-2.20.0 tensorboard-data-server-0.7.2 tensorflow-2.20.0 werkzeug-3.1.3 wheel-0.45.1

```


## Code cell 2

```python
# Install the Kaggle library
!pip install kaggle

# Upload the kaggle.json file
from google.colab import files
files.upload()

# Create a directory for the Kaggle API key
!mkdir -p ~/.kaggle

# Move the API key to the correct directory
!mv kaggle.json ~/.kaggle/

# Set the correct permissions for the file
!chmod 600 ~/.kaggle/kaggle.json

# Download the dataset
!kaggle datasets download -d adhil148912/ciciomt-processed-dataset

# Unzip the downloaded file
!unzip ciciomt-processed-dataset.zip

import pandas as pd

df = pd.read_parquet('training_preprocessed.parquet')
df.head()
```

### stdout 2.1

```text
Requirement already satisfied: kaggle in /usr/local/lib/python3.12/dist-packages (1.7.4.5)
Requirement already satisfied: bleach in /usr/local/lib/python3.12/dist-packages (from kaggle) (6.2.0)
Requirement already satisfied: certifi>=14.05.14 in /usr/local/lib/python3.12/dist-packages (from kaggle) (2025.10.5)
Requirement already satisfied: charset-normalizer in /usr/local/lib/python3.12/dist-packages (from kaggle) (3.4.3)
Requirement already satisfied: idna in /usr/local/lib/python3.12/dist-packages (from kaggle) (3.10)
Requirement already satisfied: protobuf in /usr/local/lib/python3.12/dist-packages (from kaggle) (6.32.1)
Requirement already satisfied: python-dateutil>=2.5.3 in /usr/local/lib/python3.12/dist-packages (from kaggle) (2.9.0.post0)
Requirement already satisfied: python-slugify in /usr/local/lib/python3.12/dist-packages (from kaggle) (8.0.4)
Requirement already satisfied: requests in /usr/local/lib/python3.12/dist-packages (from kaggle) (2.32.4)
Requirement already satisfied: setuptools>=21.0.0 in /usr/local/lib/python3.12/dist-packages (from kaggle) (75.2.0)
Requirement already satisfied: six>=1.10 in /usr/local/lib/python3.12/dist-packages (from kaggle) (1.17.0)
Requirement already satisfied: text-unidecode in /usr/local/lib/python3.12/dist-packages (from kaggle) (1.3)
Requirement already satisfied: tqdm in /usr/local/lib/python3.12/dist-packages (from kaggle) (4.67.1)
Requirement already satisfied: urllib3>=1.15.1 in /usr/local/lib/python3.12/dist-packages (from kaggle) (2.5.0)
Requirement already satisfied: webencodings in /usr/local/lib/python3.12/dist-packages (from kaggle) (0.5.1)

```

### stdout 2.3

```text
Saving kaggle.json to kaggle.json
Dataset URL: https://www.kaggle.com/datasets/adhil148912/ciciomt-processed-dataset
License(s): CC0-1.0
Downloading ciciomt-processed-dataset.zip to /content
 96% 278M/291M [00:00<00:00, 1.43GB/s]
100% 291M/291M [00:00<00:00, 1.44GB/s]
Archive:  ciciomt-processed-dataset.zip
  inflating: testing_preprocessed.parquet  
  inflating: testing_preprocessed_csv.csv  
  inflating: training_preprocessed.parquet  
  inflating: training_preprocessed_csv.csv  

```


## Code cell 3

```python
import pandas as pd
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv1D, MaxPooling1D, LSTM, Dense, Reshape, Dropout, Bidirectional
from sklearn.preprocessing import MinMaxScaler, LabelEncoder
import os
import warnings

# --- Main Configuration ---
TRAIN_DATASET_FILE = 'training_preprocessed.parquet'
TEST_DATASET_FILE = 'testing_preprocessed.parquet'
SAVED_MODEL_PATH = 'federated_crnn_model.keras'

warnings.filterwarnings('ignore')
tf.get_logger().setLevel('ERROR')

# --- Federated Learning Parameters ---
NUM_CLIENTS = 5
COMMUNICATION_ROUNDS = 10  # CHANGED: Increased from 3 to 10
CLIENT_EPOCHS = 1
BATCH_SIZE = 32

# --- CRNN Model Parameters ---
LEARNING_RATE = 0.001
NUM_FILTERS = 32
KERNEL_SIZE = 3
POOLING_SIZE = 2
LSTM_UNITS = 32

def load_and_preprocess_ciciomt2024():
    """Loads and preprocesses the dataset."""
    print("--- Starting Data Loading and Preprocessing ---")
    if not os.path.exists(TRAIN_DATASET_FILE) or not os.path.exists(TEST_DATASET_FILE):
        print("[ERROR] Dataset file(s) not found. Please upload them.")
        exit()

    train_df = pd.read_parquet(TRAIN_DATASET_FILE).sample(frac=0.1, random_state=42)
    test_df = pd.read_parquet(TEST_DATASET_FILE).sample(frac=0.1, random_state=42)

    for df in [train_df, test_df]:
        df.replace([np.inf, -np.inf], np.nan, inplace=True)
        df.dropna(inplace=True)

    X_train_raw = train_df.drop('label', axis=1)
    y_train_raw = train_df['label']
    X_test_raw = test_df.drop('label', axis=1)
    y_test_raw = test_df['label']

    scaler = MinMaxScaler()
    X_train = scaler.fit_transform(X_train_raw)
    X_test = scaler.transform(X_test_raw)

    le = LabelEncoder()
    y_train = le.fit_transform(y_train_raw)
    y_test = le.transform(y_test_raw)

    print("--- Data Preprocessing Complete ---\n")
    return X_train, X_test, y_train, y_test

def create_crnn_model(input_shape, num_classes):
    """Creates and compiles the CRNN model."""
    model = Sequential([
        Reshape((input_shape, 1), input_shape=(input_shape,)),
        Conv1D(filters=NUM_FILTERS, kernel_size=KERNEL_SIZE, activation='relu'),
        MaxPooling1D(pool_size=POOLING_SIZE),
        Dropout(0.3),
        Bidirectional(LSTM(LSTM_UNITS)),
        Dropout(0.3),
        Dense(128, activation='relu', name='feature_layer'),
        Dense(num_classes, activation='softmax')
    ])
    model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=LEARNING_RATE),
                  loss='sparse_categorical_crossentropy',
                  metrics=['accuracy'])
    return model

def client_update(model, X_batch, y_batch, epochs):
    """Simulates a single client's training process."""
    model.fit(X_batch, y_batch, epochs=epochs, batch_size=BATCH_SIZE, verbose=0)
    return model.get_weights()

def federated_averaging(weights_list):
    """Averages the weights from all clients."""
    avg_weights = [np.zeros_like(w) for w in weights_list[0]]
    for client_weights in weights_list:
        for i, w in enumerate(client_weights):
            avg_weights[i] += w
    for i in range(len(avg_weights)):
        avg_weights[i] /= len(weights_list)
    return avg_weights

def main():
    """Main function to train and save the CRNN model."""
    X_train, X_test, y_train, y_test = load_and_preprocess_ciciomt2024()
    num_features = X_train.shape[1]
    num_classes = len(np.unique(y_train))

    print("--- STEP 1: Starting CRNN Training with Federated Learning ---\n")
    global_crnn_model = create_crnn_model(num_features, num_classes)
    client_data = np.array_split(X_train, NUM_CLIENTS)
    client_labels = np.array_split(y_train, NUM_CLIENTS)

    for round_num in range(COMMUNICATION_ROUNDS):
        local_weights_list = []
        global_weights = global_crnn_model.get_weights()
        for i in range(NUM_CLIENTS):
            client_model = create_crnn_model(num_features, num_classes)
            client_model.set_weights(global_weights)
            local_weights = client_update(client_model, client_data[i], client_labels[i], CLIENT_EPOCHS)
            local_weights_list.append(local_weights)

        new_global_weights = federated_averaging(local_weights_list)
        global_crnn_model.set_weights(new_global_weights)
        loss, accuracy = global_crnn_model.evaluate(X_test, y_test, verbose=0)
        print(f"Round {round_num + 1}/{COMMUNICATION_ROUNDS} | Test Accuracy: {accuracy:.4f}")

    print("\n--- Federated Training Complete ---\n")

    # Save the final trained model to a file
    print(f"--> Saving trained model to {SAVED_MODEL_PATH}...")
    global_crnn_model.save(SAVED_MODEL_PATH)
    print("--> Model saved successfully.")
    print("--- Script 1 Finished ---\n")


if __name__ == "__main__":
    main()
```

### stdout 3.1

```text
--- Starting Data Loading and Preprocessing ---
--- Data Preprocessing Complete ---

--- STEP 1: Starting CRNN Training with Federated Learning ---

Round 1/10 | Test Accuracy: 0.7275
Round 2/10 | Test Accuracy: 0.7428
Round 3/10 | Test Accuracy: 0.7516
Round 4/10 | Test Accuracy: 0.7598
Round 5/10 | Test Accuracy: 0.7605
Round 6/10 | Test Accuracy: 0.7587
Round 7/10 | Test Accuracy: 0.7617
Round 8/10 | Test Accuracy: 0.7641
Round 9/10 | Test Accuracy: 0.7671
Round 10/10 | Test Accuracy: 0.7707

--- Federated Training Complete ---

--> Saving trained model to federated_crnn_model.keras...
--> Model saved successfully.
--- Script 1 Finished ---


```


## Code cell 4

```python
import pandas as pd
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Model, Sequential
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score
from sklearn.preprocessing import MinMaxScaler, LabelEncoder
import os
import warnings

# --- Main Configuration ---
TRAIN_DATASET_FILE = 'training_preprocessed.parquet'
TEST_DATASET_FILE = 'testing_preprocessed.parquet'
SAVED_MODEL_PATH = 'federated_crnn_model.keras'

warnings.filterwarnings('ignore')
tf.get_logger().setLevel('ERROR')

# --- Random Forest Parameters ---
N_ESTIMATORS = 50
MAX_DEPTH = 10

def load_and_preprocess_ciciomt2024():
    """Loads and preprocesses the dataset."""
    print("--- Starting Data Loading and Preprocessing ---\n")
    if not os.path.exists(TRAIN_DATASET_FILE) or not os.path.exists(TEST_DATASET_FILE):
        print("[ERROR] Dataset file(s) not found. Please upload them.")
        exit()

    train_df = pd.read_parquet(TRAIN_DATASET_FILE).sample(frac=0.1, random_state=42)
    test_df = pd.read_parquet(TEST_DATASET_FILE).sample(frac=0.1, random_state=42)

    for df in [train_df, test_df]:
        df.replace([np.inf, -np.inf], np.nan, inplace=True)
        df.dropna(inplace=True)

    X_train_raw = train_df.drop('label', axis=1)
    y_train_raw = train_df['label']
    X_test_raw = test_df.drop('label', axis=1)
    y_test_raw = test_df['label']

    scaler = MinMaxScaler()
    X_train = scaler.fit_transform(X_train_raw)
    X_test = scaler.transform(X_test_raw)

    le = LabelEncoder()
    y_train = le.fit_transform(y_train_raw)
    y_test = le.transform(y_test_raw)

    print("--- Data Preprocessing Complete ---\\n")
    return X_train, X_test, y_train, y_test

def main():
    """Loads a trained model and uses it to build the hybrid model."""
    if not os.path.exists(SAVED_MODEL_PATH):
        print(f"[ERROR] Saved model '{SAVED_MODEL_PATH}' not found.")
        print("--> Please run the first script to train and save the model.")
        exit()

    X_train, X_test, y_train, y_test = load_and_preprocess_ciciomt2024()

    print("--- STEP 2: Creating and Evaluating the Hybrid Model ---\n")

    # 2a. Load the pre-trained CRNN model
    print(f"--> Loading pre-trained model from {SAVED_MODEL_PATH}...")
    trained_crnn_model = tf.keras.models.load_model(SAVED_MODEL_PATH)

    # 2b. Rebuild the feature extractor from the loaded layers
    print("--> Rebuilding feature extractor from loaded model layers...")
    feature_layer_index = -1
    for i, layer in enumerate(trained_crnn_model.layers):
        if layer.name == 'feature_layer':
            feature_layer_index = i
            break

    if feature_layer_index == -1:
        print("[ERROR] Could not find 'feature_layer' in the loaded model.")
        exit()

    feature_extractor = Sequential(trained_crnn_model.layers[:feature_layer_index + 1])

    # 2d. Extract features from our data
    print("--> Extracting features from training and testing data...")
    X_train_features = feature_extractor.predict(X_train)
    X_test_features = feature_extractor.predict(X_test)
    print(f"    Shape of new training features: {X_train_features.shape}")

    # 2e. Train Random Forest on the new, powerful features
    print("--> Training Hybrid Random Forest on extracted features...")
    rf_hybrid_model = RandomForestClassifier(
        n_estimators=N_ESTIMATORS,
        max_depth=MAX_DEPTH,
        random_state=42,
        n_jobs=-1
    )
    rf_hybrid_model.fit(X_train_features, y_train)

    # 2f. Evaluate the final Hybrid Model
    print("\n--- Final Hybrid Model Evaluation ---\n")
    y_pred_rf_hybrid = rf_hybrid_model.predict(X_test_features)
    print(classification_report(y_test, y_pred_rf_hybrid, zero_division=0))
    print(f"** Hybrid Random Forest Accuracy: {accuracy_score(y_test, y_pred_rf_hybrid):.4f} **")
    print("--- Script 2 Finished ---\n")


if __name__ == "__main__":
    main()
```

### stdout 4.1

```text
--- Starting Data Loading and Preprocessing ---

--- Data Preprocessing Complete ---\n
--- STEP 2: Creating and Evaluating the Hybrid Model ---

--> Loading pre-trained model from federated_crnn_model.keras...
--> Rebuilding feature extractor from loaded model layers...
--> Extracting features from training and testing data...
[1m22378/22378[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m39s[0m 2ms/step
[1m5045/5045[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m9s[0m 2ms/step
    Shape of new training features: (716083, 128)
--> Training Hybrid Random Forest on extracted features...

--- Final Hybrid Model Evaluation ---

              precision    recall  f1-score   support

           0       0.25      0.48      0.33       164
           1       0.84      0.99      0.91    111827
           2       0.93      0.51      0.66     42701
           3       0.97      0.32      0.48       189
           4       0.90      0.94      0.92      3835
           5       1.00      0.92      0.96      2702

    accuracy                           0.86    161418
   macro avg       0.81      0.69      0.71    161418
weighted avg       0.87      0.86      0.84    161418

** Hybrid Random Forest Accuracy: 0.8558 **
--- Script 2 Finished ---


```


## Code cell 5

```python
import pandas as pd
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv1D, MaxPooling1D, LSTM, Dense, Reshape, Dropout, Bidirectional
from sklearn.preprocessing import MinMaxScaler, LabelEncoder
import os
import warnings

# --- Main Configuration ---
TRAIN_DATASET_FILE = 'training_preprocessed.parquet'
TEST_DATASET_FILE = 'testing_preprocessed.parquet'
SAVED_MODEL_PATH = 'federated_crnn_model.keras'

warnings.filterwarnings('ignore')
tf.get_logger().setLevel('ERROR')

# --- Federated Learning Parameters ---
NUM_CLIENTS = 5
COMMUNICATION_ROUNDS = 5  # REDUCED: Halved the communication rounds to speed up training
CLIENT_EPOCHS = 2          # REDUCED: Reduced client epochs slightly
BATCH_SIZE = 32

# --- CRNN Model Parameters ---
LEARNING_RATE = 0.001
NUM_FILTERS = 32           # REDUCED: Reverted to original filter size
KERNEL_SIZE = 3
POOLING_SIZE = 2
LSTM_UNITS = 32            # REDUCED: Reverted to original LSTM units

def load_and_preprocess_ciciomt2024():
    """Loads and preprocesses the dataset."""
    print("--- Starting Data Loading and Preprocessing ---")
    if not os.path.exists(TRAIN_DATASET_FILE) or not os.path.exists(TEST_DATASET_FILE):
        print("[ERROR] Dataset file(s) not found. Please upload them.")
        exit()

    # REDUCED: Using a smaller fraction of the data for faster execution
    train_df = pd.read_parquet(TRAIN_DATASET_FILE).sample(frac=0.05, random_state=42) # Reduced from 0.1 to 0.05
    test_df = pd.read_parquet(TEST_DATASET_FILE).sample(frac=0.05, random_state=42)   # Reduced from 0.1 to 0.05

    for df in [train_df, test_df]:
        df.replace([np.inf, -np.inf], np.nan, inplace=True)
        df.dropna(inplace=True)

    X_train_raw = train_df.drop('label', axis=1)
    y_train_raw = train_df['label']
    X_test_raw = test_df.drop('label', axis=1)
    y_test_raw = test_df['label']

    scaler = MinMaxScaler()
    X_train = scaler.fit_transform(X_train_raw)
    X_test = scaler.transform(X_test_raw)

    le = LabelEncoder()
    y_train = le.fit_transform(y_train_raw)
    y_test = le.transform(y_test_raw)

    print("--- Data Preprocessing Complete ---\n")
    return X_train, X_test, y_train, y_test

def create_crnn_model(input_shape, num_classes):
    """Creates and compiles the CRNN model."""
    model = Sequential([
        Reshape((input_shape, 1), input_shape=(input_shape,)),
        Conv1D(filters=NUM_FILTERS, kernel_size=KERNEL_SIZE, activation='relu'),
        MaxPooling1D(pool_size=POOLING_SIZE),
        Dropout(0.3),
        Bidirectional(LSTM(LSTM_UNITS)),
        Dropout(0.3),
        Dense(128, activation='relu', name='feature_layer'),
        Dense(num_classes, activation='softmax')
    ])
    model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=LEARNING_RATE),
                  loss='sparse_categorical_crossentropy',
                  metrics=['accuracy'])
    return model

def client_update(model, X_batch, y_batch, epochs):
    """Simulates a single client's training process."""
    model.fit(X_batch, y_batch, epochs=epochs, batch_size=BATCH_SIZE, verbose=0)
    return model.get_weights()

def federated_averaging(weights_list):
    """Averages the weights from all clients."""
    avg_weights = [np.zeros_like(w) for w in weights_list[0]]
    for client_weights in weights_list:
        for i, w in enumerate(client_weights):
            avg_weights[i] += w
    for i in range(len(avg_weights)):
        avg_weights[i] /= len(weights_list)
    return avg_weights

def main():
    """Main function to train and save the CRNN model."""
    X_train, X_test, y_train, y_test = load_and_preprocess_ciciomt2024()
    num_features = X_train.shape[1]
    num_classes = len(np.unique(y_train))

    print("--- STEP 1: Starting CRNN Training with Federated Learning ---\n")
    global_crnn_model = create_crnn_model(num_features, num_classes)
    client_data = np.array_split(X_train, NUM_CLIENTS)
    client_labels = np.array_split(y_train, NUM_CLIENTS)

    for round_num in range(COMMUNICATION_ROUNDS):
        local_weights_list = []
        global_weights = global_crnn_model.get_weights()
        for i in range(NUM_CLIENTS):
            client_model = create_crnn_model(num_features, num_classes)
            client_model.set_weights(global_weights)
            local_weights = client_update(client_model, client_data[i], client_labels[i], CLIENT_EPOCHS)
            local_weights_list.append(local_weights)

        new_global_weights = federated_averaging(local_weights_list)
        global_crnn_model.set_weights(new_global_weights)
        loss, accuracy = global_crnn_model.evaluate(X_test, y_test, verbose=0)
        print(f"Round {round_num + 1}/{COMMUNICATION_ROUNDS} | Test Accuracy: {accuracy:.4f}")

    print("\n--- Federated Training Complete ---\n")

    # Save the final trained model to a file
    print(f"--> Saving trained model to {SAVED_MODEL_PATH}...")
    global_crnn_model.save(SAVED_MODEL_PATH)
    print("--> Model saved successfully.")
    print("--- Script 1 Finished ---\n")


if __name__ == "__main__":
    main()
```

### stdout 5.2

```text
--- Starting Data Loading and Preprocessing ---
--- Data Preprocessing Complete ---

--- STEP 1: Starting CRNN Training with Federated Learning ---

Round 1/5 | Test Accuracy: 0.7137
Round 2/5 | Test Accuracy: 0.7396
Round 3/5 | Test Accuracy: 0.7530
Round 4/5 | Test Accuracy: 0.7591
Round 5/5 | Test Accuracy: 0.7584

--- Federated Training Complete ---

--> Saving trained model to federated_crnn_model.keras...
--> Model saved successfully.
--- Script 1 Finished ---


```


## Code cell 6

```python
import pandas as pd
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Model, Sequential
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score
from sklearn.preprocessing import MinMaxScaler, LabelEncoder
import os
import warnings

# --- Main Configuration ---
TRAIN_DATASET_FILE = 'training_preprocessed.parquet'
TEST_DATASET_FILE = 'testing_preprocessed.parquet'
SAVED_MODEL_PATH = 'federated_crnn_model.keras'

warnings.filterwarnings('ignore')
tf.get_logger().setLevel('ERROR')

# --- Random Forest Parameters ---
N_ESTIMATORS = 100         # CHANGED: Increased from 50 to 100 for a more robust forest
MAX_DEPTH = 20             # CHANGED: Increased from 10 to 20 to allow deeper trees

def load_and_preprocess_ciciomt2024():
    """Loads and preprocesses the dataset."""
    print("--- Starting Data Loading and Preprocessing ---\n")
    if not os.path.exists(TRAIN_DATASET_FILE) or not os.path.exists(TEST_DATASET_FILE):
        print("[ERROR] Dataset file(s) not found. Please upload them.")
        exit()

    # Using the same reduced data fraction as in the first script
    train_df = pd.read_parquet(TRAIN_DATASET_FILE).sample(frac=0.05, random_state=42)
    test_df = pd.read_parquet(TEST_DATASET_FILE).sample(frac=0.05, random_state=42)

    for df in [train_df, test_df]:
        df.replace([np.inf, -np.inf], np.nan, inplace=True)
        df.dropna(inplace=True)

    X_train_raw = train_df.drop('label', axis=1)
    y_train_raw = train_df['label']
    X_test_raw = test_df.drop('label', axis=1)
    y_test_raw = test_df['label']

    scaler = MinMaxScaler()
    X_train = scaler.fit_transform(X_train_raw)
    X_test = scaler.transform(X_test_raw)

    le = LabelEncoder()
    y_train = le.fit_transform(y_train_raw)
    y_test = le.transform(y_test_raw)

    print("--- Data Preprocessing Complete ---\\n")
    return X_train, X_test, y_train, y_test

def main():
    """Loads a trained model and uses it to build the hybrid model."""
    if not os.path.exists(SAVED_MODEL_PATH):
        print(f"[ERROR] Saved model '{SAVED_MODEL_PATH}' not found.")
        print("--> Please run the first script to train and save the model.")
        exit()

    X_train, X_test, y_train, y_test = load_and_preprocess_ciciomt2024()

    print("--- STEP 2: Creating and Evaluating the Hybrid Model ---\n")

    # 2a. Load the pre-trained CRNN model
    print(f"--> Loading pre-trained model from {SAVED_MODEL_PATH}...")
    trained_crnn_model = tf.keras.models.load_model(SAVED_MODEL_PATH)

    # 2b. Rebuild the feature extractor from the loaded layers
    print("--> Rebuilding feature extractor from loaded model layers...")
    feature_layer_index = -1
    for i, layer in enumerate(trained_crnn_model.layers):
        if layer.name == 'feature_layer':
            feature_layer_index = i
            break

    if feature_layer_index == -1:
        print("[ERROR] Could not find 'feature_layer' in the loaded model.")
        exit()

    # Create the feature extractor model
    feature_extractor = Model(inputs=trained_crnn_model.inputs, outputs=trained_crnn_model.layers[feature_layer_index].output)

    # 2d. Extract features from our data
    print("--> Extracting features from training and testing data...")
    X_train_features = feature_extractor.predict(X_train)
    X_test_features = feature_extractor.predict(X_test)
    print(f"    Shape of new training features: {X_train_features.shape}")

    # 2e. Train Random Forest on the new, powerful features
    print("--> Training Hybrid Random Forest on extracted features...")
    rf_hybrid_model = RandomForestClassifier(
        n_estimators=N_ESTIMATORS,
        max_depth=MAX_DEPTH,
        random_state=42,
        n_jobs=-1
    )
    rf_hybrid_model.fit(X_train_features, y_train)

    # 2f. Evaluate the final Hybrid Model
    print("\n--- Final Hybrid Model Evaluation ---\n")
    y_pred_rf_hybrid = rf_hybrid_model.predict(X_test_features)
    print(classification_report(y_test, y_pred_rf_hybrid, zero_division=0))
    print(f"** Hybrid Random Forest Accuracy: {accuracy_score(y_test, y_pred_rf_hybrid):.4f} **")
    print("--- Script 2 Finished ---\n")


if __name__ == "__main__":
    main()
```

### stdout 6.1

```text
--- Starting Data Loading and Preprocessing ---

--- Data Preprocessing Complete ---\n
--- STEP 2: Creating and Evaluating the Hybrid Model ---

--> Loading pre-trained model from federated_crnn_model.keras...
--> Rebuilding feature extractor from loaded model layers...
--> Extracting features from training and testing data...
[1m11189/11189[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m19s[0m 2ms/step
[1m2523/2523[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 2ms/step
    Shape of new training features: (358042, 128)
--> Training Hybrid Random Forest on extracted features...

--- Final Hybrid Model Evaluation ---

              precision    recall  f1-score   support

           0       0.15      0.32      0.21        68
           1       0.90      0.97      0.94     55816
           2       0.90      0.73      0.81     21451
           3       0.97      0.32      0.48        92
           4       0.91      0.93      0.92      1915
           5       0.98      0.93      0.95      1367

    accuracy                           0.90     80709
   macro avg       0.80      0.70      0.72     80709
weighted avg       0.90      0.90      0.90     80709

** Hybrid Random Forest Accuracy: 0.9033 **
--- Script 2 Finished ---


```


## Code cell 10

```python
param_grid = {
    'n_estimators': [50, 100, 150, 200],
    'max_depth': [10, 20, 30, None],
    'min_samples_split': [2, 5, 10],
    'min_samples_leaf': [1, 2, 4],
    'criterion': ['gini', 'entropy']
}
```


## Code cell 14

```python
from sklearn.model_selection import RandomizedSearchCV
from sklearn.ensemble import RandomForestClassifier

X_train, X_test, y_train, y_test = load_and_preprocess_ciciomt2024()

# Load the pre-trained CRNN model
print(f"--> Loading pre-trained model from {SAVED_MODEL_PATH}...")
trained_crnn_model = tf.keras.models.load_model(SAVED_MODEL_PATH)

# Rebuild the feature extractor from the loaded layers
print("--> Rebuilding feature extractor from loaded model layers...")
feature_layer_index = -1
for i, layer in enumerate(trained_crnn_model.layers):
    if layer.name == 'feature_layer':
        feature_layer_index = i
        break

if feature_layer_index == -1:
    print("[ERROR] Could not find 'feature_layer' in the loaded model.")
    exit()

feature_extractor = Model(inputs=trained_crnn_model.inputs, outputs=trained_crnn_model.layers[feature_layer_index].output)

# Extract features from data
print("--> Extracting features from training and testing data...")
X_train_features = feature_extractor.predict(X_train)
X_test_features = feature_extractor.predict(X_test)
print(f"    Shape of new training features: {X_train_features.shape}")

# Instantiate Random Forest Classifier
rf = RandomForestClassifier(random_state=42)

# Instantiate RandomizedSearchCV
# Choose n_iter=50 and cv=3 for efficiency within the time limit
random_search = RandomizedSearchCV(
    estimator=rf,
    param_distributions=param_grid,
    n_iter=50,
    cv=3,
    scoring='accuracy',
    random_state=42,
    n_jobs=-1,
    verbose=2 # Added verbose to see the progress
)

# Fit RandomizedSearchCV
print("--> Starting Randomized Search for Random Forest hyperparameters...")
random_search.fit(X_train_features, y_train)

# Print best parameters and best score
print("\n--- Randomized Search Results ---")
print(f"Best hyperparameters: {random_search.best_params_}")
print(f"Best cross-validation accuracy: {random_search.best_score_:.4f}")
```

### stdout 14.1

```text
--- Starting Data Loading and Preprocessing ---

--- Data Preprocessing Complete ---\n
--> Loading pre-trained model from federated_crnn_model.keras...
--> Rebuilding feature extractor from loaded model layers...
--> Extracting features from training and testing data...
[1m11189/11189[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m20s[0m 2ms/step
[1m2523/2523[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 2ms/step
    Shape of new training features: (358042, 128)
--> Starting Randomized Search for Random Forest hyperparameters...
Fitting 3 folds for each of 50 candidates, totalling 150 fits

--- Randomized Search Results ---
Best hyperparameters: {'n_estimators': 200, 'min_samples_split': 2, 'min_samples_leaf': 1, 'max_depth': None, 'criterion': 'gini'}
Best cross-validation accuracy: 0.9561

```


## Code cell 17

```python
# Retrieve the best estimator from the random_search object
best_rf_model = random_search.best_estimator_

# Make predictions on the X_test_features using the best estimator
y_pred_best_rf = best_rf_model.predict(X_test_features)

# Print the classification report using the true labels (y_test) and the predicted labels
print("\n--- Final Evaluation of the Best Hybrid Model on Test Set ---")
print(classification_report(y_test, y_pred_best_rf, zero_division=0))

# Print the accuracy score using the true labels (y_test) and the predicted labels
accuracy = accuracy_score(y_test, y_pred_best_rf)
print(f"** Best Hybrid Random Forest Accuracy on Test Set: {accuracy:.4f} **")
```

### stdout 17.1

```text

--- Final Evaluation of the Best Hybrid Model on Test Set ---
              precision    recall  f1-score   support

           0       0.15      0.35      0.21        68
           1       0.96      0.98      0.97     55816
           2       0.93      0.89      0.91     21451
           3       0.89      0.34      0.49        92
           4       0.91      0.92      0.91      1915
           5       0.97      0.93      0.95      1367

    accuracy                           0.95     80709
   macro avg       0.80      0.73      0.74     80709
weighted avg       0.95      0.95      0.95     80709

** Best Hybrid Random Forest Accuracy on Test Set: 0.9493 **

```


## Code cell 20

```python
import pandas as pd
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Model, Sequential
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score
from sklearn.preprocessing import MinMaxScaler, LabelEncoder
import os
import warnings

# --- Main Configuration ---
TRAIN_DATASET_FILE = 'training_preprocessed.parquet'
TEST_DATASET_FILE = 'testing_preprocessed.parquet'
SAVED_MODEL_PATH = 'federated_crnn_model.keras'

warnings.filterwarnings('ignore')
tf.get_logger().setLevel('ERROR')

def load_and_preprocess_ciciomt2024():
    """Loads and preprocesses the dataset."""
    print("--- Starting Data Loading and Preprocessing ---\n")
    if not os.path.exists(TRAIN_DATASET_FILE) or not os.path.exists(TEST_DATASET_FILE):
        print("[ERROR] Dataset file(s) not found. Please upload them.")
        exit()

    # Using the same reduced data fraction as in the first script
    train_df = pd.read_parquet(TRAIN_DATASET_FILE).sample(frac=0.05, random_state=42)
    test_df = pd.read_parquet(TEST_DATASET_FILE).sample(frac=0.05, random_state=42)

    for df in [train_df, test_df]:
        df.replace([np.inf, -np.inf], np.nan, inplace=True)
        df.dropna(inplace=True)

    X_train_raw = train_df.drop('label', axis=1)
    y_train_raw = train_df['label']
    X_test_raw = test_df.drop('label', axis=1)
    y_test_raw = test_df['label']

    scaler = MinMaxScaler()
    X_train = scaler.fit_transform(X_train_raw)
    X_test = scaler.transform(X_test_raw)

    le = LabelEncoder()
    y_train = le.fit_transform(y_train_raw)
    y_test = le.transform(y_test_raw)

    print("--- Data Preprocessing Complete ---\\n")
    return X_train, X_test, y_train, y_test

def main():
    """Loads a trained model and uses it to build the hybrid model."""
    if not os.path.exists(SAVED_MODEL_PATH):
        print(f"[ERROR] Saved model '{SAVED_MODEL_PATH}' not found.")
        print("--> Please run the first script to train and save the model.")
        exit()

    X_train, X_test, y_train, y_test = load_and_preprocess_ciciomt2024()

    print("--- STEP 2: Creating and Evaluating the Hybrid Model with Tuned Hyperparameters ---\n")

    # Load the pre-trained CRNN model
    print(f"--> Loading pre-trained model from {SAVED_MODEL_PATH}...")
    trained_crnn_model = tf.keras.models.load_model(SAVED_MODEL_PATH)

    # Rebuild the feature extractor from the loaded layers
    print("--> Rebuilding feature extractor from loaded model layers...")
    feature_layer_index = -1
    for i, layer in enumerate(trained_crnn_model.layers):
        if layer.name == 'feature_layer':
            feature_layer_index = i
            break

    if feature_layer_index == -1:
        print("[ERROR] Could not find 'feature_layer' in the loaded model.")
        exit()

    # Create the feature extractor model
    feature_extractor = Model(inputs=trained_crnn_model.inputs, outputs=trained_crnn_model.layers[feature_layer_index].output)

    # Extract features from our data
    print("--> Extracting features from training and testing data...")
    X_train_features = feature_extractor.predict(X_train)
    X_test_features = feature_extractor.predict(X_test)
    print(f"    Shape of new training features: {X_train_features.shape}")

    # Use the best hyperparameters found during RandomizedSearchCV
    best_params = {'n_estimators': 200, 'min_samples_split': 2, 'min_samples_leaf': 1, 'max_depth': None, 'criterion': 'gini'}

    # Train Random Forest on the new, powerful features with tuned hyperparameters
    print("--> Training Hybrid Random Forest with tuned hyperparameters on extracted features...")
    rf_hybrid_model = RandomForestClassifier(
        **best_params, # Use the best hyperparameters
        random_state=42,
        n_jobs=-1
    )
    rf_hybrid_model.fit(X_train_features, y_train)

    # Evaluate the final Hybrid Model
    print("\n--- Final Hybrid Model Evaluation with Tuned Hyperparameters ---\n")
    y_pred_rf_hybrid = rf_hybrid_model.predict(X_test_features)
    print(classification_report(y_test, y_pred_rf_hybrid, zero_division=0))
    print(f"** Hybrid Random Forest Accuracy with Tuned Hyperparameters: {accuracy_score(y_test, y_pred_rf_hybrid):.4f} **")
    print("--- Script 2 Finished ---\n")


if __name__ == "__main__":
    main()
```

### stdout 20.1

```text
--- Starting Data Loading and Preprocessing ---

--- Data Preprocessing Complete ---\n
--- STEP 2: Creating and Evaluating the Hybrid Model with Tuned Hyperparameters ---

--> Loading pre-trained model from federated_crnn_model.keras...
--> Rebuilding feature extractor from loaded model layers...
--> Extracting features from training and testing data...
[1m11189/11189[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m19s[0m 2ms/step
[1m2523/2523[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 2ms/step
    Shape of new training features: (358042, 128)
--> Training Hybrid Random Forest with tuned hyperparameters on extracted features...

--- Final Hybrid Model Evaluation with Tuned Hyperparameters ---

              precision    recall  f1-score   support

           0       0.15      0.35      0.21        68
           1       0.96      0.98      0.97     55816
           2       0.93      0.89      0.91     21451
           3       0.89      0.34      0.49        92
           4       0.91      0.92      0.91      1915
           5       0.97      0.93      0.95      1367

    accuracy                           0.95     80709
   macro avg       0.80      0.73      0.74     80709
weighted avg       0.95      0.95      0.95     80709

** Hybrid Random Forest Accuracy with Tuned Hyperparameters: 0.9493 **
--- Script 2 Finished ---


```


## Code cell 24

```python
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix
import numpy as np
from sklearn.preprocessing import LabelEncoder
import pandas as pd

# Plot Test Accuracy vs. Communication Rounds
print("--- Generating Test Accuracy Plot ---")
plt.figure(figsize=(10, 6))
plt.plot(range(1, len(training_history['test_accuracy']) + 1), training_history['test_accuracy'], marker='o')
plt.title('Global Model Test Accuracy per Communication Round')
plt.xlabel('Communication Round')
plt.ylabel('Test Accuracy')
plt.grid(True)
plt.xticks(range(1, len(training_history['test_accuracy']) + 1))
plt.show()

# Note: A plot of training vs. testing accuracy is not possible with the current setup as training accuracy is not logged.
# Note: A plot of loss vs. accuracy is not possible with the current setup as loss is not logged in the history dictionary.

# Generate and Plot Confusion Matrix
print("\n--- Generating Confusion Matrix ---")
# Convert predicted probabilities to predicted classes
y_test_pred_classes = np.argmax(y_test_pred_probs, axis=1)

# Get unique class labels from the training data to ensure all classes are represented in the confusion matrix
# Need to reload a small portion of the training data to get the label encoder and original labels
train_df_sample = pd.read_parquet(TRAIN_DATASET_FILE).sample(frac=0.001, random_state=42) # Load a very small sample
le = LabelEncoder()
le.fit(train_df_sample['label'])
class_names = le.classes_


cm = confusion_matrix(y_test_true, y_test_pred_classes)

plt.figure(figsize=(10, 8))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=class_names, yticklabels=class_names)
plt.title('Confusion Matrix for Global Model on Test Set')
plt.xlabel('Predicted Label')
plt.ylabel('True Label')
plt.show()

print("\n--- Visualization Generation Complete ---")

# The subtask of adding missing components and generating visualizations is complete.
```

### stdout 24.1

```text
--- Generating Test Accuracy Plot ---

```

### image/png 24.2

/Users/shivashant/projects/Context-Aware Federated Intrusion Detection for Decentralized Smart Healthcare/output/pdf/notebook_extraction/embedded_pngs/notebook_cell_024_output_02.png

### stdout 24.3

```text

--- Generating Confusion Matrix ---

```

### image/png 24.4

/Users/shivashant/projects/Context-Aware Federated Intrusion Detection for Decentralized Smart Healthcare/output/pdf/notebook_extraction/embedded_pngs/notebook_cell_024_output_04.png

### stdout 24.5

```text

--- Visualization Generation Complete ---

```


## Code cell 26

```python
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report

# Load a small sample of the training data to get label distribution
train_df_sample_for_dist = pd.read_parquet(TRAIN_DATASET_FILE).sample(frac=0.01, random_state=42)

print("--- Generating Dataset Label Distribution Plot ---")
plt.figure(figsize=(12, 6))
sns.countplot(data=train_df_sample_for_dist, y='label', order=train_df_sample_for_dist['label'].value_counts().index, palette='viridis')
plt.title('Distribution of Dataset Labels (Sampled)')
plt.xlabel('Number of Samples')
plt.ylabel('Label')
plt.show()

# Generate Class-wise Precision, Recall, and F1-score Bar Plot
print("\n--- Generating Class-wise Metrics Bar Plot ---")

# Convert predicted probabilities to predicted classes if not already available
if 'y_test_pred_classes' not in globals():
    y_test_pred_classes = np.argmax(y_test_pred_probs, axis=1)

# Get the classification report as a dictionary
report_dict = classification_report(y_test_true, y_test_pred_classes, output_dict=True, zero_division=0)

# Convert the dictionary to a pandas DataFrame for easier plotting
# Exclude 'accuracy', 'macro avg', and 'weighted avg'
metrics_df = pd.DataFrame(report_dict).transpose()
metrics_df = metrics_df.drop(['accuracy', 'macro avg', 'weighted avg'])

# Map numerical labels back to original class names for plotting
le = LabelEncoder()
# Fit on a larger sample or the full training data to ensure all labels are captured
full_train_df = pd.read_parquet(TRAIN_DATASET_FILE)
le.fit(full_train_df['label'])
class_names_mapping = {i: name for i, name in enumerate(le.classes_)}
metrics_df = metrics_df.rename(index=class_names_mapping)


plt.figure(figsize=(14, 7))
metrics_df[['precision', 'recall', 'f1-score']].plot(kind='bar', figsize=(14, 7))
plt.title('Class-wise Precision, Recall, and F1-score')
plt.xlabel('Class')
plt.ylabel('Score')
plt.xticks(rotation=45, ha='right')
plt.legend(loc='lower left')
plt.tight_layout()
plt.show()

print("\n--- Additional Visualization Generation Complete ---")
```

### stdout 26.1

```text
--- Generating Dataset Label Distribution Plot ---

```

### image/png 26.2

/Users/shivashant/projects/Context-Aware Federated Intrusion Detection for Decentralized Smart Healthcare/output/pdf/notebook_extraction/embedded_pngs/notebook_cell_026_output_02.png

### stdout 26.3

```text

--- Generating Class-wise Metrics Bar Plot ---

```

### image/png 26.5

/Users/shivashant/projects/Context-Aware Federated Intrusion Detection for Decentralized Smart Healthcare/output/pdf/notebook_extraction/embedded_pngs/notebook_cell_026_output_05.png

### stdout 26.6

```text

--- Additional Visualization Generation Complete ---

```
