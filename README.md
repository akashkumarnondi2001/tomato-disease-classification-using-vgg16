# 🍅 Tomato Leaf Disease Classification using VGG16

An end-to-end **Computer Vision** and **Transfer Learning** pipeline built in Python with **TensorFlow/Keras** to classify tomato leaf images across **8 disease categories** using a pre-trained **VGG16** convolutional neural network.

---

### 📊 Dataset & Data Augmentation
* **Dataset:** Tomato Village Dataset (`Variant-a: Multiclass Classification` — 8 target classes).
* **Input Resolution:** Resized all images to `224 × 224 × 3` RGB format.
* **Data Preprocessing & Augmentation (`ImageDataGenerator`):**
  * **Training Set:** Pixel normalization (`rescale=1./255`), random shear (`shear_range=0.2`), random zoom (`zoom_range=0.2`), and horizontal flipping (`horizontal_flip=True`) to reduce overfitting.
  * **Validation/Test Set:** Pixel normalization (`rescale=1./255`) with deterministic seeding (`seed=42`).

---

### 🧠 Model Architecture (Transfer Learning)
* **Base Feature Extractor:** Pre-trained **VGG16** (`include_top=False`, frozen convolutional base layers to preserve learned spatial features).
* **Custom Classification Head:**
  * `Flatten()` layer
  * `Dense(512, activation='relu')` fully connected layer
  * `Dropout(0.5)` regularization layer
  * `Dense(8, activation='softmax')` output layer for 8-class probability prediction
* **Training Configuration:**
  * **Optimizer:** Adam (`optimizers.Adam()`)
  * **Loss Function:** `categorical_crossentropy`
  * **Batch Size:** `32` | **Epochs:** `50`

---

### 🛠️ Tech Stack
* **Language:** Python
* **Deep Learning:** TensorFlow, Keras (`VGG16`, `ImageDataGenerator`, `Sequential`)
* **Data & Visualization:** NumPy, Pandas, Matplotlib

---

### 🚀 How to Run
1. Open the notebook in **Kaggle Notebooks** or **Google Colab** (with GPU runtime enabled).
2. Attach the **Tomato Village** dataset (`Variant-a(Multiclass Classification)`) or update `base_path` to your local dataset directory.
3. Install dependencies if running locally:
   ```bash
   pip install tensorflow numpy pandas matplotlib
   ```
4. Run all cells sequentially to train the VGG16 transfer learning model and plot training vs. validation accuracy curves.
