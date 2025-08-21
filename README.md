# 🧠 Pokémon Image Classifier
This project is an advanced deep learning system built to classify images of Pokémon into 151 distinct classes. Leveraging EfficientNet, advanced augmentation strategies, and a robust FastAPI deployment pipeline, the model achieves 97% validation accuracy, with a 95% F1-score and test accuracy on a challenging, imbalanced test dataset.

### Available at: 
http://209.182.234.233:8080/ 

## 🚀 Features
✅ EfficientNet backbone for high performance with fewer parameters.

🎨 Heavy image augmentation for robustness.

🧬 Special augmentations for rare classes with fewer than 12 images.

⚙️ Use of custom schedulers, optimizers, loss functions, and regularization techniques.

📦 Batched data loading with balanced sampling strategies.

📈 Achieved 97% validation accuracy, 95% test accuracy, and 95% test F1-score.

🧪 Model evaluation notebook includes:

Classification report

Misclassified image visualization

🌐 FastAPI endpoint for real-time inference.

🐳 Dockerized for platform-independent deployment.

## 🐳 How to Run Using Docker
Step 1: Clone the Repository

` git clone https://gitlab.com/internship4804630/pokemonclassificationsystem.git
cd pokemon-classifier `

Step 2: Build the Docker Image

`docker build -t pokemon-fastapi-app .`

Step 3: Run the Docker Container 

`docker run -d -p 8080:8080 --name pokemon-app pokemon-fastapi-app`

The FastAPI app will be available at:
📍 http://localhost:8080/docs (Swagger UI)

## 📡 API Usage
Endpoint: POST /predict

Payload: An image file (PNG/JPG)

Returns: Predicted Pokémon class

You can test the API easily via the Swagger UI: http://localhost:8080/docs

## 🧪 Evaluation Notebook
Inside the notebooks/model_evaluation.ipynb file, you’ll find:

Detailed classification metrics

Analysis of misclassified Pokémon images

F1 score and accuracy breakdowns

## 📌 Model Training Summary
Architecture: EfficientNet-B3

### Augmentations:

Color jitter, random cropping, flipping, rotation

Special CutMix/MixUp augmentations for rare classes

### Techniques:

Weighted loss for class imbalance

Cosine Annealing scheduler

AdamW optimizer

Label smoothing

Mixed precision training (GradScaler)

Early stopping and checkpointing

### Metrics:

Validation Accuracy: 97%

Test Accuracy: 95%

Test F1-Score: 95%

## ⚠️ Notes
This image classifier is optimized for CPU execution in Docker. For GPU usage, modify the base image and dependency installation in the Dockerfile accordingly.
