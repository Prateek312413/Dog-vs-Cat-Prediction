This project demonstrates a robust, high-accuracy binary image classification system built using Transfer Learning to distinguish between images of dogs and cats.

A core achievement of this project was successfully implementing Keras Data Generators to efficiently process and train the model on the full Kaggle dataset of 25,000 images without exceeding local memory limits.

Project Highlights and Results

Metric,Detail
Model Architecture,MobileNet V2 (Pre-trained on ImageNet)
Dataset Size,"25,000 Images (12,500 Dogs, 12,500 Cats)"
Methodology,Transfer Learning (Frozen Base)
Loss Function,Categorical Crossentropy
Final Test Accuracy,98.10%
Key Achievement,Overcame the MemoryError by utilizing Data Generators for scalable training.

Technical Deep Dive: Problem Solving 💡


This project highlights practical data engineering solutions required when scaling deep learning models on standard hardware.1. Overcoming the Memory Barrier (The Major Solution)The Problem: Standard preprocessing (loading all 25,000 images into memory as a single NumPy array) caused a fatal MemoryError due to the $14\text{ GiB}$ RAM requirement.The Solution: Implemented Keras Data Generators (ImageDataGenerator). This method avoids loading the entire dataset at once by performing necessary operations (resizing, scaling, batching) on-the-fly directly from the disk. This allowed stable training on the full dataset.2. Loss Function Mismatch ResolutionThe Challenge: After implementing Data Generators with class_mode='categorical' (which outputs One-Hot Encoded labels, e.g., [0, 1]), the model failed to compile because the original loss function, SparseCategoricalCrossentropy, expected single-integer labels (e.g., 1).The Resolution: Successfully updated the model's loss function to the appropriate CategoricalCrossentropy to correctly handle the one-hot encoded labels from the generator.3. Transfer Learning ImplementationThe model uses the pre-trained MobileNet V2 convolutional base with its weights frozen (trainable=False).A new classification head, consisting of a Global Average Pooling layer and a final Dense layer (2 outputs), was added and trained on the new dataset.

