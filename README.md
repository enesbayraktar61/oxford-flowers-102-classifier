# Oxford Flowers 102 Classification (Transfer Learning)

This project builds a multi-class image classifier to distinguish between 102 different flower species using transfer learning with EfficientNetB0.

The model was trained using TensorFlow and deployed with Streamlit.

---

## Project Overview

- **Problem Type:** Multi-Class Image Classification  
- **Approach:** Transfer Learning  
- **Backbone Model:** EfficientNetB0 (pretrained on ImageNet)  
- **Framework:** TensorFlow / Keras  
- **Deployment:** Streamlit  

---

## Dataset

The dataset consists of labeled images of 102 flower categories from the Oxford Flowers 102 dataset.

- Images resized to: 224x224  
- Color format: RGB  
- Number of classes: 102  
- Training images: 1020  
- Validation images: 1020  
- Test images: 6149  

The dataset was loaded using `tensorflow_datasets`.

---

## Data Preprocessing

### Image Processing

- Resized to 224x224  
- Applied EfficientNet-specific `preprocess_input`  
- Batched and prefetched using `tf.data`  

### Data Augmentation

- Random horizontal flip  
- Random rotation  
- Random zoom  

Data augmentation was essential due to the limited number of training images per class (~10 per class).

---

## Modeling

### Transfer Learning Strategy

- Loaded EfficientNetB0 with pretrained ImageNet weights  
- Removed top classification layer  
- Added:
  - GlobalAveragePooling2D  
  - Dropout (0.2)  
  - Dense layer with 102 output units (softmax activation)  

The base model was initially frozen for feature extraction.

Fine-tuning was tested but did not improve validation performance.  
The final model was selected using ModelCheckpoint to ensure the best validation accuracy.

---

## Results

The model achieved strong performance on a challenging 102-class dataset:

- **Best Validation Accuracy:** ≈ 83%  
- **Final Test Accuracy:** ≈ 82%  

Considering the limited training size and large number of classes, this demonstrates effective generalization using transfer learning.

---

## Deployment

The trained model was saved in `.keras` format to ensure compatibility across environments.

The Streamlit application allows users to:

- Upload a flower image  
- Receive top-5 class predictions  
- View confidence scores  

---

## Conclusion

This project demonstrates an end-to-end deep learning workflow for multi-class image classification.

By leveraging EfficientNetB0 pretrained on ImageNet, the model achieved strong performance despite limited training data. Proper preprocessing and data augmentation were critical for stable and effective learning.

This project highlights the importance of structured experimentation, validation-based model selection, and reproducible training pipelines in computer vision tasks.

---

## Future Improvements

- Fine-tuning deeper EfficientNet layers with optimized learning rate scheduling  
- Increasing training data per class  
- Applying advanced augmentation techniques  
- Deploying as a REST API  
- Expanding to other botanical classification tasks  

---

## How to Run Locally

git clone https://github.com/enesbayraktar61/oxford-flowers-102-classifier.git

cd oxford-flowers-102-classifier
pip install -r requirements.txt
streamlit run app.py
