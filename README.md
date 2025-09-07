# Siamese CNN for Signature Verification

A deep learning implementation of signature verification using Siamese Convolutional Neural Networks with triplet loss. This project can distinguish between genuine signatures and forgeries with high accuracy.

## Features

- **Siamese CNN Architecture**: Uses a shared CNN encoder to extract features from signature images
- **Triplet Loss Training**: Trains the network using anchor-positive-negative triplets for better discrimination
- **Custom L2 Normalization**: Implements custom L2 normalization layer for stable embeddings
- **Signature Verification API**: Provides easy-to-use functions for signature authentication
- **Comprehensive Evaluation**: Includes ROC curve analysis and Equal Error Rate (EER) calculation

## Performance

- **AUC**: 0.9542 (95.42%)
- **EER**: 0.1250 (12.50%)
- **Accuracy at EER threshold**: 87.50%

## Dataset

This implementation uses the CEDAR signature dataset, which contains:
- Genuine signatures from 55 different writers
- Skilled forgeries for signature verification testing
- Images preprocessed to 155x220 pixels in grayscale

## Installation

1. Clone this repository:
```bash
git clone https://github.com/yourusername/Siamese-cnn-triplet-loss-implementation.git
cd Siamese-cnn-triplet-loss-implementation
```

2. Install required dependencies:
```bash
pip install -r requirements.txt
```

## Usage

### Training the Model

1. **Data Setup**: The notebook automatically downloads the CEDAR dataset using kagglehub
2. **Run Training**: Execute all cells in the Jupyter notebook to train the model
3. **Model Saving**: The best model is automatically saved during training

### Signature Verification

Use the trained model to verify signatures:

```python
# Verify if a test signature matches a reference signature
is_authentic, distance, confidence = verify_signature(
    test_signature_path="path/to/test_signature.png",
    reference_signature_path="path/to/reference_signature.png",
    threshold=0.059  # EER threshold
)

print(f"Authentic: {is_authentic}")
print(f"Distance: {distance:.6f}")
print(f"Confidence: {confidence:.3f}")
```

### Direct Distance Calculation

```python
# Calculate L2 distance between two signature embeddings
distance = signature_distance(
    path1="signature1.png",
    path2="signature2.png"
)

print(f"Embedding distance: {distance:.6f}")
```

## Architecture

### Model Components

1. **CNN Encoder**:
   - Conv2D layers with ReLU activation
   - MaxPooling for dimensionality reduction
   - GlobalAveragePooling for feature aggregation
   - Dense layer for final embedding
   - L2 normalization for stable comparisons

2. **Triplet Loss Function**:
   - Minimizes distance between anchor and positive samples
   - Maximizes distance between anchor and negative samples
   - Uses margin-based loss for better separation

### Training Strategy

- **Writer-level splitting**: Ensures no writer appears in both training and test sets
- **Balanced triplet sampling**: Equal representation of genuine-genuine and genuine-forgery pairs
- **Data augmentation**: Tight cropping and resizing for consistent input format

## File Structure

```
├── Siamese-cnn-triplet-loss-implementation.ipynb  # Main implementation
├── requirements.txt                                 # Python dependencies
└── README.md                                       # Project documentation
```

## Key Functions

- `load_and_preprocess()`: Image preprocessing pipeline
- `build_encoder()`: CNN architecture definition
- `batch_hard_triplet_loss()`: Triplet loss computation
- `signature_distance()`: Distance calculation between signatures
- `verify_signature()`: High-level signature verification API

## Results Interpretation

- **Distance < 0.059**: Likely authentic/same writer
- **Distance > 0.059**: Likely forgery/different writer

The threshold of 0.059 is derived from the Equal Error Rate analysis, providing optimal balance between false positives and false negatives.

## Requirements

- Python 3.7+
- TensorFlow 2.10+
- OpenCV 4.5+
- NumPy, Matplotlib, Scikit-learn
- Kagglehub for dataset access

## License

This project is open source and available under the MIT License.

## Contributing

Contributions are welcome! Please feel free to submit a Pull Request.
