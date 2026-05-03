[related code file link](https://github.com/aysenurunal/DeepLearningSwe591/blob/branch-aysenur/Part2_Task2.py)

# Part 2 – Task 2: t-SNE Visualization and K-Means Clustering of LSTM Embeddings

## 1. Reproducibility

In this step, a fixed random seed was used to make the results more reproducible.

The seed was set for Python `random`, NumPy, and PyTorch. This helps obtain more consistent training, t-SNE, and clustering results across different runs.

## 2. Hyperparameters

The main hyperparameters were defined at the beginning of the code.

The batch size was set to `128`, the model was trained for `10` epochs, and the learning rate was set to `0.001`.

The LSTM hidden size was selected as `128`. Since MNIST has 10 digit classes, the number of classes was set to `10`.

## 3. Device Selection

The code checks whether CUDA is available.

If a GPU is available, the model runs on CUDA. Otherwise, it runs on CPU.

This makes the implementation usable on different hardware setups.

## 4. Data Loading

The MNIST dataset was loaded using `torchvision.datasets.MNIST`.

Images were converted into tensors using `transforms.ToTensor()`.

Each MNIST image originally has the shape:

```text
[B, 1, 28, 28]
```

Before being given to the LSTM, the channel dimension is removed and the shape becomes:

```text
[B, 28, 28]
```

This allows each image to be treated as a sequence of 28 rows, where each row has 28 pixel values.

## 5. Model Definition

A single-layer LSTM classifier was implemented.

The LSTM takes each image as a sequence with:

```text
sequence length = 28
input size = 28
```

The model uses the final hidden representation of the LSTM as the embedding of the input image.

```python
embedding = out[:, -1, :]
```

This embedding is then passed to a fully connected layer to produce class scores for 10 digit classes.

## 6. Train and Evaluation Functions

Two separate functions were defined:

- `train_one_epoch()`
- `evaluate()`

The `train_one_epoch()` function trains the model on the training dataset. It calculates the loss, performs backpropagation, updates the model weights, and computes training accuracy.

The `evaluate()` function tests the model on the test dataset. Since no training happens during evaluation, gradient calculation is disabled.

## 7. Training Loop

The model was trained for `10` epochs.

For each epoch, training loss, training accuracy, test loss, and test accuracy were calculated and stored.

The best test accuracy was also tracked during training.

At the end of training, the code prints:

```text
Best Test Accuracy
Final Train Accuracy
Final Test Accuracy
```

These values show how well the LSTM classifier learned to classify MNIST digits.

## 8. Plot Training Curves

After training, two plots were generated.

The first plot shows training and test loss over epochs.

The second plot shows training and test accuracy over epochs.

These plots help observe whether the model is learning properly. If loss decreases and accuracy increases, this indicates successful training.

## 9. Extract Test Embeddings

After the LSTM classifier was trained, embeddings were extracted from the test dataset.

For each test image, the final hidden state of the LSTM was used as the learned feature vector.

The extracted embeddings have the shape:

```text
[number_of_test_images, hidden_size]
```

Since the MNIST test set has 10,000 images and the hidden size is 128, the expected embedding shape is:

```text
[10000, 128]
```

The labels were also stored so that the t-SNE visualization could be colored according to the true digit classes.

## 10. t-SNE

t-SNE was used to reduce the 128-dimensional LSTM embeddings into 2 dimensions.

This makes it possible to visualize the learned embeddings on a 2D plot.

The code used:

```python
TSNE(n_components=2, random_state=42, perplexity=30)
```

After t-SNE, each image embedding is represented by two values:

```text
t-SNE Dimension 1
t-SNE Dimension 2
```

The expected shape of the transformed embeddings is:

```text
[10000, 2]
```

## 11. K-Means Clustering

K-means clustering was applied to the 2D t-SNE embeddings.

Since MNIST has 10 digit classes, the number of clusters was set to:

```text
k = 10
```

The clustering assigns each test embedding to one of 10 clusters.

The cluster centroids were also calculated and later displayed on the visualization.

## 12. t-SNE and K-Means Visualization

Finally, the 2D t-SNE embeddings were plotted.

Each point represents one MNIST test image. The points were colored according to their true digit labels.

The k-means cluster centroids were shown on the same plot using large `X` markers.

This visualization helps observe whether the embeddings learned by the LSTM can separate different digit classes.

If points with the same digit label appear close to each other, it means the LSTM learned meaningful and discriminative embeddings.

## Conclusion

In this task, the final hidden state of the trained LSTM was used as an embedding for each MNIST test image.

These embeddings were reduced to 2D using t-SNE and then clustered using k-means with `k=10`.

The final visualization shows both the t-SNE data points and the k-means cluster centroids. This allows us to analyze whether the LSTM learned useful feature representations for distinguishing different digit classes.

Overall, this task demonstrates that the LSTM does not only classify MNIST images, but also learns meaningful embeddings that can be visualized and clustered.

## Choosing Hyperparameters

The hyperparameters used in Task 2 can be divided into two groups.

### Task 1-dependent hyperparameters
These hyperparameters belong to the LSTM classifier training stage, but they also directly affect the quality and dimensionality of the embeddings analyzed in Task 2:

- Batch size: 128
- Number of epochs: 10
- Learning rate: 0.001
- Hidden size: 128
- Number of LSTM layers: 1
- Input size: 28
- Number of classes: 10

Among these, the hidden size is especially important because it determines the dimensionality of the extracted embeddings.

### Task 2-specific hyperparameters
These hyperparameters are selected specifically for embedding analysis and visualization:

- t-SNE output dimension: 2
- t-SNE perplexity: 30
- t-SNE random state: 42
- K-means number of clusters: 10
- K-means n_init: 10
- K-means random state: 42

These parameters control how the high-dimensional embeddings are projected into 2D space and how the projected points are clustered.

The Task 2-specific hyperparameters were chosen to balance interpretability, stability, and computational efficiency.  
`t-SNE n_components=2` was selected because the goal was to visualize the embeddings in a 2D plot.  
`t-SNE perplexity=30` was chosen as a balanced value that preserves local structure without making the visualization overly fragmented or overly smoothed.  
`k-means k=10` was used because MNIST contains 10 digit classes and the project explicitly requires clustering with `k=10`.  
For both t-SNE and k-means, `random_state=42` was used to ensure reproducibility.  
In addition, `k-means n_init=10` was selected to reduce sensitivity to random centroid initialization and obtain a more stable clustering result.

### Results:

<img width="754" height="531" alt="Ekran Resmi 2026-05-03 ÖS 10 56 51" src="https://github.com/user-attachments/assets/e8c7d360-53e0-4544-9068-2b54075e7bd5" />

<img width="796" height="395" alt="Ekran Resmi 2026-05-03 ÖS 10 54 09" src="https://github.com/user-attachments/assets/8b178428-fb41-4060-9204-c6df496a7a66" />

<img width="797" height="399" alt="Ekran Resmi 2026-05-03 ÖS 10 54 32" src="https://github.com/user-attachments/assets/8f0da182-138d-4948-b088-8e6f8d0dafae" />

<img width="796" height="715" alt="Ekran Resmi 2026-05-03 ÖS 10 55 07" src="https://github.com/user-attachments/assets/5d511e5c-4360-4de9-88bb-a03bbe81c460" />


