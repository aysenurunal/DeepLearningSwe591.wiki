[related code file link](https://github.com/aysenurunal/DeepLearningSwe591/blob/branch-aysenur/Part2_Task1.py)

[Selman's code](https://github.com/aysenurunal/DeepLearningSwe591/tree/Selman/Project2)

# Part II – Task 1: LSTM-Based MNIST Classification

## 1. Data Loading
In this task, the MNIST dataset was used for handwritten digit classification. The images were loaded using `torchvision.datasets.MNIST`.

The dataset was divided into training and test sets. `transforms.ToTensor()` was applied to convert the images into PyTorch tensors.

The data was loaded with a batch size of `128`.

## 2. Device Selection
The code automatically checks whether CUDA is available.

If a GPU is available, the model runs on CUDA. Otherwise, it runs on CPU.

This makes the implementation compatible with different hardware environments.

## 3. Model Definition
A single-layer LSTM classifier was implemented.

Each MNIST image has size `28 x 28`. In this model, each image is treated as a sequence of 28 rows. Each row contains 28 pixel values.

Therefore:
* Sequence length: `28`
* Input size: `28`
* Hidden size: `64`
* Number of LSTM layers: `1`
* Number of classes: `10`

The final output of the LSTM is passed into a fully connected layer for classification.

## 4. Loss Function and Optimizer
Since this is a multi-class classification task, `CrossEntropyLoss` was used.

The Adam optimizer was selected with a learning rate of `0.001`.

These choices are suitable for training a neural network classifier on MNIST.

## 5. Training Settings
The model was trained for `10` epochs.

During training, the following values were stored:
* Training loss
* Test loss
* Training accuracy
* Test accuracy

These values were later used to evaluate the model performance and plot learning curves.

## 6. Training Loop
During each epoch, the model was trained on the training dataset.

Before giving the images to the LSTM, the input shape was changed from:

```python
[batch_size, 1, 28, 28]
```

to:

```python
[batch_size, 28, 28]
```

This was done using `squeeze(1)`.

The model produced class predictions, the loss was calculated, and the weights were updated using backpropagation.

Training accuracy was also calculated for each epoch.

## 7. Evaluation Loop
After each training epoch, the model was evaluated on the test dataset.

The model was switched to evaluation mode using model.eval().

Gradient calculation was disabled with torch.no_grad() because gradients are not needed during testing.

Test loss and test accuracy were calculated after every epoch.

## 8. Final Results
At the end of training, the final training and test accuracies were printed.

Final results: Final Train Accuracy: 98.25%
               Final Test Accuracy: 98.05%
The test accuracy should be compared with the project target, which is approximately 90%.

## 9. Loss Curve
The training and test losses were plotted using Matplotlib.

This plot shows how the loss changes during training.

If both training and test losses decrease, it means the model is learning successfully.

## 10. Accuracy Curve
The training and test accuracies were also plotted.

This plot shows how the classification performance changes over epochs.

If the test accuracy increases and becomes close to 90%, the LSTM model can be considered successful for this task.

## Conclusion
In this task, a single-layer LSTM model was implemented for MNIST digit classification. Although MNIST is an image dataset, each image was treated as a sequence of rows.

The model used the final LSTM hidden representation for classification. Cross-entropy loss and the Adam optimizer were used during training.

The results show that an LSTM can learn useful sequential representations from MNIST images and classify handwritten digits successfully.


## Choosing Hyperparameters

### Learning Rate:
We chose learning rate (lr) as 0.001. 

We tried as lr=0.01, then we found Train accuracy= 98.47 % and Test Accuracy= 97.74%.

When lr=0.0001 then we found Train accuracy= 93.20 % and Test Accuracy= 93.42%  

### Batch Size:
We chose Batch Size (batch_size) as 128.

When batch_size=64, it didn't change too much accuracy(both train and test accuracy ~98%) but change fluctuation in cross-entropy loss.

When batch_size=256, (both train and test accuracy decreased 1%, ~97% but when epoch between 3-4, train and test test accuracies cross entropy loss graph and accuracy graph' train and test function is nearly same. )

### Epoch:
We chose epoch =10

When epoch=5 train accuracy=96.96% and test accuracy =97.37% but from epoch=2.5 it start overfitting

When epoch =20 train accuracy=99.13% and test accuracy = 98.28% but from epoch=4 it shows overfitting problem

### Hidden Size:
We chose hidden_size as 128.

When hidden_size=64 accuracies value decreased ~97%.

When hidden_size=256, it took a little much more time and accuracy values increased ~99%.

You can see our result's screenshots in the below.

<img width="733" height="344" alt="Ekran Resmi 2026-05-03 ÖS 9 05 42" src="https://github.com/user-attachments/assets/a45f1769-0f5d-4808-b79f-996bbeef6a3f" />

<img width="794" height="395" alt="Ekran Resmi 2026-05-03 ÖS 9 06 40" src="https://github.com/user-attachments/assets/19195d9a-97cc-41cc-8223-cb579778ffa7" />

<img width="796" height="394" alt="Ekran Resmi 2026-05-03 ÖS 9 07 06" src="https://github.com/user-attachments/assets/93eff4c2-8788-4b1a-949f-476f91937333" />

##### Selman
In my code I had some more graphs. Here they are: 
###### Task 1

![Project2 Task 1 Confusion Matrix](https://github.com/aysenurunal/DeepLearningSwe591/blob/Selman/Project2/Project2Task1CMatrix.png)

![Project2 Task 1 Training-Test Accuracy](https://github.com/aysenurunal/DeepLearningSwe591/blob/Selman/Project2/Project2Task1TrainTestAccuracy.png)

![Project2 Task1 Training Loss](https://github.com/aysenurunal/DeepLearningSwe591/blob/Selman/Project2/Project2Task1TrainingLoss.png)

###### Task 2

![Project2 Task2 t-SNE](https://github.com/aysenurunal/DeepLearningSwe591/blob/Selman/Project2/Project2Task2tSNE%20.png)

![Project2 Task2 Training-Test Accuracy](https://github.com/aysenurunal/DeepLearningSwe591/blob/Selman/Project2/Project2Task2TrainingTestAccuracy.png)

![Project2 Task2 Training Loss](https://github.com/aysenurunal/DeepLearningSwe591/blob/Selman/Project2/Project2Task2TrainingLoss.png)
