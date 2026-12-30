# Neural Playground

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?logo=streamlit&logoColor=white)

Draw a digit and see what a neural network sees. Neural Playground puts your original sketch, the 28 × 28 input image and the model’s scores for all ten digits side by side.

**Project status** · Experimental. Local training and browser testing are pending. No accuracy results have been verified yet.

## How a sketch becomes a prediction

1. Draw a digit from 0 to 9 on the 280 × 280 canvas and click **Predecir dibujo**. The interface is in Spanish.
2. The app converts the drawing to grayscale, checks for visible strokes and crops the surrounding space.
3. It centers the crop in a padded square, resizes it to 20 × 20 pixels and adds a four-pixel border. The resulting image uses the same normalization as the MNIST training data.
4. The network produces ten scores. Softmax converts them into probabilities, and the app highlights the highest one.

**Try an experiment.** Draw a 7 with and without a crossbar. Compare the two input previews and watch which digit comes second. A high score can still accompany a wrong prediction, especially for a sketch that looks unlike the training examples.

## Run locally

Start in the project folder with Python 3.12. These commands use Git Bash on Windows.

```bash
py -3.12 -m venv .venv
source .venv/Scripts/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Train once to create the weights, then launch the app.

```bash
python train.py
python -m streamlit run app.py
```

The first training run downloads MNIST into `data/`. The script prints training loss and test accuracy after each epoch, then saves `mnist_model.pt` beside the source files when run from the project folder.

For later sessions, activate the environment and run the Streamlit command again. Open the local URL shown in the terminal, usually [localhost:8501](http://localhost:8501).

Both scripts use CUDA when PyTorch detects it and fall back to CPU otherwise. Check the device printed at the start of training.

## Model and training defaults

The fully connected network flattens each image into 784 values. Two hidden layers use ReLU activation. The output layer produces one score per digit.

| Setting | Value |
| --- | --- |
| Architecture | 784 → 128 → 64 → 10 |
| Trainable parameters | 109,386 |
| MNIST split | 60,000 training images · 10,000 test images |
| Optimizer and loss | Adam · Cross-entropy |
| Learning rate | 0.001 |
| Batch size | 64 |
| Epochs | 5 |

## Explore the code

- [model.py](model.py) defines the network and selects the device.
- [train.py](train.py) loads MNIST, trains the network, evaluates predictions and saves the weights.
- [app.py](app.py) connects the drawing canvas to image preprocessing and inference.
- [requirements.txt](requirements.txt) lists the Python dependencies.

## Additional exercises

- [Confusion matrix](exercises/confusion-matrix/README.md) — evaluate saved weights on the MNIST test set and inspect per-digit errors without retraining.
- [Fashion-MNIST clothing classification](exercises/fashion-mnist/README.md) — reuse the same 784 → 128 → 64 → 10 network to train and predict 10 clothing categories.
- [Learning rate comparison](exercises/learning-rate/README.md) — compare loss and accuracy curves under controlled settings.
- [Validation and overfitting](exercises/validation-overfitting/README.md) — separate train and validation splits, track overfitting and apply early stopping.

## Next experiments

- [ ] Record a reproducible baseline and inspect commonly confused digits.
- [ ] Compare MNIST accuracy with results from a separate set of browser drawings.
- [ ] Add automated tests for blank inputs, off-center strokes and saved model loading.
- [ ] Visualize how the hidden layers respond to different handwriting styles.

---

**[Sebastián Patiño](https://github.com/sebasn09)** · Explore. Create. Experiment.
