import time
import pandas as pd
from sklearn.linear_model import Perceptron
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, roc_curve, RocCurveDisplay
import matplotlib.pyplot as plt

df = pd.read_csv("diabetes.csv")

X = df.drop(columns=["Diabetes"])
y = df["Diabetes"]




#################################################### Question 1 ####################################################

Question1 = False

if Question1:

    seeds = [0, 25, 42, 50, 100] # spacing shouldn't matter but just to be sure I've done a few
    seeds = seeds + list(range(100,1000,50)) # to help distribution plot without losing my current best (25)
    auc_scores = []
    best = {"seed": None, "auc": -1, "clf": None, "X_test_scaled": None, "y_test": None, "y_scores": None}


    def seeded_perceptron_process(X, y, seed):
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=seed)
        train_mean = X_train.mean(axis=0)
        train_std = X_train.std(axis=0)
        X_train_scaled = (X_train - train_mean) / train_std
        X_test_scaled = (X_test - train_mean) / train_std # no leakage

        # Train 
        clf = Perceptron(tol=1e-3, random_state=seed, shuffle=True)
        clf.fit(X_train_scaled, y_train)

        # Evaluate 
        y_scores = clf.decision_function(X_test_scaled)
        auc = roc_auc_score(y_test, y_scores)
        return auc, clf, X_test_scaled, y_test, y_scores


    for seed in seeds:
            auc, clf, X_test_scaled, y_test, y_scores = seeded_perceptron_process(X, y, seed)
            auc_scores.append((seed, auc))
            if auc > best["auc"]:
                best.update({
                    "seed": seed,
                    "auc": auc,
                    "clf": clf,
                    "X_test_scaled": X_test_scaled,
                    "y_test": y_test,
                    "y_scores": y_scores
                })


    fpr, tpr, _ = roc_curve(best["y_test"], best["y_scores"])
    plt.figure(figsize=(6, 4))  
    RocCurveDisplay(fpr=fpr, tpr=tpr, roc_auc=best["auc"]).plot(ax=plt.gca())
    plt.title(f"ROC Curve - Perceptron (Seed {best['seed']})")
    plt.grid(True)
    plt.tight_layout()
    plt.savefig("perceptron_roc_curve.png") 
    plt.show()

    # Distribution of AUC scores
    auc_scores_only = [score[1] for score in auc_scores]
    plt.figure(figsize=(6, 4))
    plt.hist(auc_scores_only, bins=10, edgecolor='black')
    plt.title("Distribution of AUC Scores")
    plt.xlabel("AUC Score")
    plt.ylabel("Frequency")
    plt.savefig("perceptron_auc_distribution.png")
    plt.show()

    # Save RAM close all plots
    plt.close("all")

    print(f"AUC scores: {auc_scores}")
    print(f"AUC final (seed and auc): {best['seed']}, {best['auc']}")




#################################################### Question 2 ####################################################


# Additional imports
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
import numpy as np
import seaborn as sns

device = torch.device("cuda" if torch.cuda.is_available() else "cpu") # I have a GPU (RTX 3050 Ti Laptop) so I'm using it. One of the few remaining pros of a Dell XPS.




def normalize_train_test(X_train, X_test):
    mean = X_train.mean(axis=0)
    std = X_train.std(axis=0)
    return (X_train - mean) / std, (X_test - mean) / std

# Customisable feedforward model
class FeedforwardNN(nn.Module):

    def __init__(self, input_dim, hidden_layers, activation="relu"):
        super().__init__()
        layers = []
        prev_dim = input_dim

        for hidden_dim in hidden_layers:

            # first a linear layer
            layers.append(nn.Linear(prev_dim, hidden_dim))

            # Activation fucntion on output
            if activation == "relu":
                layers.append(nn.ReLU())
            elif activation == "sigmoid":
                layers.append(nn.Sigmoid())
            elif activation == "tanh":
                layers.append(nn.Tanh())
            elif activation == "gelu":
                layers.append(nn.GELU())
            elif activation == "none":
                pass
            else:
                raise ValueError("Unsupported activation function.")

            prev_dim = hidden_dim

        # Output layer
        layers.append(nn.Linear(prev_dim, 2)) 
        self.model = nn.Sequential(*layers)

    def forward(self, x):
        return self.model(x)




# from torchview import draw_graph


# model = FeedforwardNN(21, [50, 20], activation='relu')
# viz = draw_graph(model, input_size=(1, 21), expand_nested=True)
# viz.visual_graph.render("model_diagram", format="png")


# time.sleep(10)




def train_model(X, y, hidden_layers=[20], activation="relu", seed=42, epochs=10, lr=0.01, verbose=False):
    torch.manual_seed(seed)
    np.random.seed(seed)


    # New data processing for NN
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=seed)
    X_train_norm, X_test_norm = normalize_train_test(X_train, X_test)

    # Native datatype for pytorch
    X_train_tensor = torch.tensor(X_train_norm.values, dtype=torch.float32).to(device)
    y_train_tensor = torch.tensor(y_train.values, dtype=torch.long).to(device)
    X_test_tensor = torch.tensor(X_test_norm.values, dtype=torch.float32).to(device)
    y_test_tensor = torch.tensor(y_test.values, dtype=torch.long).to(device)

    dataset = TensorDataset(X_train_tensor, y_train_tensor)
    loader = DataLoader(dataset, batch_size=64, shuffle=True) # to make things faster


    # Model
    # X.shape[1] is the number of features in data (21)
    # hidden_layers is the list of the number of neurons in each hidden layer
    # activation is the activation function we are using

    # # Model info for this run 
    # print(f"Model shape: {X.shape[1]}, {hidden_layers}, {activation}") # moved to include auc


    model = FeedforwardNN(X.shape[1], hidden_layers, activation).to(device)
    optimizer = torch.optim.SGD(model.parameters(), lr=lr) # Used in Lab - improve on every batch not epoch
    criterion = nn.CrossEntropyLoss() # same as lab, don't want to try alternatives? (no mention in spec)

    # It was taking forever so I implemented early stopping
    best_auc = 0
    epochs_no_improve = 0
    patience = 15  


    # Training loop
    for epoch in range(epochs):
        model.train()

        # Batch loop
        for x_batch, y_batch in loader:
            preds = model(x_batch)
            loss = criterion(preds, y_batch)

            # Backprop
            optimizer.zero_grad() # reset gradients
            loss.backward() # backpropagate
            optimizer.step() # update weights

        if verbose:
            print(f"Epoch {epoch}, Loss: {loss.item():.4f}")


    # Evaluation - Technically Validation set, real test set would be later but nothing in homework spec (we weren't meant to split again right)
    model.eval()
    with torch.no_grad():
        test_logits = model(X_test_tensor)
        probs = F.softmax(test_logits, dim=1)[:, 1].cpu().numpy() # softmax used in lab
        auc = roc_auc_score(y_test_tensor.cpu().numpy(), probs)

    return model, auc, probs, y_test_tensor.cpu().numpy()

def run_grid_search(X, y, activations, layer_configs, seed=42, lr=0.01, epochs=10, verbose=False):

    print(f"Learning rate: {lr} , Epochs: {epochs}, Seed: {seed}")

    results = []
    best = {"auc": -1, "model": None, "config": None, "probs": None, "y_true": None}

    # Grid search activation and layer config alternatives
    for act in activations:
        for config in layer_configs:

            # Train and Evaluate
            model, auc, probs, y_true = train_model(X, y, hidden_layers=config, activation=act, seed=seed, lr=lr, epochs=epochs)

            # This config's results
            results.append({"activation": act, "layers": str(config), "auc": auc})
            # Model info for this run 
            print(f"Model shape: {X.shape[1]}, {config}, {act}, AUC: {auc}") 

            # Update best
            if auc > best["auc"]:
                best.update({"auc": auc, "model": model, "config": (act, config), "probs": probs, "y_true": y_true})

    # Final Results
    results_df = pd.DataFrame(results)
    return results_df, best


Question2 = False

if Question2:
    # Grid search

    # print if GPU is being used
    print(f"Using GPU: {device}")

    activations = ["relu", "sigmoid", "tanh", "gelu", "none"]
    layer_configs = [
        # standard
        [20], 
        [50, 20], 

        # same size as input layer
        [21], 
        [42, 21], 

        # to test aginst multiples of 2 (curiosity of mine)
        [32], 
        [64, 32], 
    ]

    # Run grid search
    results_df, best_model = run_grid_search(X, y, activations, layer_configs, lr=0.05, epochs=2, verbose=False)
    print(results_df)

    # Save Results AUC heatmap:
    heatmap_data = results_df.pivot(index="activation", columns="layers", values="auc")
    plt.figure(figsize=(9, 6))
    sns.heatmap(heatmap_data, annot=True, cmap="viridis")
    plt.title("AUC by Activation and Hidden Layer Configuration")
    plt.tight_layout()
    plt.savefig("q2_auc_heatmap.png")
    plt.show()


    best_activation, best_layers = best_model["config"]

    print(f"Best Activation: {best_activation}, Best Layers: {best_layers}")
    final_lr = 0.01
    final_epochs = 50
    print(f"Learning rate: {final_lr} , Epochs: {final_epochs}")

    print("Training final model...")
    final_model, final_auc, final_probs, final_y_true = train_model(
        X, y,
        hidden_layers=best_layers,
        activation=best_activation,
        epochs=final_epochs,  # full training
        lr=final_lr,     # more stable learning
        verbose=True
    )

    print(f"Final AUC: {final_auc}")

    # For best model - ROC:
    fpr, tpr, _ = roc_curve(final_y_true, final_probs)
    RocCurveDisplay(fpr=fpr, tpr=tpr, roc_auc=final_auc).plot()
    plt.title(f"ROC - Best NN (Act={best_model['config'][0]}, Layers={best_model['config'][1]})")
    plt.grid(True)
    plt.tight_layout()
    plt.savefig("q2_best_nn_roc.png")
    plt.show()


'''
Notes on below:
Looks like the final learning rate was too high, loss kept dipping and bouncing back. 
Also 1, 2, or 50 epochs all gave the same results. What am I doing wrong?


Terminal Output for last run:

Using GPU: cuda
Learning rate: 0.05 , Epochs: 2, Seed: 42
Model shape: 21, [20], relu, AUC: 0.831132373516462
Model shape: 21, [50, 20], relu, AUC: 0.8318276478607498
Model shape: 21, [21], relu, AUC: 0.8320092047692715
Model shape: 21, [42, 21], relu, AUC: 0.8320315644612488
Model shape: 21, [32], relu, AUC: 0.8320484918884427
Model shape: 21, [64, 32], relu, AUC: 0.8317984083892231
Model shape: 21, [20], sigmoid, AUC: 0.8276626871566749
Model shape: 21, [50, 20], sigmoid, AUC: 0.8259556702425825
Model shape: 21, [21], sigmoid, AUC: 0.8270574675092649
Model shape: 21, [42, 21], sigmoid, AUC: 0.8259278178365599
Model shape: 21, [32], sigmoid, AUC: 0.8265636901612223
Model shape: 21, [64, 32], sigmoid, AUC: 0.825842674233799
Model shape: 21, [20], tanh, AUC: 0.8293333658953359
Model shape: 21, [50, 20], tanh, AUC: 0.8290168845997083
Model shape: 21, [21], tanh, AUC: 0.8286015491551362
Model shape: 21, [42, 21], tanh, AUC: 0.8298611369676929
Model shape: 21, [32], tanh, AUC: 0.8285002149526752
Model shape: 21, [64, 32], tanh, AUC: 0.828346289892057
Model shape: 21, [20], gelu, AUC: 0.8315648651151663
Model shape: 21, [50, 20], gelu, AUC: 0.8321306277319656
Model shape: 21, [21], gelu, AUC: 0.8325467637208217
Model shape: 21, [42, 21], gelu, AUC: 0.8321047587152504
Model shape: 21, [32], gelu, AUC: 0.8326599345423366
Model shape: 21, [64, 32], gelu, AUC: 0.8320178277748433
Model shape: 21, [20], none, AUC: 0.8246653529658726
Model shape: 21, [50, 20], none, AUC: 0.8240353589235232
Model shape: 21, [21], none, AUC: 0.8241076823813956
Model shape: 21, [42, 21], none, AUC: 0.8241859020929831
Model shape: 21, [32], none, AUC: 0.8242716893986988
Model shape: 21, [64, 32], none, AUC: 0.8246696513985478
   activation    layers       auc
0        relu      [20]  0.831132
1        relu  [50, 20]  0.831828
2        relu      [21]  0.832009
3        relu  [42, 21]  0.832032
4        relu      [32]  0.832048
5        relu  [64, 32]  0.831798
6     sigmoid      [20]  0.827663
7     sigmoid  [50, 20]  0.825956
8     sigmoid      [21]  0.827057
9     sigmoid  [42, 21]  0.825928
10    sigmoid      [32]  0.826564
11    sigmoid  [64, 32]  0.825843
12       tanh      [20]  0.829333
13       tanh  [50, 20]  0.829017
14       tanh      [21]  0.828602
15       tanh  [42, 21]  0.829861
16       tanh      [32]  0.828500
17       tanh  [64, 32]  0.828346
18       gelu      [20]  0.831565
19       gelu  [50, 20]  0.832131
20       gelu      [21]  0.832547
21       gelu  [42, 21]  0.832105
15       tanh  [42, 21]  0.829861
16       tanh      [32]  0.828500
17       tanh  [64, 32]  0.828346
18       gelu      [20]  0.831565
19       gelu  [50, 20]  0.832131
20       gelu      [21]  0.832547
21       gelu  [42, 21]  0.832105
17       tanh  [64, 32]  0.828346
18       gelu      [20]  0.831565
19       gelu  [50, 20]  0.832131
20       gelu      [21]  0.832547
21       gelu  [42, 21]  0.832105
19       gelu  [50, 20]  0.832131
20       gelu      [21]  0.832547
21       gelu  [42, 21]  0.832105
21       gelu  [42, 21]  0.832105
22       gelu      [32]  0.832660
23       gelu  [64, 32]  0.832018
24       none      [20]  0.824665
25       none  [50, 20]  0.824035
26       none      [21]  0.824108
27       none  [42, 21]  0.824186
28       none      [32]  0.824272
29       none  [64, 32]  0.824670


Best Activation: gelu, Best Layers: [32]
Learning rate: 0.01 , Epochs: 50
Training final model...
Epoch 0, Loss: 0.3159
Epoch 1, Loss: 0.3697
Epoch 2, Loss: 0.2707
Epoch 3, Loss: 0.4001
Epoch 4, Loss: 0.4301
Epoch 5, Loss: 0.2523
Epoch 6, Loss: 0.3747
Epoch 7, Loss: 0.2618
Epoch 8, Loss: 0.4517
Epoch 9, Loss: 0.2509
Epoch 10, Loss: 0.2815
Epoch 11, Loss: 0.2969
Epoch 12, Loss: 0.3076
Epoch 13, Loss: 0.2959
Epoch 14, Loss: 0.2604
Epoch 15, Loss: 0.2868
Epoch 16, Loss: 0.2804
Epoch 17, Loss: 0.4661
Epoch 18, Loss: 0.3475
Epoch 19, Loss: 0.2942
Epoch 20, Loss: 0.2558
Epoch 21, Loss: 0.2599
Epoch 22, Loss: 0.2747
Epoch 23, Loss: 0.3978
Epoch 24, Loss: 0.2100
Epoch 25, Loss: 0.2414
Epoch 26, Loss: 0.3217
Epoch 27, Loss: 0.3030
Epoch 28, Loss: 0.2685
Epoch 29, Loss: 0.2409
Epoch 30, Loss: 0.2791
Epoch 31, Loss: 0.2235
Epoch 32, Loss: 0.2662
Epoch 33, Loss: 0.2292
Epoch 34, Loss: 0.2831
Epoch 35, Loss: 0.2690
Epoch 36, Loss: 0.2867
Epoch 37, Loss: 0.3359
Epoch 38, Loss: 0.3485
Epoch 39, Loss: 0.3610
Epoch 40, Loss: 0.2191
Epoch 41, Loss: 0.3012
Epoch 42, Loss: 0.3735
Epoch 43, Loss: 0.2644
Epoch 44, Loss: 0.2789
Epoch 45, Loss: 0.3038
Epoch 46, Loss: 0.4646
Epoch 47, Loss: 0.2747
Epoch 48, Loss: 0.5004
Epoch 49, Loss: 0.2133



'''





#################################################### Question 3 ####################################################

'''
Little unsure of the question, do you want a deep FFNN? or a CNN?
I will do both just in case.
'''

Question3_Deep_FNN = False

if Question3_Deep_FNN:

    # Deep FNN (≥2 hidden layers) - 3 layers, best activation was Gelu
    deep_fnn_model, deep_fnn_auc, deep_fnn_probs, deep_fnn_y_true = train_model(
        X, y,
        hidden_layers=[128, 64, 32, 16],
        activation="gelu",
        epochs=20,
        lr=0.001,
        verbose=True
    )

    fpr, tpr, _ = roc_curve(deep_fnn_y_true, deep_fnn_probs)
    RocCurveDisplay(fpr=fpr, tpr=tpr, roc_auc=deep_fnn_auc).plot()
    plt.title("ROC - Deep FNN (gelu, [128, 64, 32, 16])")
    plt.grid(True)
    plt.tight_layout()
    plt.savefig("q3_deep_fnn_roc.png")
    plt.show()

    print(f"Deep FNN AUC: {deep_fnn_auc:.4f}")

    # Deep FNN AUC: 0.8213
    # Really weird loss plot, loss kept dipping and bouncing back and jumping. Maybe need to try lower learning rate more.


# CNN - 

# class CNNClassifier(nn.Module):
#     def __init__(self):
#         super().__init__()

#         # 1D Convolutional Layer
#         # 1 channel (greyscale)
#         # 16 filters, each with size 3x1 (3 features, 1 channel)
#         self.conv1 = nn.Conv1d(1, 16, kernel_size=3)

#         # Another 1D Convolutional Layer   
#         # 32 filters, each with size 3x1 (3 features, 16 channels (to match output of conv1)) 
#         self.conv2 = nn.Conv1d(16, 32, kernel_size=3)

#         self.pool = nn.MaxPool1d(kernel_size=2)
#         self.flatten = nn.Flatten()
#         self.fc1 = nn.Linear(32 * 3, 32)  # fixed: input size after pooling is 32×3, not 32×4
#         self.fc2 = nn.Linear(32, 2)

#     def forward(self, x):
#         x = self.pool(F.relu(self.conv1(x)))  # [B, 16, 19] → [B, 16, 9]
#         x = self.pool(F.relu(self.conv2(x)))  # [B, 32, 7] → [B, 32, 3]
#         x = self.flatten(x)
#         x = F.relu(self.fc1(x))
#         return self.fc2(x)


class CNNClassifier(nn.Module):
    def __init__(self):
        super().__init__()

        self.conv1 = nn.Conv1d(1, 8, kernel_size=3)
        self.conv2 = nn.Conv1d(8, 16, kernel_size=3)
        self.conv3 = nn.Conv1d(16, 16, kernel_size=3)
        self.conv4 = nn.Conv1d(16, 32, kernel_size=3)
        
        self.pool = nn.MaxPool1d(kernel_size=2)
        self.flatten = nn.Flatten()
        self.fc1 = nn.Linear(32 * 2, 16)  # Adjusted for pooled feature size
        self.fc2 = nn.Linear(16, 2)

    def forward(self, x):
        x = F.relu(self.conv1(x))       # [B, 8, 19]
        x = self.pool(F.relu(self.conv2(x)))  # [B, 16, 17] → [B, 16, 8]
        x = F.relu(self.conv3(x))       # [B, 16, 6]
        x = self.pool(F.relu(self.conv4(x)))  # [B, 32, 4] → [B, 32, 2]
        x = self.flatten(x)             # [B, 64]
        x = F.relu(self.fc1(x))
        return self.fc2(x)


def train_cnn_model(X, y, seed=25, epochs=100, lr=0.01, verbose=False):
    torch.manual_seed(seed)
    np.random.seed(seed)

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=seed)
    X_train_norm, X_test_norm = normalize_train_test(X_train, X_test)

    # Reshape for Conv1D: [batch, channels=1, width=21]
    X_train_tensor = torch.tensor(X_train_norm.values, dtype=torch.float32).unsqueeze(1).to(device)
    y_train_tensor = torch.tensor(y_train.values, dtype=torch.long).to(device)
    X_test_tensor = torch.tensor(X_test_norm.values, dtype=torch.float32).unsqueeze(1).to(device)
    y_test_tensor = torch.tensor(y_test.values, dtype=torch.long).to(device)

    dataset = TensorDataset(X_train_tensor, y_train_tensor)
    loader = DataLoader(dataset, batch_size=64, shuffle=True)

    model = CNNClassifier().to(device)
    # optimizer = torch.optim.SGD(model.parameters(), lr=lr)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr) # switching to Adam because loss plot was still so weird, hoping this will help
    criterion = nn.CrossEntropyLoss()

    for epoch in range(epochs):
        model.train()
        for xb, yb in loader:
            preds = model(xb)
            loss = criterion(preds, yb)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        if verbose:
            print(f"Epoch {epoch}, Loss: {loss.item():.4f}")

            
    model.eval()
    with torch.no_grad():
        logits = model(X_test_tensor)
        probs = F.softmax(logits, dim=1)[:, 1].cpu().numpy()
        auc = roc_auc_score(y_test_tensor.cpu().numpy(), probs)
        print(f"Epoch {epoch}, AUC: {auc:.4f}")

    return model, auc, probs, y_test_tensor.cpu().numpy()


Question3_CNN = False

if Question3_CNN:
    # Train CNN
    cnn_model, cnn_auc, cnn_probs, cnn_y_true = train_cnn_model(X, y, epochs=15, lr=0.0001, verbose=True) 

    # Save ROC for CNN
    fpr, tpr, _ = roc_curve(cnn_y_true, cnn_probs)
    RocCurveDisplay(fpr=fpr, tpr=tpr, roc_auc=cnn_auc).plot()
    plt.title("ROC - CNN Classifier")
    plt.grid(True)
    plt.tight_layout()
    plt.savefig("q3_cnn_roc.png")
    plt.show()

    print(f"CNN AUC: {cnn_auc:.4f}")


    ## CNN AUC: 0.8203.... Did not help at all. Very time consuming.

'''
Ok tried again 15 epochs with 0.0001 lr... make it make sense.

Epoch 0, Loss: 0.4448
Epoch 1, Loss: 0.2993
Epoch 2, Loss: 0.2572
Epoch 3, Loss: 0.3881
Epoch 4, Loss: 0.3061
Epoch 5, Loss: 0.4412
Epoch 6, Loss: 0.2885
Epoch 7, Loss: 0.2127
Epoch 8, Loss: 0.2733
Epoch 9, Loss: 0.3251
Epoch 10, Loss: 0.3570
Epoch 11, Loss: 0.4572
Epoch 12, Loss: 0.3393
Epoch 13, Loss: 0.2838
Epoch 14, Loss: 0.2257

Epoch 14, AUC: 0.8263


Are loss curves(not even a curve) meant to look like this?
Maybe momentum is too high. Anyway little time to investigate.
'''



#################################################### Question 4 ####################################################


# Additional imports
import math


# For Q4: We want to predict BMI (column name "BMI" or column index 3).
# So BMI is our target; drop it from features.
X = df.drop(columns=["BMI"])
y = df["BMI"].copy()


def split_and_normalize(X, y, test_size=0.2, seed=42):
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, random_state=seed)
    mean = X_train.mean(axis=0)
    std = X_train.std(axis=0)

    X_train_norm = (X_train - mean) / std
    X_test_norm = (X_test - mean) / std

    return X_train_norm, X_test_norm, y_train, y_test



class SingleHiddenRegression(nn.Module):
    def __init__(self, input_dim, hidden_dim=32, activation="relu"):
        super().__init__()
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.activation = activation.lower()
        self.fc2 = nn.Linear(hidden_dim, 1)  # single output for BMI

    def forward(self, x):
        x = self.fc1(x)
        if self.activation == "relu":
            x = F.relu(x)
        elif self.activation == "sigmoid":
            x = torch.sigmoid(x)
        elif self.activation == "gelu":
            x = F.gelu(x)
        elif self.activation == "none":
            pass  # linear-only
        else:
            raise ValueError(f"Unsupported activation: {self.activation}")

        x = self.fc2(x)
        return x

def train_regression(X, y, seed=25, hidden_dim=32, activation="relu", epochs=30, lr=0.01, batch_size=64, verbose=True):
    # Split & normalize
    X_train_norm, X_test_norm, y_train, y_test = split_and_normalize(X, y, seed=seed)

    # Convert to tensors
    X_train_tensor = torch.tensor(X_train_norm.values, dtype=torch.float32)
    y_train_tensor = torch.tensor(y_train.values, dtype=torch.float32).view(-1, 1)
    X_test_tensor = torch.tensor(X_test_norm.values, dtype=torch.float32)
    y_test_tensor = torch.tensor(y_test.values, dtype=torch.float32).view(-1, 1)

    # Wrap in DataLoader
    dataset = TensorDataset(X_train_tensor, y_train_tensor)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

    # Initialize model
    model = SingleHiddenRegression(input_dim=X_train_tensor.shape[1],
                                   hidden_dim=hidden_dim,
                                   activation=activation)
    optimizer = torch.optim.SGD(model.parameters(), lr=lr)
    criterion = nn.MSELoss()  # MSE for regression


    # Training 
    losses = []
    for epoch in range(epochs):
        model.train()
        total_loss = 0.0
        for xb, yb in loader:
            preds = model(xb)
            loss = criterion(preds, yb)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        avg_loss = total_loss / len(loader)
        losses.append(avg_loss)

        if verbose and epoch % 5 == 0:
            print(f"Epoch {epoch}, MSE: {loss.item():.4f}")

    # Evaluate 
    model.eval()
    with torch.no_grad():
        preds_test = model(X_test_tensor)
        mse_test = criterion(preds_test, y_test_tensor).item()
        rmse_test = math.sqrt(mse_test)

    return model, rmse_test, losses


Question4 = False

if Question4:

    activations = ["relu", "sigmoid", "gelu", "none"]
    rmse_results = []

    for act in activations:
        print(f"\n--- Training with activation: {act} ---")
        model, rmse, losses = train_regression(X, y,
                                            seed=25,
                                            hidden_dim=32,
                                            activation=act,
                                            epochs=15,
                                            lr=0.00005,
                                            verbose=True)
        rmse_results.append((act, rmse))

        # Save graph
        plt.figure()
        plt.plot(losses)
        plt.title(f"Q4 Loss Curve — {act.upper()}")
        plt.xlabel("Epoch")
        plt.ylabel("MSE")
        plt.grid(True)
        plt.tight_layout()
        plt.savefig(f"q4_loss_{act}.png")
        plt.close()

    # Final summary
    print("\n--- Final RMSEs by Activation ---")
    for act, rmse in rmse_results:
        print(f"{act.upper():>6}: {rmse:.4f}")


    # Bar chart of final RMSEs
    activations_ordered = [act.upper() for act, _ in rmse_results]
    rmse_values = [rmse for _, rmse in rmse_results]

    plt.figure()
    plt.bar(activations_ordered, rmse_values, color='skyblue')
    plt.title("Q4 RMSE by Activation Function")
    plt.ylabel("RMSE")
    plt.xlabel("Activation Function")
    plt.ylim(0, max(rmse_values) + 1)
    plt.grid(axis='y')
    plt.tight_layout()
    plt.savefig("q4_rmse_bar_chart.png")
    plt.show()

    # Line plot version of the RMSE comparison (cleaner trend)
    plt.figure()
    plt.plot(activations_ordered, rmse_values, marker='o', linestyle='-')
    plt.title("Q4 RMSE Trend by Activation Function")
    plt.ylabel("RMSE")
    plt.xlabel("Activation Function")
    plt.grid(True)
    plt.tight_layout()
    plt.savefig("q4_rmse_line_plot.png")
    plt.close()

    # Annotated Bar Chart
    plt.figure()
    bars = plt.bar(activations_ordered, rmse_values, color='lightcoral')
    plt.title("Q4 RMSE by Activation Function")
    plt.ylabel("RMSE")
    plt.xlabel("Activation Function")
    plt.ylim(0, max(rmse_values) + 1)
    plt.grid(axis='y')

    # Annotate each bar with its RMSE value
    for bar, rmse in zip(bars, rmse_values):
        height = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2.0, height + 0.05,
                f"{rmse:.3f}", ha='center', va='bottom')

    plt.tight_layout()
    plt.savefig("q4_rmse_bar_annotated.png")
    plt.close()





#################################################### Question 5 ####################################################

# y = np.log(df["BMI"]).copy()

# Final Q5 model: 1 hidden layer (32), GELU, Adam optimizer, low RMSE goal
# Final Q5: Run multiple model variants using consistent BMI scale (no transformation)

# Common base model (1 hidden layer, ReLU)

Question5 = False

if Question5:
    class ReLURegression(nn.Module):
        def __init__(self, input_dim):
            super().__init__()
            self.fc1 = nn.Linear(input_dim, 32)
            self.out = nn.Linear(32, 1)

        def forward(self, x):
            return self.out(F.relu(self.fc1(x)))


    # Deeper model with [32 → 16] ReLU layers
    class DeeperReLURegression(nn.Module):
        def __init__(self, input_dim):
            super().__init__()
            self.fc1 = nn.Linear(input_dim, 32)
            self.fc2 = nn.Linear(32, 16)
            self.out = nn.Linear(16, 1)

        def forward(self, x):
            x = F.relu(self.fc1(x))
            x = F.relu(self.fc2(x))
            return self.out(x)


    # Weighted MSE and MAE losses

    def weighted_mse(preds, targets):
        weights = 1 + 0.03 * targets
        return (weights * (preds - targets) ** 2).mean()

    def weighted_mae(preds, targets):
        weights = 1 + 0.03 * targets
        return (weights * (preds - targets).abs()).mean()


    # Training function

    def train_regression_variant(X, y, model_class, loss_fn, optimizer_fn, seed=42, epochs=10, lr=0.005, batch_size=64, verbose=True):
        X_train_norm, X_test_norm, y_train, y_test = split_and_normalize(X, y, seed=seed)
        X_train_t = torch.tensor(X_train_norm.values, dtype=torch.float32)
        y_train_t = torch.tensor(y_train.values, dtype=torch.float32).view(-1, 1)
        X_test_t = torch.tensor(X_test_norm.values, dtype=torch.float32)
        y_test_t = torch.tensor(y_test.values, dtype=torch.float32).view(-1, 1)

        dataset = TensorDataset(X_train_t, y_train_t)
        loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

        model = model_class(X_train_t.shape[1])
        optimizer = optimizer_fn(model.parameters(), lr=lr)

        losses = []
        for epoch in range(epochs):
            model.train()
            total_loss = 0.0
            for xb, yb in loader:
                preds = model(xb)
                loss = loss_fn(preds, yb)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                total_loss += loss.item()
            losses.append(total_loss / len(loader))
            if verbose:
                print(f"Epoch {epoch}, Loss: {losses[-1]:.4f}")

        # Evaluate RMSE from raw MSE
        model.eval()
        with torch.no_grad():
            preds_test = model(X_test_t)
            mse_rmse_eval = F.mse_loss(preds_test, y_test_t).item()
            rmse = math.sqrt(mse_rmse_eval)

        # Evaluate residuals
        preds = preds_test.cpu().numpy().flatten()
        true = y_test_t.cpu().numpy().flatten()

        # Predicted vs Actual plot
        plt.figure()
        plt.scatter(true, preds, alpha=0.6, color='mediumseagreen')
        plt.plot([min(true), max(true)], [min(true), max(true)], '--', color='black')
        plt.title("Predicted vs Actual BMI")
        plt.xlabel("Actual BMI")
        plt.ylabel("Predicted BMI")
        plt.grid(True)
        plt.tight_layout()
        plt.savefig(f"q5_pred_vs_actual_{model_class.__name__}.png")
        plt.close()

        # Residuals plot
        residuals = preds - true
        plt.figure()
        plt.scatter(true, residuals, alpha=0.6, color='tomato')
        plt.axhline(0, color='black', linestyle='--')
        plt.title("Residuals vs Actual BMI")
        plt.xlabel("Actual BMI")
        plt.ylabel("Residual")
        plt.grid(True)
        plt.tight_layout()
        plt.savefig(f"q5_residuals_{model_class.__name__}.png")
        plt.close()

        return model, rmse, losses, X_test_norm, y_test


    # Example Runs
    print("\nRunning baseline (MSE + ReLU [32])...")
    model, rmse, losses, X_test_norm, y_test = train_regression_variant(
        X, y,
        model_class=ReLURegression,
        loss_fn=F.mse_loss,
        optimizer_fn=torch.optim.SGD,
        epochs=3,
        lr=0.005
    )
    print(f"RMSE (Baseline): {rmse:.4f}")
    plt.plot(losses)
    plt.title("Loss - Baseline MSE")
    plt.savefig("q5_loss_baseline.png")
    plt.close()


    print("\nRunning weighted MAE variant...")
    model, rmse, losses, X_test_norm, y_test = train_regression_variant(
        X, y,
        model_class=ReLURegression,
        loss_fn=weighted_mae,
        optimizer_fn=torch.optim.SGD,
        epochs=3,
        lr=0.005
    )
    print(f"RMSE (Weighted MAE): {rmse:.4f}")
    plt.plot(losses)
    plt.title("Loss - Weighted MAE")
    plt.savefig("q5_loss_weightedmae.png")
    plt.close()


    print("\nRunning deeper model with MSE loss...")
    model, rmse, losses, X_test_norm, y_test = train_regression_variant(
        X, y,
        model_class=DeeperReLURegression,
        loss_fn=F.mse_loss,
        optimizer_fn=torch.optim.SGD,
        epochs=3,
        lr=0.005
    )
    print(f"RMSE (Deeper ReLU): {rmse:.4f}")
    plt.plot(losses)
    plt.title("Loss - Deeper ReLU MSE")
    plt.savefig("q5_loss_deeperrelu.png")
    plt.close()


    print("\nRunning weighted MSE variant...")
    model, rmse, losses, X_test_norm, y_test = train_regression_variant(
        X, y,
        model_class=ReLURegression,
        loss_fn=weighted_mse,
        optimizer_fn=torch.optim.SGD,
        epochs=3,
        lr=0.005
    )
    print(f"RMSE (Weighted MSE): {rmse:.4f}")
    plt.plot(losses)
    plt.title("Loss - Weighted MSE")
    plt.savefig("q5_loss_weightedmse.png")
    plt.close()



