import warnings
warnings.filterwarnings("ignore")

import random
import pandas as pd
import numpy as np

import torch as t
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader
import torch.nn.init as init
from torch.utils.data import DataLoader, TensorDataset

from tqdm import tqdm
import joblib

from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix, mean_squared_error, r2_score
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import PolynomialFeatures
from sklearn.pipeline import make_pipeline
import deep_learning_WAE as WAE
from deep_learning_WAE import *

import data_manipulation as dm
from data_manipulation import *

#device = t.device("cuda" if t.cuda.is_available() else "cpu")
device = 'cpu'

def set_random_seeds(seed_value=42):
    np.random.seed(seed_value)
    random.seed(seed_value)
    torch.manual_seed(seed_value)
    torch.cuda.manual_seed(seed_value)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def train_model(df_max,lco, n_layers, latent_size, lamb, slices, epochs):
    #dash =pd.read_csv(file_t)
    print(n_layers, latent_size, lamb, slices, epochs)
    ##new
    df = np.array(df_max.drop(columns=['classification']), dtype=np.float32)
    #hack for now to get rid of nans
    df[np.isnan(df)] = 0
    df = t.tensor(df, dtype=t.float32)
    df = df.unsqueeze(1)
    #df = df.to(device)

    # Set the seed
    set_random_seeds(42)
    # Split the data into training and testing sets
    train_alldata, test_alldata = train_test_split(df, test_size=0.2, random_state=42)

    # Convert to TensorDatasets
    train_data = TensorDataset(torch.tensor(train_alldata, dtype=torch.float32))
    test_data = TensorDataset(torch.tensor(test_alldata, dtype=torch.float32))

    # Create DataLoaders
    train_loader_max = DataLoader(dataset=train_data, batch_size=100, shuffle=True)
    test_loader_max = DataLoader(dataset=test_data, batch_size=100, shuffle=False)


    # Initialize the model
    set_random_seeds(42)
    autoencoder_mix = WAE.AE_mixed(input_size=df.shape[2], n_layers= n_layers, latent_size=latent_size)
    autoencoder_mix = autoencoder_mix.to(device)
   
    # Define the optimizer
    optimizer = t.optim.AdamW(autoencoder_mix.parameters(), lr=1e-4, weight_decay=1e-2)

    # Define the loss function
    loss_func = nn.MSELoss()

    train_losses = []
    accuracy_max = 0
    epoch_max = 0
    conf_matrix_max = 0
    test_losses = []
    

    # Define the multivariate normal distribution
    m = torch.distributions.MultivariateNormal(torch.zeros(latent_size), torch.eye(latent_size))

    # Training loop
    for epoch in range(epochs+1):
        autoencoder_mix.train()  # Set the model to training mode
        train_loss_epoch = 0
        for batch in train_loader_max:
            inputs = batch[0].to(device)  # Assuming DataLoader yields (data,) tuples
            optimizer.zero_grad()

            # Forward pass
            latent = autoencoder_mix.encode(inputs)
            reconstruction = autoencoder_mix.decode(latent)
            prior_dist = m.sample(latent.shape[:1])
            latent = latent.squeeze(1)  # Remove the dimension in the middle to be (batch, data size)

            # Compute the loss
            latent_l = latent_loss(prior_dist, latent, slices)
            loss = loss_func(reconstruction, inputs) + lamb * latent_l

            # Backward pass and optimization
            loss.backward()
            optimizer.step()

            train_loss_epoch += loss.item()

        # Calculate average train loss for the epoch
        train_loss_epoch /= len(train_loader_max)
        train_losses.append(train_loss_epoch)

        autoencoder_mix.eval()  # Set the model to evaluation mode
        test_loss_epoch = 0
        with torch.no_grad():
            for batch in test_loader_max:
                inputs = batch[0].to(device).squeeze(1)
                reconstruction = autoencoder_mix(inputs)
                loss = loss_func(reconstruction, inputs)
                test_loss_epoch += loss.item()
        
        test_loss_epoch /= len(test_loader_max)
        test_losses.append(test_loss_epoch)
        #outer_pbar.set_description(f"Losses (train/test): {train_loss_epoch:.3e}, {test_loss_epoch:.3e}")
        

        if epoch % 50 == 49 and epoch != 0:
            #print(f"Epoch {epoch} - Train Loss: {train_loss_epoch:.3e}")

            hidden = autoencoder_mix.encode(df).detach().cpu().numpy()
            labels = LabelEncoder().fit_transform(df_max['classification'])
            logistic_regression = logistic_model_training_set(hidden, labels)
            accuracy, conf_matrix = testing_set(lco, autoencoder_mix, logistic_regression[0])
            #print(f"Accuracy: {accuracy}")
            #print(f"Accuracy: {accuracy}, Error: {train_loss_epoch} Epoch:{epoch}")
            if accuracy > accuracy_max:
                accuracy_max = accuracy
                epoch_max = epoch
                conf_matrix_max = conf_matrix  
            if train_loss_epoch > train_losses[-50] and epoch > 150 :
                 break  

    # Extract latent representations for the entire dataset
    hidden = autoencoder_mix.encode(df).detach().cpu().numpy()
    labels = LabelEncoder().fit_transform(df_max['classification'])
    logistic_regression, training_accuracy = logistic_model_training_set(hidden, labels)
    accuracy, conf_matrix = testing_set(lco, autoencoder_mix, logistic_regression)
    print(f"Accuracy max: {accuracy_max}, Epoch max: {epoch_max}")
    return autoencoder_mix, hidden, labels, accuracy_max, epoch_max, conf_matrix_max, accuracy, epoch
    #return autoencoder_mix, hidden, labels, accuracy_max, epoch_max, conf_matrix_max, epoch


def logistic_model_training_set(hidden, labels):
    x_max = hidden[:,0,:] #get the first layer of the hidden data
    # Encode labels
    label_encoder = LabelEncoder()
    encoded_labels = label_encoder.fit_transform(labels)

    # Split the data

    X_train, X_test, y_train, y_test = train_test_split(x_max, encoded_labels, test_size=0.2, random_state=42)

    # Train logistic regression model
    degree = 3
    model = make_pipeline(PolynomialFeatures(degree=degree), LogisticRegression())


    # Train the model
    model.fit(X_train, y_train)

    # Predict
    y_pred = model.predict(X_test)

    #mse = mean_squared_error(y_test, y_pred)
    #r2 = r2_score(y_test, y_pred)

    #print("Mean Squared Error:", mse)
    #print("R2 Score:", r2)

    # Evaluate the model
    accuracy = accuracy_score(y_test, y_pred.round())
    return model, accuracy



def testing_set(lco_max, autoencoder_mix, model):
    #lco = pd.read_csv(file)
    
    # drop the classification column so the numeric data can be used to test 
    lco_df = np.array(lco_max.drop(columns=['classification']), dtype=np.float32)

    #hack for now to get rid of nans
    #lco_df[np.isnan(lco_df)] = 0
    lco_tensor = t.tensor(lco_df, dtype=t.float32)
    lco_tensor = lco_tensor.unsqueeze(1)
    #lco_tensor = lco_tensor.to(device)

    #convert the labels to tensors by encoding the labels to numeric values
    label_encoder = LabelEncoder()
    # Fit and transform the classification labels to numeric values
    encoded_labels = label_encoder.fit_transform(lco_max['classification'])
    # Convert the encoded labels to a PyTorch tensor
    lco_labels_tensor = torch.tensor(encoded_labels, dtype=torch.long)
    # Set the model to evaluation mode
    autoencoder_mix.eval()

    # Print the shape of the input tensor
    #print(f"Original additional data shape: {lco_tensor.shape}")

    # Encode the additional data
    with torch.no_grad():
        latent_representation = autoencoder_mix.encode(lco_tensor)
        #print(f"Latent representation shape: {latent_representation.shape}")
        latent_representation = latent_representation.cpu().numpy()

    # Print the shape before decoding
    #print(f"Latent representation shape after squeezing: {latent_representation.shape}")


    # Decode the additional data
    # with torch.no_grad():
    #     # Make sure the tensor shape is compatible with the decoder
    #     latent_representation_tensor = torch.tensor(latent_representation).to(device)
    #     #print(f"Latent representation tensor shape before decoding: {latent_representation_tensor.shape}")
    #     reconstructed_data = autoencoder_mix.decode(torch.tensor(latent_representation).to(device))
    #     #print(f"Reconstructed data shape: {reconstructed_data.shape}")
    #     reconstructed_data = reconstructed_data.squeeze(1).cpu().numpy()
        #print(f"Reconstructed data shape after squeezing: {reconstructed_data.shape}")

    # Calculate the reconstruction error
    #mse = mean_squared_error(lco_df, reconstructed_data)
    #print(f"Mean Squared Error on additional data: {mse}")

    # Predict the labels of the additional data using the trained classifier
    predicted_labels = model.predict(latent_representation.squeeze(1))

    # Evaluate the classification performance
    accuracy = accuracy_score(encoded_labels, predicted_labels)

    # Decode the numeric labels back to original word labels
    decoded_y_test = label_encoder.inverse_transform(encoded_labels)
    decoded_y_pred = label_encoder.inverse_transform(predicted_labels)

    conf_matrix = confusion_matrix(decoded_y_test, decoded_y_pred)

    #print(f"Classification Accuracy: {accuracy}")
    #print("Confusion Matrix:")

    return accuracy, conf_matrix

from tqdm import tqdm
def work():

    # local files from 03b if present, otherwise downloaded from Hugging Face
    dash = dm.read_training_templates()
    df_max = dm.process_df_max(dash)
    ###new
    numeric_cols = df_max.columns[:-1]  # Assuming the first column is 'classification'
    df_max[numeric_cols] = df_max[numeric_cols].apply(dm.normalize_row, axis=1)

    #results = joblib.load('hypertuning_500.pkl')
    lco = dm.read_lco_test()
    lco_max = dm.process_df_max(lco)
    epochs = 500
    # look if file exist
    if os.path.exists(f'hypertuning_new_{epochs}.pkl'):
        results = joblib.load(f'hypertuning_new_{epochs}.pkl')
    else: 
        results = {}
   
    # Assuming the total iterations can be calculated beforehand
    
    lambs = np.arange(0.01, 0.81, 0.1)
    slices_list = range(18, 23, 1)
    latents = range(18, 23, 1)
    #lambs = np.array([0.51])
    #lambs = np.array([0.16])
    #slices_list = np.array([17])
    #latents = np.array([19])

    total_iterations = len(latents) * len(lambs) * len(slices_list)
    #autoencoder_mix, hidden, labels, accuracy_max,epoch_max, conf_matrix_max,last_accuracy,last_epoch = train_model(dash,lco, n_layers=6, latent_size=latents[0], lamb=lambs[0], slices=slices_list[0], epochs=epochs)
    #autoencoder_mix, hidden, labels, accuracy_max,epoch_max, conf_matrix_max,last_epoch = train_model(dash,lco, n_layers=6, latent_size=latents[0], lamb=lambs[0], slices=slices_list[0], epochs=epochs)
    #results[(latent_size, lamb, slices)] = [accuracy_max,epoch_max, conf_matrix_max, last_accuracy, last_epoch]
   

    # # Wrapping the outermost loop with tqdm and specifying the total iterations for accurate progress bar
    with tqdm(total=total_iterations, disable=False) as pbar:
        for latent_size in latents:
            for lamb in  lambs:
                for slices in slices_list:
                    if (latent_size, lamb, slices) in results:
                        pbar.update(1)
                        print("repeated value")
                        continue
                    autoencoder_mix, hidden, labels, accuracy_max, epoch_max, conf_matrix_max,last_accuracy,last_epoch = train_model(df_max,lco_max, n_layers=6, latent_size=latent_size, lamb=lamb, slices=slices, epochs=epochs)
                    results[(latent_size, lamb, slices)] = [accuracy_max,epoch_max, conf_matrix_max, last_accuracy, last_epoch]
                    pbar.update(1)
                    joblib.dump(results, f'hypertuning_new_{epochs}.pkl')
                #print(f'latent_size: {latent_size}, lamb: {lamb}, slices: {slices}')
    
    #print(accuracy_max) 
    #print the keys and firs element of results
    for key, value in results.items():
        print(f"Key: {key}, Accuracy: {value[0]}, Epoch: {value[1]}")
                  
    #print(results)                   
if __name__ == '__main__':
    work()