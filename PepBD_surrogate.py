import numpy as np
import os
import copy
import time
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score
import matplotlib.pyplot as plt
import json
from sklearn.preprocessing import StandardScaler
import psutil  # Optional, for logging memory usage
import random
import math, tqdm, numpy as np

# Function to seed everything for reproducibility
def seed_everything(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    # If using multi-GPU
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

# Set the seed
seed = 42
seed_everything(seed)

# Define LSTMRegressionModel outside of the ScoreModel class
class LSTMRegressionModel(nn.Module):
    def __init__(self, input_dim, hidden_dim, num_layers, output_dim, dropout=0.1):
        super(LSTMRegressionModel, self).__init__()
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers

        # LSTM layer with dropout
        self.lstm = nn.LSTM(input_dim, hidden_dim, num_layers, dropout=dropout if num_layers > 1 else 0, batch_first=True)

        # Output layers
        self.fc = nn.Sequential(
            nn.Tanh(),
            nn.Linear(hidden_dim, output_dim)
        )

    def forward(self, x):
        # x shape: (batch_size, seq_len, input_dim)
        # Set initial hidden and cell states 
        h0 = torch.zeros(self.num_layers, x.size(0), self.hidden_dim).to(x.device)
        c0 = torch.zeros(self.num_layers, x.size(0), self.hidden_dim).to(x.device)

        # Forward propagate LSTM
        out, _ = self.lstm(x, (h0, c0))  # out: tensor of shape (batch_size, seq_len, hidden_dim)

        # Take the output from the last time step
        out = out[:, -1, :]  # (batch_size, hidden_dim)

        # Pass through output layers
        out = self.fc(out)  # (batch_size, output_dim)
        return out

class BiLSTMRegressionModel(nn.Module):
    def __init__(self, input_dim, hidden_dim, num_layers, output_dim, dropout=0.1):
        super(BiLSTMRegressionModel, self).__init__()
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        
        # Bidirectional LSTM layer
        self.lstm = nn.LSTM(
            input_dim, 
            hidden_dim // 2,  # Hidden dim is halved because bidirectional concatenates forward and backward
            num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0
        )
        
        # Output layers with dropout
        self.fc = nn.Sequential(
            nn.Tanh(),
            nn.Linear(hidden_dim, output_dim)
        )
    
    def forward(self, x):
        # x shape: (batch_size, seq_len, input_dim)
        # Initialize hidden and cell states
        h0 = torch.zeros(2 * self.num_layers, x.size(0), self.hidden_dim // 2).to(x.device)
        c0 = torch.zeros(2 * self.num_layers, x.size(0), self.hidden_dim // 2).to(x.device)
        
        # Forward propagate BiLSTM
        # out shape: (batch_size, seq_len, hidden_dim)
        out, _ = self.lstm(x, (h0, c0))
        
        # Concatenate forward and backward final hidden states
        out = out[:, -1, :]  # (batch_size, hidden_dim)
        
        # Pass through output layers
        out = self.fc(out)  # (batch_size, output_dim)
        return out

class GRURegressionModel(nn.Module):
    def __init__(self, input_dim, hidden_dim, num_layers, output_dim, dropout=0.1):
        super(GRURegressionModel, self).__init__()
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        # GRU layer with dropout
        self.gru = nn.GRU(input_dim, hidden_dim, num_layers, dropout=dropout if num_layers > 1 else 0, batch_first=True)
        
        # Output layers
        self.fc = nn.Sequential(
            nn.Tanh(),
            nn.Linear(hidden_dim, output_dim)
        )

    def forward(self, x):
        # x shape: (batch_size, seq_len, input_dim)
        # Initialize hidden state
        h0 = torch.zeros(self.num_layers, x.size(0), self.hidden_dim).to(x.device)
        # Forward propagate GRU
        out, _ = self.gru(x, h0)  # out: tensor of shape (batch_size, seq_len, hidden_dim)
        # Take the output from the last time step
        out = out[:, -1, :]
        # Pass through output layers
        out = self.fc(out)
        return out

class RNNRegressionModel(nn.Module):
    """
    Vanilla RNN model for regression tasks.
    
    This model uses a standard RNN architecture with similar structure to the LSTM and GRU models
    for consistency in comparison. It processes sequence data and outputs a single regression value.
    
    Parameters:
    - input_dim: Dimension of input features
    - hidden_dim: Dimension of hidden state
    - num_layers: Number of RNN layers
    - output_dim: Dimension of output (typically 1 for regression)
    - dropout: Dropout rate (applied between layers when num_layers > 1)
    """
    def __init__(self, input_dim, hidden_dim, num_layers, output_dim, dropout=0.1):
        super(RNNRegressionModel, self).__init__()
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        
        # Vanilla RNN layer with dropout
        self.rnn = nn.RNN(input_dim, hidden_dim, num_layers, dropout=dropout if num_layers > 1 else 0, batch_first=True)
        
        # Output layers
        self.fc = nn.Sequential(
            nn.Tanh(),
            nn.Linear(hidden_dim, output_dim)
        )

    def forward(self, x):
        # x shape: (batch_size, seq_len, input_dim)
        # Initialize hidden state
        h0 = torch.zeros(self.num_layers, x.size(0), self.hidden_dim).to(x.device)
        
        # Forward propagate RNN
        out, _ = self.rnn(x, h0)  # out: tensor of shape (batch_size, seq_len, hidden_dim)
        
        # Take the output from the last time step
        out = out[:, -1, :]
        
        # Pass through output layers
        out = self.fc(out)
        return out

class PositionalEncoding(nn.Module):
    def __init__(self, d_model, dropout=0.1, max_len=5000):
        super(PositionalEncoding, self).__init__()
        self.dropout = nn.Dropout(p=dropout)

        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)

        pe = pe.unsqueeze(0)  # shape: (1, max_len, d_model)
        self.register_buffer('pe', pe)

    def forward(self, x):
        # x shape: (batch_size, seq_len, d_model)
        seq_len = x.size(1)
        x = x + self.pe[:, :seq_len, :]
        return self.dropout(x)


class TransformerRegressionModel(nn.Module):
    def __init__(self, input_dim, num_heads=4, num_layers=2, hidden_dim=128, dropout=0.1, output_dim=1):
        super(TransformerRegressionModel, self).__init__()
        self.input_dim = input_dim
        self.d_model = hidden_dim
        self.num_layers = num_layers
        self.num_heads = num_heads

        # Project input to d_model dimension
        self.input_proj = nn.Linear(input_dim, hidden_dim)

        # Positional Encoding
        self.pos_encoder = PositionalEncoding(hidden_dim, dropout=dropout)

        # Create a Transformer Encoder
        encoder_layer = nn.TransformerEncoderLayer(d_model=hidden_dim, nhead=num_heads,
                                                   dim_feedforward=hidden_dim*4, dropout=dropout, batch_first=True)
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

        # Output regression head
        self.fc = nn.Sequential(
            nn.Tanh(),
            nn.Linear(hidden_dim, output_dim)
        )

    def forward(self, x):
        # x shape: (batch_size, seq_len, input_dim)
        x = self.input_proj(x)           # (batch_size, seq_len, d_model)
        x = self.pos_encoder(x)          # Apply positional encoding
        out = self.transformer_encoder(x) # (batch_size, seq_len, d_model)
        out = out[:, -1, :]              # Take the last time step
        out = self.fc(out)               # (batch_size, output_dim)
        return out


class ScoreModel:
    def __init__(self, session_name, model_type, epochs=50, learning_rate=0.001, batch_size=32,
                 device=None, hidden_dim=128, num_layers=2, seed=42, num_heads=4, n_samples=None, early_stopping_patience=10, dropout=0.1):
        """
        Initialize a ScoreModel for peptide scoring.
        
        Parameters:
        - session_name: Name of the training session
        - model_type: Type of model to use ('lstm', 'bilstm', 'gru', 'rnn', 'transformer')
        - epochs: Number of training epochs
        - learning_rate: Learning rate for optimizer
        - batch_size: Batch size for training
        - device: Device to use for training ('cpu' or 'cuda:n')
        - hidden_dim: Hidden dimension size for the model
        - num_layers: Number of layers in the model
        - seed: Random seed for reproducibility
        - num_heads: Number of attention heads (for transformer model)
        - n_samples: Number of samples in the dataset
        - early_stopping_patience: Number of epochs to wait before early stopping
        - dropout: Dropout rate for regularization
        """
        self.session_name = session_name
        self.model_type = model_type
        self.epochs = epochs
        self.learning_rate = learning_rate
        self.batch_size = batch_size
        self.seed = seed  # Added seed attribute
        self.n_samples = n_samples  # Added n_samples attribute
        self.early_stopping_patience = early_stopping_patience  # New: early stopping patience
        self.dropout = dropout
        self.num_heads = num_heads
        # Initialize the device
        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            self.device_ids = list(range(torch.cuda.device_count()))  # Use all available GPUs
        else:
            self.device = torch.device(device)
            self.device_ids = [int(device.split(':')[-1])]  # Assuming device is like 'cuda:0'

        # For reproducibility, it's recommended to use a single GPU
        if len(self.device_ids) > 1:
            print("Multiple GPUs detected. For full reproducibility, it's recommended to use a single GPU.")
            self.device_ids = [self.device_ids[0]]  # Use the first GPU

        # Initialize paths for saving
        self.base_path = os.path.join(os.getcwd(), 'ScoreModel_Results_onehot')
        self.model_key = self.get_parameters_key()
        self.session_path = os.path.join(self.base_path, self.session_name, self.model_key)
        self.model_dir = os.path.join(self.session_path, 'Trained_Models')
        self.fig_dir = os.path.join(self.session_path, 'Figures')
        self.log_dir = os.path.join(self.session_path, 'Logs')
        self.results_dir = os.path.join(self.session_path, 'Results')

        # Create directories if they don't exist
        os.makedirs(self.model_dir, exist_ok=True)
        os.makedirs(self.fig_dir, exist_ok=True)
        os.makedirs(self.log_dir, exist_ok=True)
        os.makedirs(self.results_dir, exist_ok=True)

        self.train_losses = []
        self.val_losses = []
        self.n_trainable_parameters = None
        self.model = None  # Initialize the model attribute
        self.input_dim = None  # Initialize input_dim
        self.hidden_dim = hidden_dim  # Initialize hidden_dim
        self.num_layers = num_layers  # Initialize num_layers
        self.Y_scaler = None  # For normalizing Y values

        # Initialize R² and Adjusted R² attributes
        self.r2_train = None
        self.adj_r2_train = None
        self.r2_val = None
        self.adj_r2_val = None

    def get_parameters_key(self):
        """
        Create a unique key string based on the model parameters.
        """
        params = {
            'model_type': self.model_type,
            'epochs': self.epochs,
            'learning_rate': self.learning_rate,
            'batch_size': self.batch_size,
            'n_samples': self.n_samples,  # Include n_samples in the key
            'early_stopping_patience': self.early_stopping_patience  # Include early_stopping_patience in the key
        }
        key = '_'.join(f"{k}-{v}" for k, v in params.items())
        return key

    def train(self, Z_train, Z_val, Y_train, Y_val):
        """
        Train the model with pre-split training and validation data.
        
        Parameters:
        - Z_train: Training input data
        - Z_val: Validation input data
        - Y_train: Training target values
        - Y_val: Validation target values
        """
        self.start_time = time.time()
        print('Training input shape:', Z_train.shape)
        print('Validation input shape:', Z_val.shape)
        print('Training output shape:', Y_train.shape)
        print('Validation output shape:', Y_val.shape)

        # Update n_samples based on the input data if not provided
        if self.n_samples is None:
            self.n_samples = Z_train.shape[0] + Z_val.shape[0]

        # Normalize Y values using StandardScaler
        self.Y_scaler = StandardScaler()
        Y_train_norm = self.Y_scaler.fit_transform(Y_train.reshape(-1, 1)).flatten()
        Y_val_norm = self.Y_scaler.transform(Y_val.reshape(-1, 1)).flatten()

        # Get the dimensions
        _, seq_len, R = Z_train.shape
        input_dim = R  # Each feature vector size
        self.input_dim = input_dim

        # Initialize the model based on model_type
        if self.model_type == 'lstm':
            # Create LSTM model using PyTorch
            device = self.device
            print(f"Using device: {device}")
            torch.cuda.empty_cache()

            hidden_dim = self.hidden_dim
            num_layers = self.num_layers
            output_dim = 1

            model = LSTMRegressionModel(input_dim, hidden_dim, num_layers, output_dim, dropout=self.dropout)
            if len(self.device_ids) > 1:
                model = nn.DataParallel(model, device_ids=self.device_ids)
            model = model.to(device)

        elif self.model_type == 'bilstm':
            # Create BiLSTM model using PyTorch
            device = self.device
            print(f"Using device: {device}")
            torch.cuda.empty_cache()

            hidden_dim = self.hidden_dim
            num_layers = self.num_layers
            output_dim = 1

            model = BiLSTMRegressionModel(input_dim, hidden_dim, num_layers, output_dim, dropout=self.dropout)
            if len(self.device_ids) > 1:
                model = nn.DataParallel(model, device_ids=self.device_ids)
            model = model.to(device)

        elif self.model_type == 'transformer':
            # Create Transformer model
            device = self.device
            print(f"Using device: {device}")
            torch.cuda.empty_cache()

            hidden_dim = self.hidden_dim
            num_layers = self.num_layers
            output_dim = 1
            num_heads = self.num_heads  # Example number of heads

            model = TransformerRegressionModel(input_dim, num_heads=num_heads, num_layers=num_layers, hidden_dim=hidden_dim, output_dim=output_dim, dropout=self.dropout)
            if len(self.device_ids) > 1:
                model = nn.DataParallel(model, device_ids=self.device_ids)
            model = model.to(device)

        elif self.model_type == 'gru':
            # Create GRU model with similar architecture to LSTM
            device = self.device
            print(f"Using device: {device}")
            torch.cuda.empty_cache()

            hidden_dim = self.hidden_dim
            num_layers = self.num_layers
            output_dim = 1

            model = GRURegressionModel(input_dim, hidden_dim, num_layers, output_dim, dropout=self.dropout)
            if len(self.device_ids) > 1:
                model = nn.DataParallel(model, device_ids=self.device_ids)
            model = model.to(device)

        elif self.model_type == 'rnn':
            # Create RNN model with similar architecture to LSTM
            device = self.device
            print(f"Using device: {device}")
            torch.cuda.empty_cache()

            hidden_dim = self.hidden_dim
            num_layers = self.num_layers
            output_dim = 1

            model = RNNRegressionModel(input_dim, hidden_dim, num_layers, output_dim, dropout=self.dropout)
            if len(self.device_ids) > 1:
                model = nn.DataParallel(model, device_ids=self.device_ids)
            model = model.to(device)

        else:
            raise ValueError(f"Unsupported model_type: {self.model_type}")

        # Use AdamW as optimizer
        optimizer = optim.AdamW(model.parameters(), lr=self.learning_rate)
        criterion = nn.MSELoss()

        # Convert data to PyTorch tensors
        Z_train_tensor = torch.tensor(Z_train, dtype=torch.float32)
        Y_train_tensor = torch.tensor(Y_train_norm, dtype=torch.float32)
        Z_val_tensor = torch.tensor(Z_val, dtype=torch.float32)
        Y_val_tensor = torch.tensor(Y_val_norm, dtype=torch.float32)

        # Create a generator for DataLoader shuffling
        g = torch.Generator()
        g.manual_seed(self.seed)

        # Function to initialize each worker with a seed
        def worker_init_fn(worker_id):
            worker_seed = self.seed + worker_id
            np.random.seed(worker_seed)
            random.seed(worker_seed)
            torch.manual_seed(worker_seed)

        # Create TensorDatasets
        train_dataset = TensorDataset(Z_train_tensor, Y_train_tensor)
        val_dataset = TensorDataset(Z_val_tensor, Y_val_tensor)

        # Create DataLoaders
        train_loader = DataLoader(
            train_dataset, batch_size=self.batch_size, shuffle=True,
            num_workers=8, pin_memory=True, worker_init_fn=worker_init_fn, generator=g
        )
        val_loader = DataLoader(
            val_dataset, batch_size=self.batch_size, shuffle=False,
            num_workers=8, pin_memory=True, worker_init_fn=worker_init_fn, generator=g
        )

        train_losses = []
        val_losses = []

        scaler = torch.cuda.amp.GradScaler()  # For mixed precision training

        # Initialize early stopping variables
        best_val_loss = float('inf')
        patience_counter = 0
        best_model_state = None

        # Create progress bar for epochs
        epoch_pbar = tqdm.tqdm(range(self.epochs), desc='Training Progress', position=0)
        for epoch in epoch_pbar:
            model.train()
            epoch_train_loss = 0.0
            # Create progress bar for training batches
            train_pbar = tqdm.tqdm(train_loader, desc=f'Training Epoch {epoch+1}', position=1, leave=False)
            for batch_X, batch_Y in train_pbar:
                # Move batch to device
                batch_X = batch_X.to(device, non_blocking=True)
                batch_Y = batch_Y.to(device, non_blocking=True)

                optimizer.zero_grad()
                with torch.cuda.amp.autocast():
                    outputs = model(batch_X).squeeze()
                    loss = criterion(outputs, batch_Y)
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()

                epoch_train_loss += loss.item() * batch_X.size(0)  # Multiply by batch size
                train_pbar.set_postfix({'batch_loss': f'{loss.item():.4f}'})

            # Calculate average training loss for the epoch
            avg_train_loss = epoch_train_loss / len(train_loader.dataset)

            # Validation phase
            model.eval()
            epoch_val_loss = 0.0
            with torch.no_grad():
                # Create progress bar for validation batches
                val_pbar = tqdm.tqdm(val_loader, desc=f'Validation Epoch {epoch+1}', position=1, leave=False)
                for batch_X, batch_Y in val_pbar:
                    batch_X = batch_X.to(device, non_blocking=True)
                    batch_Y = batch_Y.to(device, non_blocking=True)
                    with torch.cuda.amp.autocast():
                        val_outputs = model(batch_X).squeeze()
                        val_loss = criterion(val_outputs, batch_Y)
                    epoch_val_loss += val_loss.item() * batch_X.size(0)  # Multiply by batch size
                    val_pbar.set_postfix({'batch_loss': f'{val_loss.item():.4f}'})

            # Calculate average validation loss for the epoch
            avg_val_loss = epoch_val_loss / len(val_loader.dataset)

            train_losses.append(avg_train_loss)
            val_losses.append(avg_val_loss)

            epoch_pbar.set_postfix({'train_loss': f'{avg_train_loss:.4f}', 'val_loss': f'{avg_val_loss:.4f}'})
            train_pbar.close()
            val_pbar.close()

            # Early stopping check
            if avg_val_loss < best_val_loss:
                best_val_loss = avg_val_loss
                patience_counter = 0
                best_model_state = copy.deepcopy(model.state_dict())
            else:
                patience_counter += 1

            if patience_counter >= self.early_stopping_patience:
                print(f'Early stopping: Validation loss did not improve for {self.early_stopping_patience} epochs.')
                break

        epoch_pbar.close()

        # Load best model state if early stopping triggered
        if best_model_state is not None:
            if isinstance(model, nn.DataParallel):
                model.module.load_state_dict(best_model_state)
            else:
                model.load_state_dict(best_model_state)

        self.train_losses = train_losses
        self.val_losses = val_losses
        self.n_trainable_parameters = sum(p.numel() for p in model.parameters() if p.requires_grad)
        self.model = model

        # Get predictions on training set
        model.eval()
        train_predictions_norm = []
        train_targets_norm = []
        with torch.no_grad():
            train_pred_pbar = tqdm.tqdm(train_loader, desc='Getting Training Predictions', position=0)
            for batch_X, batch_Y in train_pred_pbar:
                batch_X = batch_X.to(device)
                outputs = model(batch_X)
                train_predictions_norm.extend(outputs.squeeze(-1).cpu().numpy())
                train_targets_norm.extend(batch_Y.cpu().numpy())
            train_pred_pbar.close()

        # Get predictions on validation set
        val_predictions_norm = []
        val_targets_norm = []
        with torch.no_grad():
            val_pred_pbar = tqdm.tqdm(val_loader, desc='Getting Validation Predictions', position=0)
            for batch_X, batch_Y in val_pred_pbar:
                batch_X = batch_X.to(device)
                outputs = model(batch_X)
                val_predictions_norm.extend(outputs.squeeze(-1).cpu().numpy())
                val_targets_norm.extend(batch_Y.cpu().numpy())
            val_pred_pbar.close()

        train_predictions_norm = np.array(train_predictions_norm)
        val_predictions_norm = np.array(val_predictions_norm)
        Y_train_norm = np.array(train_targets_norm)
        Y_val_norm = np.array(val_targets_norm)

        # Calculate R² and Adjusted R² on normalized data
        self.r2_train = r2_score(Y_train_norm, train_predictions_norm)
        self.r2_val = r2_score(Y_val_norm, val_predictions_norm)

        p = self.n_trainable_parameters if self.n_trainable_parameters else 0
        n_train = len(Y_train_norm)
        n_val = len(Y_val_norm)

        if p == 0:
            print("No trainable parameters found. Adjusted R² will not be calculated.")
            self.adj_r2_train = self.r2_train
            self.adj_r2_val = self.r2_val
        else:
            print(f"Number of trainable parameters: {p}")
            print(f"Number of training samples: {n_train}")
            print(f"Number of validation samples: {n_val}")

            # Calculate Adjusted R² if possible
            if n_train > p + 1:
                self.adj_r2_train = 1 - ((1 - self.r2_train) * (n_train - 1) / (n_train - p - 1))
            else:
                self.adj_r2_train = self.r2_train
                print("Insufficient training samples for Adjusted R² calculation.")

            if n_val > p + 1:
                self.adj_r2_val = 1 - ((1 - self.r2_val) * (n_val - 1) / (n_val - p - 1))
            else:
                self.adj_r2_val = self.r2_val
                print("Insufficient validation samples for Adjusted R² calculation.")

        # Rescale predictions back to original scale
        self.train_predictions = self.Y_scaler.inverse_transform(train_predictions_norm.reshape(-1, 1)).flatten()
        self.val_predictions = self.Y_scaler.inverse_transform(val_predictions_norm.reshape(-1, 1)).flatten()

        # Rescale Y_train and Y_val back to original scale
        Y_train_original = self.Y_scaler.inverse_transform(Y_train_norm.reshape(-1, 1)).flatten()
        Y_val_original = self.Y_scaler.inverse_transform(Y_val_norm.reshape(-1, 1)).flatten()

        # Save the model, plots, and logs
        self.plot_losses()
        self.plot_score(Y_train_original, self.train_predictions, Y_val_original, self.val_predictions)
        self.save_model()
        self.save_logs()
         # Save the losses to files
        train_losses_path = os.path.join(self.results_dir, 'train_losses.npy')
        val_losses_path = os.path.join(self.results_dir, 'val_losses.npy')
        np.save(train_losses_path, np.array(self.train_losses))
        np.save(val_losses_path, np.array(self.val_losses))
        print(f"Training and validation losses saved to {self.results_dir}")

        # Save predictions and true values for both training and validation sets
        train_y_true_path = os.path.join(self.results_dir, 'train_y_true.npy')
        train_y_pred_path = os.path.join(self.results_dir, 'train_y_pred.npy')
        val_y_true_path = os.path.join(self.results_dir, 'val_y_true.npy')
        val_y_pred_path = os.path.join(self.results_dir, 'val_y_pred.npy')

        np.save(train_y_true_path, Y_train_original)
        np.save(train_y_pred_path, self.train_predictions)
        np.save(val_y_true_path, Y_val_original)
        np.save(val_y_pred_path, self.val_predictions)
        print(f"Training and validation predictions saved to {self.results_dir}")

        return self.model

    def save_model(self):
        """
        Save the trained model and model_type to disk.
        """
        # Save model_type and other info
        model_info = {
            'model_type': self.model_type,
            'input_dim': self.input_dim,
            'hidden_dim': self.hidden_dim,
            'num_layers': self.num_layers,
            'n_trainable_parameters': self.n_trainable_parameters,
            'r2_train': self.r2_train,
            'adj_r2_train': self.adj_r2_train,
            'r2_val': self.r2_val,
            'adj_r2_val': self.adj_r2_val,
            'n_samples': self.n_samples,  # Added n_samples to model_info
            'early_stopping_patience': self.early_stopping_patience  # Added early_stopping_patience to model_info
        }
        info_path = os.path.join(self.model_dir, 'model_info.json')
        with open(info_path, 'w') as f:
            json.dump(model_info, f)
        print(f"Model info saved to {info_path}")

        # Save Y_scaler
        if self.Y_scaler is not None:
            y_scaler_path = os.path.join(self.model_dir, 'y_scaler.pth')
            torch.save(self.Y_scaler, y_scaler_path)
            print(f"Y scaler saved to {y_scaler_path}")

        # Save model
        model_path = os.path.join(self.model_dir, 'model.pth')
        if isinstance(self.model, nn.DataParallel):
            torch.save(self.model.module.state_dict(), model_path)
        else:
            torch.save(self.model.state_dict(), model_path)
        print(f"Model saved to {model_path}")

    def load_model(self, model_dir=None):
        """
        Load a saved model and model_type from disk.

        Parameters:
        - model_dir: The directory where the model and related files are stored.
                     If None, uses self.model_dir.
        """
        if model_dir is None:
            model_dir = self.model_dir

        # Load model_type and other info from the JSON file
        info_path = os.path.join(model_dir, 'model_info.json')
        if os.path.exists(info_path):
            with open(info_path, 'r') as f:
                model_info = json.load(f)
                self.model_type = model_info['model_type']
                self.input_dim = model_info.get('input_dim', None)
                self.hidden_dim = model_info.get('hidden_dim', None)
                self.num_layers = model_info.get('num_layers', None)
                self.n_trainable_parameters = model_info.get('n_trainable_parameters', 0)
                self.r2_train = model_info.get('r2_train', None)
                self.adj_r2_train = model_info.get('adj_r2_train', None)
                self.r2_val = model_info.get('r2_val', None)
                self.adj_r2_val = model_info.get('adj_r2_val', None)
                self.n_samples = model_info.get('n_samples', None)  # Load n_samples
                self.early_stopping_patience = model_info.get('early_stopping_patience', 10)  # Load early_stopping_patience
            print(f"Model type '{self.model_type}' loaded from {info_path}")
        else:
            print(f"Model info file {info_path} not found.")
            return None

        # Load Y_scaler
        y_scaler_path = os.path.join(model_dir, 'y_scaler.pth')
        if os.path.exists(y_scaler_path):
            self.Y_scaler = torch.load(y_scaler_path)
            print(f"Y scaler loaded from {y_scaler_path}")
        else:
            print(f"Y scaler file {y_scaler_path} not found.")
            self.Y_scaler = None

        model_path = os.path.join(model_dir, 'model.pth')
        device = self.device
        if self.input_dim is None or self.hidden_dim is None or self.num_layers is None:
            print("Model dimensions are not specified in model info.")
            return None

        if os.path.exists(model_path):
            if self.model_type == 'lstm':
                model = LSTMRegressionModel(self.input_dim, self.hidden_dim, self.num_layers, output_dim=1)
            elif self.model_type == 'bilstm':
                model = BiLSTMRegressionModel(self.input_dim, self.hidden_dim, self.num_layers, output_dim=1, dropout=0.1)
            elif self.model_type == 'transformer':
                # Defaults for transformer loading (assuming the same hyperparams)
                model = TransformerRegressionModel(self.input_dim, num_heads=4, num_layers=self.num_layers, hidden_dim=self.hidden_dim, output_dim=1)
            elif self.model_type == 'gru':
                model = GRURegressionModel(self.input_dim, self.hidden_dim, self.num_layers, output_dim=1, dropout=0.1)
            elif self.model_type == 'rnn':
                model = RNNRegressionModel(self.input_dim, self.hidden_dim, self.num_layers, output_dim=1, dropout=0.1)
            else:
                raise ValueError(f"Unsupported model_type: {self.model_type}")

            if len(self.device_ids) > 1:
                model = nn.DataParallel(model, device_ids=self.device_ids)
            model = model.to(device)
            model.load_state_dict(torch.load(model_path, map_location=device))
            model.eval()
            self.model = model
            print(f"Model loaded from {model_path}")
        else:
            print(f"Model file {model_path} not found.")
            return None

    def predict(self, Z_new):
        """
        Predict the score for new peptide embeddings.

        Parameters:
        - Z_new: The new peptide embeddings to predict scores for.
                 Expected shape: (n_samples, seq_len, R)

        Returns:
        - predictions: The predicted scores.
        """
        device = self.device
        Z_new_tensor = torch.tensor(Z_new, dtype=torch.float32).to(device)
        
        # Ensure the model is in eval mode
        self.model.eval()
        
        predictions = []
        with torch.no_grad():
            # Process in batches
            batch_size = self.batch_size if hasattr(self, 'batch_size') else 32
            
            # Handle both batched and unbatched inputs
            if len(Z_new_tensor.shape) == 2:
                Z_new_tensor = Z_new_tensor.unsqueeze(0)  # Add batch dimension
                
            for i in range(0, Z_new_tensor.size(0), batch_size):
                batch_X = Z_new_tensor[i:i+batch_size]
                outputs = self.model(batch_X)
                predictions.extend(outputs.squeeze(-1).cpu().numpy())
                
        predictions = np.array(predictions)

        # Rescale predictions back to original scale
        if self.Y_scaler is not None:
            predictions = self.Y_scaler.inverse_transform(predictions.reshape(-1, 1)).flatten()

        return predictions

    def plot_losses(self):
        """
        Plot and save the training and validation losses.
        """
        if self.train_losses and self.val_losses:
            fig, ax = plt.subplots(figsize=(10, 6))
            title_fontsize = 20
            label_fontsize = 16
            tick_labelsize = 14

            ax.set_title('RMSE Loss Plot', fontweight='bold', fontsize=title_fontsize)

            x = range(1, len(self.train_losses) + 1)
            train_rmse = np.sqrt(self.train_losses)
            val_rmse = np.sqrt(self.val_losses)

            ax.plot(x, train_rmse, '-', color='#FE4365', label='Training RMSE')
            ax.plot(x, val_rmse, '-', color='k', label='Validation RMSE')
            ax.set_xlim([0.5, len(self.train_losses) + 0.5])

            ax.set_ylabel('RMSE Loss', fontweight='bold', fontsize=label_fontsize)
            ax.set_xlabel('Epoch', fontweight='bold', fontsize=label_fontsize)
            ax.tick_params(axis='both', which='major', labelsize=tick_labelsize)
            ax.spines['right'].set_visible(False)
            ax.spines['top'].set_visible(False)
            plt.legend(loc='best')

            # Find the epoch with minimum validation RMSE
            best_epoch = np.argmin(val_rmse) + 1
            min_val_rmse = np.min(val_rmse)
            plt.text(0.5, 0.95, f'Best epoch: {best_epoch}, Val RMSE: {min_val_rmse:.4f}',
                     transform=ax.transAxes, ha='center', va='top', fontsize=label_fontsize)

            # Save the plot
            filename = os.path.join(self.fig_dir, 'rmse_loss_plot.png')
            plt.savefig(filename, bbox_inches='tight')
            plt.close()
            print(f"Loss plot saved to {filename}")
        else:
            print("Training losses not available. Loss plot will not be generated.")


    def plot_score(self, y_train_true, y_train_pred, y_val_true, y_val_pred):
        """
        Plot and save the actual vs. predicted scores for training and validation sets.
        Enhanced with R² values and improved aesthetics.
        """
        y_train_true = np.array(y_train_true)
        y_train_pred = np.array(y_train_pred)
        y_val_true = np.array(y_val_true)
        y_val_pred = np.array(y_val_pred)

        # Create subplots
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(20, 10))

        # Use default style to keep background white
        plt.style.use('default')

        # Increase font sizes
        title_fontsize = 24
        label_fontsize = 20
        tick_labelsize = 16

        # Training set plot
        ax1.scatter(y_train_pred, y_train_true, alpha=0.6, edgecolors='w', s=80, color='#1f77b4')
        min_val_train = min(y_train_pred.min(), y_train_true.min())
        max_val_train = max(y_train_pred.max(), y_train_true.max())
        ax1.plot([min_val_train, max_val_train], [min_val_train, max_val_train],
                 'r--', lw=2, label='Ideal Fit')
        ax1.set_xlabel('Predicted Score', fontweight='bold', fontsize=label_fontsize)
        ax1.set_ylabel('Actual Score', fontweight='bold', fontsize=label_fontsize)
        ax1.set_title('Training Set: Actual vs Predicted Scores',
                      fontweight='bold', fontsize=title_fontsize)
        ax1.tick_params(axis='both', which='major', labelsize=tick_labelsize)
        ax1.text(0.05, 0.95, f'$R^2$ = {self.r2_train:.4f}', transform=ax1.transAxes,
                 fontsize=label_fontsize, verticalalignment='top',
                 bbox=dict(boxstyle='round', facecolor='white', alpha=0.5))

        # Validation set plot
        ax2.scatter(y_val_pred, y_val_true, alpha=0.6, edgecolors='w', s=80, color='#ff7f0e')
        min_val_val = min(y_val_pred.min(), y_val_true.min())
        max_val_val = max(y_val_pred.max(), y_val_true.max())
        ax2.plot([min_val_val, max_val_val], [min_val_val, max_val_val],
                 'r--', lw=2, label='Ideal Fit')
        ax2.set_xlabel('Predicted Score', fontweight='bold', fontsize=label_fontsize)
        ax2.set_ylabel('Actual Score', fontweight='bold', fontsize=label_fontsize)
        ax2.set_title('Validation Set: Actual vs Predicted Scores',
                      fontweight='bold', fontsize=title_fontsize)
        ax2.tick_params(axis='both', which='major', labelsize=tick_labelsize)
        ax2.text(0.05, 0.95, f'$R^2$ = {self.r2_val:.4f}', transform=ax2.transAxes,
                 fontsize=label_fontsize, verticalalignment='top',
                 bbox=dict(boxstyle='round', facecolor='white', alpha=0.5))

        # Adjust layout and add grid
        plt.tight_layout()
        ax1.grid(True, which='both', linestyle='--', linewidth=0.5)
        ax2.grid(True, which='both', linestyle='--', linewidth=0.5)

        # Save the figure
        filename = os.path.join(self.fig_dir, 'score_plot.png')
        plt.savefig(filename, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"Score plot saved to {filename}")

        # Print and save R-squared values
        print(f"R² (Training): {self.r2_train:.4f}")
        print(f"R² (Validation): {self.r2_val:.4f}")

        r2_filename = os.path.join(self.results_dir, 'r2_scores.txt')
        with open(r2_filename, 'w', encoding='utf-8') as f:
            f.write(f"R² (Training): {self.r2_train:.4f}\n")
            f.write(f"R² (Validation): {self.r2_val:.4f}\n")
        print(f"R-squared scores saved to {r2_filename}")

    def save_logs(self):
        """
        Save training logs to a file.
        """
        log_filename = os.path.join(self.log_dir, 'training_log.txt')
        total_training_time = time.time() - self.start_time
        process = psutil.Process(os.getpid())
        memory_usage = process.memory_info().rss / 1024 / 1024  # Convert to MB

        with open(log_filename, 'w', encoding='utf-8') as f:
            f.write(f"Session Name: {self.session_name}\n")
            f.write(f"Model Key: {self.model_key}\n")
            f.write(f"Model Type: {self.model_type}\n")
            f.write(f"Total Training Time: {total_training_time:.2f} seconds\n")
            f.write(f"Memory Usage: {memory_usage:.2f} MB\n")
            f.write(f"Number of Samples: {self.n_samples}\n")  # Include n_samples in logs
            f.write(f"Number of Trainable Parameters: {self.n_trainable_parameters}\n")
            f.write(f"R² (Training): {self.r2_train:.4f}\n")
            f.write(f"Adjusted R² (Training): {self.adj_r2_train:.4f}\n")
            f.write(f"R² (Validation): {self.r2_val:.4f}\n")
            f.write(f"Adjusted R² (Validation): {self.adj_r2_val:.4f}\n")

        print(f"Training logs saved to {log_filename}")

    def forward_with_grad(self, embeddings):
        """
        Forward pass with gradient calculation
        """
        embeddings_tensor = torch.tensor(embeddings, dtype=torch.float32, requires_grad=True)
        embeddings_tensor = embeddings_tensor.to(self.device)
        
        # Forward pass through the model
        output = self.model(embeddings_tensor)
        return output, embeddings_tensor
        
    def extract_embeddings(self, sequences):
        """
        Extract embeddings from the model before the final linear layer
        
        Parameters:
        - sequences: Numpy array of one-hot encoded sequences
        
        Returns:
        - Numpy array of embeddings from the model
        """
        # Set model to eval mode
        self.model.eval()
        
        # Convert to PyTorch tensor
        sequences_tensor = torch.tensor(sequences, dtype=torch.float32).to(self.device)
        
        # Create a DataLoader for batched processing
        dataset = TensorDataset(sequences_tensor)
        dataloader = DataLoader(dataset, batch_size=32, shuffle=False)
        
        embeddings_list = []
        
        with torch.no_grad():
            for batch in dataloader:
                batch_sequences = batch[0]
                
                # Process based on model type
                if self.model_type in ['lstm', 'bilstm', 'gru', 'rnn']:
                    # For recurrent models, get last hidden state
                    if isinstance(self.model, nn.DataParallel):
                        model = self.model.module
                    else:
                        model = self.model
                    
                    # Set initial hidden (and cell) states
                    batch_size = batch_sequences.size(0)
                    if self.model_type == 'lstm':
                        h0 = torch.zeros(model.num_layers, batch_size, model.hidden_dim).to(self.device)
                        c0 = torch.zeros(model.num_layers, batch_size, model.hidden_dim).to(self.device)
                        output, _ = model.lstm(batch_sequences, (h0, c0))
                    elif self.model_type == 'bilstm':
                        h0 = torch.zeros(2 * model.num_layers, batch_size, model.hidden_dim).to(self.device)
                        c0 = torch.zeros(2 * model.num_layers, batch_size, model.hidden_dim).to(self.device)
                        output, _ = model.lstm(batch_sequences, (h0, c0))
                    elif self.model_type == 'gru':
                        h0 = torch.zeros(model.num_layers, batch_size, model.hidden_dim).to(self.device)
                        output, _ = model.gru(batch_sequences, h0)
                    elif self.model_type == 'rnn':
                        h0 = torch.zeros(model.num_layers, batch_size, model.hidden_dim).to(self.device)
                        output, _ = model.rnn(batch_sequences, h0)
                    
                    # Take the last output
                    embeddings = output[:, -1, :]
                
                elif self.model_type == 'transformer':
                    # For transformer, get output before final linear layer
                    if isinstance(self.model, nn.DataParallel):
                        model = self.model.module
                    else:
                        model = self.model
                    
                    # Apply positional encoding and transformer encoder
                    output = model.pos_encoder(batch_sequences)
                    output = model.transformer_encoder(output)
                    # Take the embedding from the first position
                    embeddings = output[:, 0, :]
                
                else:
                    raise ValueError(f"Embedding extraction not implemented for model type: {self.model_type}")
                
                embeddings_list.append(embeddings.cpu().numpy())
        
        return np.vstack(embeddings_list)
