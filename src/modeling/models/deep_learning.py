"""
Deep Learning Models for Outbreak Prediction
Includes LSTM, GRU, Transformer, and TCN architectures
"""

import numpy as np
import pandas as pd
import logging
from typing import Tuple, Optional
import joblib

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import StandardScaler

from ..config import MODEL_CONFIG, ARTIFACTS_DIR

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class TimeSeriesDataset(Dataset):
    """PyTorch Dataset for time series outbreak data"""
    
    def __init__(self, X, y, sequence_length=12):
        """
        Args:
            X: Features (n_samples, n_features)
            y: Targets (n_samples,)
            sequence_length: Number of time steps to look back
        """
        # Make copies to ensure arrays are writable
        X_copy = np.array(X, copy=True)
        y_copy = np.array(y, copy=True)
        
        self.X = torch.FloatTensor(X_copy)
        self.y = torch.FloatTensor(y_copy)
        self.sequence_length = sequence_length
        
    def __len__(self):
        return len(self.X) - self.sequence_length + 1
    
    def __getitem__(self, idx):
        # Get sequence of length sequence_length
        X_seq = self.X[idx:idx + self.sequence_length]
        y_target = self.y[idx + self.sequence_length - 1]  # Predict last time step
        
        return X_seq, y_target


class LSTMClassifier(nn.Module):
    """LSTM-based outbreak classifier"""
    
    def __init__(self, input_size, hidden_size=128, num_layers=3, dropout=0.3):
        super(LSTMClassifier, self).__init__()
        
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        
        # LSTM layers
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=dropout if num_layers > 1 else 0,
            batch_first=True,
            bidirectional=True  # Bidirectional for better context
        )
        
        # Attention mechanism
        self.attention = nn.MultiheadAttention(
            embed_dim=hidden_size * 2,  # *2 for bidirectional
            num_heads=4,
            dropout=dropout,
            batch_first=True
        )
        
        # Fully connected layers
        self.fc1 = nn.Linear(hidden_size * 2, 64)
        self.fc2 = nn.Linear(64, 32)
        self.fc3 = nn.Linear(32, 1)
        
        self.dropout = nn.Dropout(dropout)
        self.relu = nn.ReLU()
        self.sigmoid = nn.Sigmoid()
        
    def forward(self, x):
        # LSTM
        lstm_out, _ = self.lstm(x)  # (batch, seq, hidden*2)
        
        # Attention
        attn_out, _ = self.attention(lstm_out, lstm_out, lstm_out)
        
        # Take last time step
        last_hidden = attn_out[:, -1, :]  # (batch, hidden*2)
        
        # Fully connected
        out = self.relu(self.fc1(last_hidden))
        out = self.dropout(out)
        out = self.relu(self.fc2(out))
        out = self.dropout(out)
        out = self.sigmoid(self.fc3(out))
        
        return out.squeeze()


class TransformerClassifier(nn.Module):
    """Transformer-based outbreak classifier"""
    
    def __init__(self, input_size, d_model=128, nhead=8, num_layers=4, dropout=0.3):
        super(TransformerClassifier, self).__init__()
        
        # Input projection
        self.input_projection = nn.Linear(input_size, d_model)
        
        # Positional encoding
        self.pos_encoder = PositionalEncoding(d_model, dropout)
        
        # Transformer encoder
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=d_model * 4,
            dropout=dropout,
            batch_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        
        # Output layers
        self.fc1 = nn.Linear(d_model, 64)
        self.fc2 = nn.Linear(64, 1)
        
        self.dropout = nn.Dropout(dropout)
        self.relu = nn.ReLU()
        self.sigmoid = nn.Sigmoid()
        
    def forward(self, x):
        # Project input
        x = self.input_projection(x)  # (batch, seq, d_model)
        
        # Add positional encoding
        x = self.pos_encoder(x)
        
        # Transformer
        x = self.transformer(x)  # (batch, seq, d_model)
        
        # Global average pooling
        x = x.mean(dim=1)  # (batch, d_model)
        
        # Output
        out = self.relu(self.fc1(x))
        out = self.dropout(out)
        out = self.sigmoid(self.fc2(out))
        
        return out.squeeze()


class PositionalEncoding(nn.Module):
    """Positional encoding for Transformer"""
    
    def __init__(self, d_model, dropout=0.1, max_len=5000):
        super(PositionalEncoding, self).__init__()
        self.dropout = nn.Dropout(p=dropout)
        
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-np.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)
        self.register_buffer('pe', pe)
        
    def forward(self, x):
        x = x + self.pe[:, :x.size(1), :]
        return self.dropout(x)


class TCNClassifier(nn.Module):
    """Temporal Convolutional Network for outbreak prediction"""
    
    def __init__(self, input_size, num_channels=[64, 128, 256], kernel_size=3, dropout=0.3):
        super(TCNClassifier, self).__init__()
        
        layers = []
        num_levels = len(num_channels)
        
        for i in range(num_levels):
            dilation_size = 2 ** i
            in_channels = input_size if i == 0 else num_channels[i-1]
            out_channels = num_channels[i]
            
            layers += [
                nn.Conv1d(
                    in_channels, out_channels, kernel_size,
                    padding=(kernel_size-1) * dilation_size,
                    dilation=dilation_size
                ),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.BatchNorm1d(out_channels)
            ]
        
        self.tcn = nn.Sequential(*layers)
        
        # Output layers
        self.fc1 = nn.Linear(num_channels[-1], 64)
        self.fc2 = nn.Linear(64, 1)
        self.dropout = nn.Dropout(dropout)
        self.relu = nn.ReLU()
        self.sigmoid = nn.Sigmoid()
        
    def forward(self, x):
        # TCN expects (batch, channels, seq_len)
        x = x.transpose(1, 2)  # (batch, features, seq_len)
        
        # TCN
        x = self.tcn(x)  # (batch, channels, seq_len)
        
        # Global average pooling
        x = x.mean(dim=2)  # (batch, channels)
        
        # Output
        out = self.relu(self.fc1(x))
        out = self.dropout(out)
        out = self.sigmoid(self.fc2(out))
        
        return out.squeeze()


class DeepLearningClassifier:
    """Wrapper for deep learning models"""
    
    def __init__(self, model_type='lstm', sequence_length=12, input_size=None, device=None):
        """
        Args:
            model_type: 'lstm', 'transformer', or 'tcn'
            sequence_length: Number of time steps to look back
            input_size: Number of input features (optional, inferred during training)
            device: 'cuda' or 'cpu'
        """
        self.model_type = model_type
        self.sequence_length = sequence_length
        self.input_size = input_size
        self.device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
        self.model = None
        self.scaler = StandardScaler()
        
        logger.info(f"Using device: {self.device}")
        
    def train(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: Optional[np.ndarray] = None,
        y_val: Optional[np.ndarray] = None,
        epochs: int = 100,
        batch_size: int = 256,
        learning_rate: float = 0.001
    ):
        """Train deep learning model"""
        logger.info(f"Training {self.model_type.upper()} model...")
        
        # Scale features
        X_train_scaled = self.scaler.fit_transform(X_train)
        if X_val is not None:
            X_val_scaled = self.scaler.transform(X_val)
        
        # Create datasets
        train_dataset = TimeSeriesDataset(X_train_scaled, y_train, self.sequence_length)
        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
        
        if X_val is not None:
            val_dataset = TimeSeriesDataset(X_val_scaled, y_val, self.sequence_length)
            val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
        
        # Initialize model
        input_size = X_train.shape[1]
        
        if self.model_type == 'lstm':
            self.model = LSTMClassifier(input_size, hidden_size=128, num_layers=3)
        elif self.model_type == 'transformer':
            self.model = TransformerClassifier(input_size, d_model=128, nhead=8, num_layers=4)
        elif self.model_type == 'tcn':
            self.model = TCNClassifier(input_size, num_channels=[64, 128, 256])
        else:
            raise ValueError(f"Unknown model type: {self.model_type}")
        
        self.model = self.model.to(self.device)
        
        # Loss and optimizer
        # Use weighted loss for imbalanced data
        pos_weight = torch.tensor([10.0]).to(self.device)  # Penalize false negatives
        criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
        optimizer = optim.AdamW(self.model.parameters(), lr=learning_rate, weight_decay=0.01)
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', patience=5, factor=0.5)
        
        # Training loop
        best_val_loss = float('inf')
        patience_counter = 0
        patience = 15
        
        for epoch in range(epochs):
            # Training
            self.model.train()
            train_loss = 0
            for X_batch, y_batch in train_loader:
                X_batch = X_batch.to(self.device)
                y_batch = y_batch.to(self.device)
                
                optimizer.zero_grad()
                outputs = self.model(X_batch)
                loss = criterion(outputs, y_batch)
                loss.backward()
                
                # Gradient clipping
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
                
                optimizer.step()
                train_loss += loss.item()
            
            train_loss /= len(train_loader)
            
            # Validation
            if X_val is not None:
                self.model.eval()
                val_loss = 0
                with torch.no_grad():
                    for X_batch, y_batch in val_loader:
                        X_batch = X_batch.to(self.device)
                        y_batch = y_batch.to(self.device)
                        outputs = self.model(X_batch)
                        loss = criterion(outputs, y_batch)
                        val_loss += loss.item()
                
                val_loss /= len(val_loader)
                scheduler.step(val_loss)
                
                # Early stopping
                if val_loss < best_val_loss:
                    best_val_loss = val_loss
                    patience_counter = 0
                    # Save best model
                    torch.save(self.model.state_dict(), ARTIFACTS_DIR / f'{self.model_type}_best.pth')
                else:
                    patience_counter += 1
                
                if (epoch + 1) % 10 == 0:
                    logger.info(f"Epoch {epoch+1}/{epochs} - Train Loss: {train_loss:.4f}, Val Loss: {val_loss:.4f}")
                
                if patience_counter >= patience:
                    logger.info(f"Early stopping at epoch {epoch+1}")
                    break
            else:
                if (epoch + 1) % 10 == 0:
                    logger.info(f"Epoch {epoch+1}/{epochs} - Train Loss: {train_loss:.4f}")
        
        # Load best model
        if X_val is not None:
            self.model.load_state_dict(torch.load(ARTIFACTS_DIR / f'{self.model_type}_best.pth'))
        
        logger.info(f"{self.model_type.upper()} training complete!")
        
    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Predict probabilities"""
        self.model.eval()
        
        X_scaled = self.scaler.transform(X)
        dataset = TimeSeriesDataset(X_scaled, np.zeros(len(X)), self.sequence_length)
        loader = DataLoader(dataset, batch_size=256, shuffle=False)
        
        predictions = []
        with torch.no_grad():
            for X_batch, _ in loader:
                X_batch = X_batch.to(self.device)
                outputs = self.model(X_batch)
                predictions.append(outputs.cpu().numpy())
        
        return np.concatenate(predictions)
    
    def predict(self, X: np.ndarray, threshold: float = 0.5) -> np.ndarray:
        """Predict binary labels"""
        proba = self.predict_proba(X)
        return (proba >= threshold).astype(int)
    
    def save(self, filename: str):
        """Save model"""
        save_path = ARTIFACTS_DIR / filename
        torch.save({
            'model_state_dict': self.model.state_dict(),
            'scaler': self.scaler,
            'model_type': self.model_type,
            'sequence_length': self.sequence_length,
            'input_size': self.scaler.n_features_in_,  # Save input size
        }, save_path)
        logger.info(f"Saved {self.model_type} model to {save_path}")
    
    @classmethod
    def load(cls, filename: str):
        """Load model"""
        load_path = ARTIFACTS_DIR / filename
        checkpoint = torch.load(load_path, map_location='cpu')
        
        # Get input size from checkpoint
        input_size = checkpoint.get('input_size', 43)  # Default to 43 if not saved
        
        model = cls(
            model_type=checkpoint['model_type'],
            sequence_length=checkpoint['sequence_length'],
            input_size=input_size
        )
        model.scaler = checkpoint['scaler']
        
        # Recreate model architecture
        if model.model_type == 'lstm':
            model.model = LSTMClassifier(input_size, hidden_size=128, num_layers=3)
        elif model.model_type == 'transformer':
            model.model = TransformerClassifier(input_size, d_model=128, nhead=8, num_layers=4)
        elif model.model_type == 'tcn':
            model.model = TCNClassifier(input_size, num_channels=[64, 128, 256])
        
        model.model = model.model.to(model.device)
        
        # Load model weights
        model.model.load_state_dict(checkpoint['model_state_dict'])
        model.model.eval()
        
        logger.info(f"Loaded {model.model_type} model from {load_path}")
        
        return model
