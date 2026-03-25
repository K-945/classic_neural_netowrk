import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import MinMaxScaler
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')

class TimeSeriesDataset(Dataset):
    def __init__(self, data, seq_length):
        self.data = data
        self.seq_length = seq_length
        
    def __len__(self):
        return len(self.data) - self.seq_length
    
    def __getitem__(self, idx):
        x = self.data[idx:idx+self.seq_length]
        y = self.data[idx+self.seq_length]
        return torch.tensor(x, dtype=torch.float32), torch.tensor(y, dtype=torch.float32)

class GRUModel(nn.Module):
    def __init__(self, input_size=1, hidden_size=64, num_layers=2, output_size=1, dropout=0.2):
        super(GRUModel, self).__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        
        self.gru = nn.GRU(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0
        )
        
        self.fc = nn.Linear(hidden_size, output_size)
        
    def forward(self, x):
        batch_size = x.size(0)
        h0 = torch.zeros(self.num_layers, batch_size, self.hidden_size).to(x.device)
        out, _ = self.gru(x, h0)
        out = out[:, -1, :]
        out = self.fc(out)
        return out

def generate_data(n_samples=4000, noise_level=0.1):
    t = np.linspace(0, 20 * np.pi, n_samples)
    sin_wave = np.sin(t)
    cos_wave = np.cos(0.5 * t)
    noise = np.random.normal(0, noise_level, n_samples)
    data = sin_wave + cos_wave + noise
    return data.reshape(-1, 1)

def preprocess_data(data, seq_length=20, train_ratio=0.8):
    scaler = MinMaxScaler(feature_range=(-1, 1))
    data_scaled = scaler.fit_transform(data)
    
    train_size = int(len(data_scaled) * train_ratio)
    train_data = data_scaled[:train_size]
    test_data = data_scaled[train_size:]
    
    train_dataset = TimeSeriesDataset(train_data, seq_length)
    test_dataset = TimeSeriesDataset(test_data, seq_length)
    
    return train_dataset, test_dataset, scaler, train_size

def train_model(model, train_loader, criterion, optimizer, device, epochs=30):
    model.train()
    train_losses = []
    
    for epoch in range(epochs):
        epoch_loss = 0.0
        for batch_x, batch_y in train_loader:
            batch_x, batch_y = batch_x.to(device), batch_y.to(device)
            
            outputs = model(batch_x)
            loss = criterion(outputs, batch_y)
            
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            epoch_loss += loss.item() * batch_x.size(0)
        
        epoch_loss /= len(train_loader.dataset)
        train_losses.append(epoch_loss)
        
        if (epoch + 1) % 5 == 0:
            print(f'Epoch [{epoch+1}/{epochs}], Loss: {epoch_loss:.6f}')
    
    return train_losses

def evaluate_model(model, test_loader, criterion, device):
    model.eval()
    test_loss = 0.0
    predictions = []
    actuals = []
    
    with torch.no_grad():
        for batch_x, batch_y in test_loader:
            batch_x, batch_y = batch_x.to(device), batch_y.to(device)
            
            outputs = model(batch_x)
            loss = criterion(outputs, batch_y)
            
            test_loss += loss.item() * batch_x.size(0)
            predictions.extend(outputs.cpu().numpy())
            actuals.extend(batch_y.cpu().numpy())
    
    test_loss /= len(test_loader.dataset)
    print(f'Test Loss: {test_loss:.6f}')
    
    return np.array(predictions), np.array(actuals), test_loss

def plot_loss_curve(train_losses, save_path='loss_curve.png'):
    plt.figure(figsize=(10, 6))
    plt.plot(train_losses, label='Training Loss', color='blue')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title('Training Loss Curve')
    plt.legend()
    plt.grid(True)
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f'Loss curve saved to {save_path}')

def plot_predictions(actuals, predictions, scaler, save_path='predictions.png'):
    actuals_inv = scaler.inverse_transform(actuals.reshape(-1, 1))
    predictions_inv = scaler.inverse_transform(predictions.reshape(-1, 1))
    
    plt.figure(figsize=(12, 6))
    plt.plot(actuals_inv, label='Actual Values', color='blue', alpha=0.7)
    plt.plot(predictions_inv, label='Predicted Values', color='red', alpha=0.7)
    plt.xlabel('Time Step')
    plt.ylabel('Value')
    plt.title('GRU Time Series Prediction Results')
    plt.legend()
    plt.grid(True)
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f'Prediction plot saved to {save_path}')

def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Using device: {device}')
    
    seq_length = 20
    batch_size = 32
    hidden_size = 64
    num_layers = 2
    epochs = 30
    learning_rate = 0.001
    
    print('Generating data...')
    data = generate_data(n_samples=4000)
    print(f'Data shape: {data.shape}')
    
    print('Preprocessing data...')
    train_dataset, test_dataset, scaler, train_size = preprocess_data(data, seq_length)
    print(f'Train dataset size: {len(train_dataset)}')
    print(f'Test dataset size: {len(test_dataset)}')
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
    
    print('Creating model...')
    model = GRUModel(
        input_size=1,
        hidden_size=hidden_size,
        num_layers=num_layers,
        output_size=1
    ).to(device)
    print(model)
    
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    
    print('Starting training...')
    train_losses = train_model(model, train_loader, criterion, optimizer, device, epochs)
    
    print('Evaluating model...')
    predictions, actuals, test_loss = evaluate_model(model, test_loader, criterion, device)
    
    print('Generating plots...')
    plot_loss_curve(train_losses)
    plot_predictions(actuals, predictions, scaler)
    
    print('Saving model...')
    torch.save(model.state_dict(), 'gru_model.pth')
    print('Model saved to gru_model.pth')
    
    print('Done!')

if __name__ == '__main__':
    main()
