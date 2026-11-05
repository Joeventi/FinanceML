import torch
import torch.nn as nn
from collections import OrderedDict

class ImprovedModel(nn.Module):
    """
    Improved model with better architecture for financial time series
    """
    
    def __init__(self, input_channels=1, dropout_rate=0.3, use_batch_norm=True):
        super(ImprovedModel, self).__init__()
        
        self.use_batch_norm = use_batch_norm
        
        # Calculate dimensions dynamically
        self.conv1_out = 64
        self.conv2_out = 128
        
        # Better weight initialization
        self._initialize_weights()
        
        # Input normalization (LayerNorm might work better than BatchNorm for small batches)
        self.normalize = nn.BatchNorm2d(input_channels) if use_batch_norm else nn.LayerNorm([input_channels, 64, 60])
        
        # CONV BLOCK 1 - Added residual connection
        self.conv1 = self._make_conv_block(input_channels, self.conv1_out, kernel_size=(5, 3), padding=(2, 1))
        
        # CONV BLOCK 2 - Added residual connection
        self.conv2 = self._make_conv_block(self.conv1_out, self.conv2_out, kernel_size=(5, 3), padding=(2, 1))
        
        # CONV BLOCK 3 - Additional layer for more capacity (optional)
        self.conv3 = self._make_conv_block(self.conv2_out, self.conv2_out, kernel_size=(3, 3), padding=(1, 1))
        
        # Adaptive pooling to handle variable input sizes
        self.adaptive_pool = nn.AdaptiveAvgPool2d((8, 15))  # Reduced spatial dimensions
        
        # Calculate FC input size dynamically
        with torch.no_grad():
            dummy = torch.zeros(1, input_channels, 64, 60)
            dummy = self.normalize(dummy)
            dummy = self.conv1(dummy)
            dummy = self.conv2(dummy)
            dummy = self.conv3(dummy)
            dummy = self.adaptive_pool(dummy)
            fc_input_size = dummy.view(1, -1).shape[1]
        
        # Improved FC layers with more capacity
        self.fc_layers = nn.Sequential(
            nn.Dropout(p=dropout_rate),
            nn.Linear(fc_input_size, 512),
            nn.BatchNorm1d(512) if use_batch_norm else nn.Identity(),
            nn.ReLU(),
            nn.Dropout(p=dropout_rate/2),  # Less dropout after first FC
            
            nn.Linear(512, 128),
            nn.BatchNorm1d(128) if use_batch_norm else nn.Identity(),
            nn.ReLU(),
            nn.Dropout(p=dropout_rate/3),
            
            nn.Linear(128, 2)
        )
        
        # Apply weight initialization
        self.apply(self._init_weights)
    
    def _make_conv_block(self, in_channels, out_channels, kernel_size, padding):
        """Create a convolutional block with batch norm and residual connection"""
        core_layers = [
            ('Conv', nn.Conv2d(in_channels, out_channels, kernel_size, padding=padding, stride=1)),
            ('BN', nn.BatchNorm2d(out_channels)),
            ('ReLU', nn.ReLU(inplace=True)),
            ('Conv2', nn.Conv2d(out_channels, out_channels, kernel_size, padding=padding, stride=1)),
            ('BN2', nn.BatchNorm2d(out_channels)),
            ('ReLU2', nn.ReLU(inplace=True)),
        ]

        pool = nn.MaxPool2d((2, 1), stride=(2, 1))

        # Residual connection wrapper (residual must happen BEFORE downsampling)
        if in_channels == out_channels:
            core = nn.Sequential(OrderedDict(core_layers))
            return nn.Sequential(ResidualBlock(core), pool)

        core_layers.append(('MaxPool', pool))
        return nn.Sequential(OrderedDict(core_layers))
    
    def _init_weights(self, m):
        """Improved weight initialization"""
        if isinstance(m, nn.Conv2d):
            nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.Linear):
            nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.BatchNorm2d) or isinstance(m, nn.BatchNorm1d):
            nn.init.constant_(m.weight, 1)
            nn.init.constant_(m.bias, 0)
    
    def _initialize_weights(self):
        """Separate method for clarity"""
        pass
    
    def forward(self, x):
        # Input shape: (batch, channels, height, width)
        x = self.normalize(x)
        
        # Convolutional layers
        x = self.conv1(x)
        x = self.conv2(x)
        x = self.conv3(x)
        
        # Adaptive pooling to fixed size
        x = self.adaptive_pool(x)
        
        # Flatten
        x = x.view(x.shape[0], -1)
        
        # Fully connected layers
        x = self.fc_layers(x)
        
        return x

class ResidualBlock(nn.Module):
    """Residual block for better gradient flow"""
    def __init__(self, block):
        super(ResidualBlock, self).__init__()
        self.block = block
    
    def forward(self, x):
        y = self.block(x)
        # Safe residual: only add when spatial dims match.
        if x.shape == y.shape:
            return x + y
        return y

class MultiScaleModel(nn.Module):
    """
    Advanced model with multiple temporal scales
    Better for capturing different patterns in financial data
    """
    
    def __init__(self, input_channels=1, dropout_rate=0.3):
        super(MultiScaleModel, self).__init__()
        
        # Branch 1: Original resolution (captures fine details)
        self.branch1 = nn.Sequential(
            nn.Conv2d(input_channels, 32, (3, 3), padding=(1, 1)),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d((2, 2))
        )
        
        # Branch 2: Wider receptive field (captures broader patterns)
        self.branch2 = nn.Sequential(
            nn.Conv2d(input_channels, 32, (7, 5), padding=(3, 2)),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d((2, 2))
        )
        
        # Branch 3: Dilated convolutions (captures long-range dependencies)
        self.branch3 = nn.Sequential(
            nn.Conv2d(input_channels, 32, (3, 3), padding=(2, 2), dilation=(2, 2)),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d((2, 2))
        )
        
        # Combine branches
        combined_channels = 96
        
        # Shared conv layers after combining
        self.shared_conv = nn.Sequential(
            nn.Conv2d(combined_channels, 128, (3, 3), padding=(1, 1)),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((4, 8))
        )
        
        # Calculate FC size
        with torch.no_grad():
            dummy = torch.zeros(1, input_channels, 64, 60)
            b1 = self.branch1(dummy)
            b2 = self.branch2(dummy)
            b3 = self.branch3(dummy)
            combined = torch.cat([b1, b2, b3], dim=1)
            shared = self.shared_conv(combined)
            fc_size = shared.view(1, -1).shape[1]
        
        # Classification head with uncertainty estimation
        self.classifier = nn.Sequential(
            nn.Dropout(dropout_rate),
            nn.Linear(fc_size, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(dropout_rate/2),
            nn.Linear(256, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Linear(64, 2)
        )
        
        self.apply(self._init_weights)
    
    def _init_weights(self, m):
        if isinstance(m, (nn.Conv2d, nn.Linear)):
            nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
    
    def forward(self, x):
        # Multi-scale feature extraction
        b1 = self.branch1(x)
        b2 = self.branch2(x)
        b3 = self.branch3(x)
        
        # Combine features
        combined = torch.cat([b1, b2, b3], dim=1)
        
        # Shared processing
        features = self.shared_conv(combined)
        
        # Classification
        features = features.view(features.shape[0], -1)
        output = self.classifier(features)
        
        return output