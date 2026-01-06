import torch
import torch.nn as nn
import torch.nn.functional as F

class BrainNetCNN(nn.Module):
    """
    BrainNetCNN: Convolutional Neural Networks for Connectomes.
    Implements E2E (Edge-to-Edge), E2N (Edge-to-Node), and N2G (Node-to-Graph) layers.
    """
    def __init__(self, num_rois, num_classes=2):
        super().__init__()
        self.num_rois = num_rois
        
        # E2E layer: using row and column filters separately
        self.e2e_conv1 = nn.Conv2d(1, 32, (1, num_rois))
        self.e2e_conv2 = nn.Conv2d(1, 32, (num_rois, 1))
        
        # E2N layer: reduces (N, 1) or (1, N) to a single value per ROI
        self.e2n = nn.Conv2d(32, 64, (num_rois, 1))
        
        # N2G layer: fully connected
        self.fc = nn.Sequential(
            nn.Linear(64, 128),
            nn.ReLU(),
            nn.Linear(128, num_classes)
        )

    def forward(self, x):
        # x: (batch, n_rois, n_rois)
        batch_size = x.shape[0]
        x = x.unsqueeze(1) # (batch, 1, n_rois, n_rois)
        
        # E2E: combine row and column information
        # row_feat: (batch, 32, n_rois, 1)
        # col_feat: (batch, 32, 1, n_rois)
        row_feat = self.e2e_conv1(x)
        col_feat = self.e2e_conv2(x)
        
        # To combine them, we expand them back to (n_rois, n_rois)
        # and sum, then apply E2N. 
        # Or more simply, apply E2N to the row_feat directly.
        # In this simplified version, we treat the row_feat as edge-to-node
        
        # E2N: (batch, 64, 1, 1)
        x = F.relu(self.e2n(row_feat))
        
        # N2G
        x = x.view(batch_size, -1)
        logits = self.fc(x)
        return logits

class DANN_Backbone(nn.Module):
    """
    Simple MLP or GCN backbone for DANN.
    """
    def __init__(self, input_dim, d_model=128):
        super().__init__()
        self.feature_extractor = nn.Sequential(
            nn.Linear(input_dim, d_model),
            nn.ReLU(),
            nn.Linear(d_model, d_model),
            nn.ReLU()
        )

    def forward(self, x):
        # x: (batch, input_dim)
        return self.feature_extractor(x)

class DANN(nn.Module):
    """
    Domain Adversarial Neural Network.
    """
    def __init__(self, input_dim, num_classes=2, num_sites=4, d_model=128):
        super().__init__()
        self.backbone = DANN_Backbone(input_dim, d_model)
        
        # Task Classifier
        self.classifier = nn.Sequential(
            nn.Linear(d_model, 64),
            nn.ReLU(),
            nn.Linear(64, num_classes)
        )
        
        # Domain Discriminator
        self.domain_discriminator = nn.Sequential(
            nn.Linear(d_model, 64),
            nn.ReLU(),
            nn.Linear(64, num_sites)
        )

    def forward(self, x, alpha=1.0):
        # Flatten input if needed
        if x.dim() == 3:
            x = x.view(x.size(0), -1)
            
        features = self.backbone(x)
        
        # Classifier
        class_output = self.classifier(features)
        
        # Discriminator with gradient reversal (simulated via scale in loss/training)
        # Here we just return the domain logits
        domain_output = self.domain_discriminator(features)
        
        return class_output, domain_output

class SimpleMLP(nn.Module):
    """
    Baseline MLP that works on flattened connectivity features.
    """
    def __init__(self, input_dim, num_classes=2, hidden_dim=256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, num_classes)
        )

    def forward(self, x):
        # x: (batch, n_rois, n_rois) or (batch, input_dim)
        if x.dim() == 3:
            x = x.view(x.size(0), -1)
        return self.net(x)
