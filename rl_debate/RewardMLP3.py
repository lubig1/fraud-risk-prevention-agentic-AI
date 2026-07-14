import torch
import torch.nn as nn

class RewardMLP3(nn.Module):
    """
    Multi-Layer Perceptron for 3-class reward prediction [Score: 0, 1, or 2].
    
    Architecture:
    - Input Layer: Takes embedding vectors (default: 768*3 dimensions)
    - Hidden Layer 1: 512 neurons with ReLU activation
    - Hidden Layer 2: 256 neurons with ReLU activation
    - Output Layer: 3 neurons with Softmax activation
    
    The network predicts probabilities for three reward classes,
    typically used for scoring debate quality metrics
    (e.g., completeness, relatedness, validity).
    """

    def __init__(self, input_dim=768*3):
        """
        Initialize the RewardMLP3 model.

        Args:
            input_dim (int): Dimension of input embedding vectors
                           Default is 768*3 (concatenated BERT embeddings)
        """
        super(RewardMLP3, self).__init__()
        
        # Define network layers
        self.fc1 = nn.Linear(input_dim, 512)  # First fully connected layer
        self.fc2 = nn.Linear(512, 256)        # Second fully connected layer
        self.fc3 = nn.Linear(256, 3)          # Output layer (3 classes)

        # Initialize weights using He initialization
        # This helps prevent vanishing/exploding gradients
        nn.init.kaiming_normal_(self.fc1.weight)
        nn.init.kaiming_normal_(self.fc2.weight)
        nn.init.kaiming_normal_(self.fc3.weight)

    def forward(self, x):
        """
        Forward pass through the network.

        Args:
            x (torch.Tensor): Input tensor of shape (batch_size, input_dim)

        Returns:
            torch.Tensor: Probability distribution over 3 classes
                         Shape: (batch_size, 3)
        
        Architecture:
            1. FC1 (input_dim -> 512) -> ReLU
            2. FC2 (512 -> 256) -> ReLU
            3. FC3 (256 -> 3) -> Softmax
        """
        # First layer with ReLU activation
        x = torch.relu(self.fc1(x))
        
        # Second layer with ReLU activation
        x = torch.relu(self.fc2(x))
        
        # Output layer with Softmax activation for probability distribution
        x = torch.softmax(self.fc3(x), dim=1)
        
        return x