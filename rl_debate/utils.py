import torch
import torch.nn.functional as F

def mean_pooling(model_output, attention_mask):
    """
    Perform mean pooling on transformer model outputs using attention masks.
    
    Args:
        model_output (tuple): Output from transformer model
        attention_mask (torch.Tensor): Attention mask for valid tokens
        
    Returns:
        torch.Tensor: Mean-pooled representation of the input
    """
    token_embeddings = model_output[0]  # First element contains all token embeddings
    input_mask_expanded = attention_mask.unsqueeze(-1).expand(token_embeddings.size()).float()
    # Calculate mean of token embeddings, accounting for padding
    return torch.sum(token_embeddings * input_mask_expanded, 1) / torch.clamp(input_mask_expanded.sum(1), min=1e-9)


def sentence_embedding(sentence, model, tokenizer):
    """
    Generate embeddings for input sentences using a transformer model.
    
    Args:
        sentence (str or list): Input text
        model: Transformer model
        tokenizer: Associated tokenizer
        
    Returns:
        torch.Tensor: Sentence embeddings
    """
    encoded_input = tokenizer(sentence, padding=True, truncation=True, return_tensors='pt')
    with torch.no_grad():
        model_output = model(**encoded_input)
    return mean_pooling(model_output, encoded_input['attention_mask'])


def sentence_embedding_with_encodings(model, encoded_input):
    """
    Generate embeddings using pre-encoded inputs.
    
    Args:
        model: Transformer model
        encoded_input (dict): Pre-encoded input tokens
        
    Returns:
        torch.Tensor: Sentence embeddings
    """
    with torch.no_grad():
        model_output = model(**encoded_input)
    return mean_pooling(model_output, encoded_input['attention_mask'])


def query_description_embedding(query, descriptions, model, tokenizer):
    """
    Generate combined embeddings for query and descriptions.
    
    Args:
        query (str): Query text
        descriptions (str): Description text
        model: Transformer model
        tokenizer: Associated tokenizer
        
    Returns:
        torch.Tensor: Concatenated query and description embeddings
    """
    query_embedding = sentence_embedding(query, model, tokenizer)
    descriptions_embedding = sentence_embedding(descriptions, model, tokenizer)
    return torch.cat((query_embedding, descriptions_embedding), 1)


def query_description_embedding_with_encodings(encoded_query, encoded_descriptions, model):
    """
    Generate combined embeddings using pre-encoded query and descriptions.
    
    Args:
        encoded_query (dict): Encoded query tokens
        encoded_descriptions (dict): Encoded description tokens
        model: Transformer model
        
    Returns:
        torch.Tensor: Concatenated query and description embeddings
    """
    query_embedding = sentence_embedding_with_encodings(model, encoded_query)
    descriptions_embedding = sentence_embedding_with_encodings(model, encoded_descriptions)
    return torch.cat((query_embedding, descriptions_embedding), 1)


def score(query, descriptions, model, tokenizer, MLP):
    """
    Calculate reward score based on query and descriptions.
    
    Args:
        query (str): Query text
        descriptions (str): Description text
        model: Transformer model
        tokenizer: Associated tokenizer
        MLP: Multi-layer perceptron for scoring
        
    Returns:
        torch.Tensor: Similarity score
    """
    x_tensor = query_description_embedding(query, descriptions, model, tokenizer)
    return MLP(x_tensor)


# Mapping for computing composite scores based on completeness, relatedness, and validity
score_map = {
    (2, 2, 2): 8,  # Highest score: all metrics high
    (2, 1, 2): 7,  # High completeness and validity, medium relatedness
    (2, 2, 1): 6,  # High completeness and relatedness, medium validity
    (2, 1, 1): 5,  # High completeness, medium others
    (1, 2, 2): 4,  # Medium completeness, high others
    (1, 1, 2): 3,  # Medium completeness and relatedness, high validity
    (1, 2, 1): 2,  # Medium completeness and validity, high relatedness
    (1, 1, 1): 1,  # Lowest score: all metrics medium
}


def level_score(correctness, relevance, completeness):
    """
    Calculate composite score based on multiple metrics.
    
    Args:
        correctness (int): Correctness level (1 or 2)
        relevance (int): Relevance level (1 or 2)
        completeness (int): Completeness level (1 or 2)
        
    Returns:
        int: Composite score from 1 to 8, or 0 if invalid input
    """
    return score_map.get((correctness, relevance, completeness), 0)