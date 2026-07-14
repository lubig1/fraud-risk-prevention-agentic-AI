import torch
import torch.nn.functional as F


def mean_pooling(model_output, attention_mask):
    token_embeddings = model_output[0]  # First element of model_output contains all token embeddings
    input_mask_expanded = attention_mask.unsqueeze(-1).expand(token_embeddings.size()).float()
    return torch.sum(token_embeddings * input_mask_expanded, 1) / torch.clamp(input_mask_expanded.sum(1), min=1e-9)


def sentence_embedding(sentence, model, tokenizer):
    # return the sentences' embeddings
    encoded_input = tokenizer(sentence, padding=True, truncation=True, return_tensors='pt')
    with torch.no_grad():
        model_output = model(**encoded_input)
    sentence_embeddings = mean_pooling(model_output, encoded_input['attention_mask'])
    #sentence_embeddings = F.normalize(sentence_embeddings, p=2, dim=1)
    return sentence_embeddings


def sentence_embedding_with_encodings(model, encoded_input):
    # return the sentences' embeddings
    with torch.no_grad():
        model_output = model(**encoded_input)
    sentence_embeddings = mean_pooling(model_output, encoded_input['attention_mask'])
    #sentence_embeddings = F.normalize(sentence_embeddings, p=2, dim=1)
    return sentence_embeddings


def query_description_embedding(query, descriptions, model, tokenizer):
    query_embedding = sentence_embedding(query, model, tokenizer)
    descriptions_embedding = sentence_embedding(descriptions, model, tokenizer)
    x_tensor = torch.cat((query_embedding, descriptions_embedding), 1)
    return x_tensor


def query_description_embedding_with_encodings(encoded_query, encoded_descriptions, model):
    query_embedding = sentence_embedding_with_encodings(model, encoded_query)
    descriptions_embedding = sentence_embedding_with_encodings(model, encoded_descriptions)
    x_tensor = torch.cat((query_embedding, descriptions_embedding), 1)
    #x_tensor = F.normalize(x_tensor, p=2, dim=1)
    return x_tensor


def score(query, descriptions, model, tokenizer, MLP):
    x_tensor = query_description_embedding(query, descriptions, model, tokenizer)
    score = MLP(x_tensor)
    return score


score_map = {
    (2, 2, 2): 8,
    (2, 1, 2): 7,
    (2, 2, 1): 6,
    (2, 1, 1): 5,
    (1, 2, 2): 4,
    (1, 1, 2): 3,
    (1, 2, 1): 2,
    (1, 1, 1): 1,
}


def level_score(correctness, relevance, completeness):
    return score_map.get((correctness, relevance, completeness), 0)