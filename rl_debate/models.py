from transformers import AutoTokenizer, ModernBertModel
from transformers import AutoModel, RobertaTokenizerFast


def create_modern_bert_instance(model_name='answerdotai/ModernBERT-base'):
    """
    Create ModernBERT model and tokenizer instances.

    Args:
        model_name (str): HuggingFace model name

    Returns:
        tuple: (ModernBertModel, AutoTokenizer)
    """
    bert = ModernBertModel.from_pretrained(model_name)
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    return bert, tokenizer


def create_base_roberta_instance(model_name='roberta-base'):
    """
    Create RoBERTa model and tokenizer instances.

    Args:
        model_name (str): HuggingFace model name

    Returns:
        tuple: (AutoModel, RobertaTokenizerFast)
    """
    bert = AutoModel.from_pretrained(model_name)
    tokenizer = RobertaTokenizerFast.from_pretrained(model_name)
    return bert, tokenizer