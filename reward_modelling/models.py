from transformers import AutoTokenizer, ModernBertModel


def create_model_bert_instance(model_name='answerdotai/ModernBERT-base'):
    bert = ModernBertModel.from_pretrained(model_name)
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    return bert, tokenizer


