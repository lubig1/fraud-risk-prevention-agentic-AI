import logging
import json
from typing import Dict, Any
import boto3
from botocore.config import Config
from transformers import AutoTokenizer, ModernBertModel
from transformers import AutoModel, RobertaTokenizerFast

logger = logging.getLogger(__name__)

"""
This file has implementation of utilities such as methods calling llm models, post and pre processing etc. 
"""


# Configure AWS client
contentType = "application/json"
accept = "application/json"

# Global variable to store the Bedrock client
_bedrock_client = None


def get_bedrock_client(region="us-west-2"):
    """
    Get or create a Bedrock client with the specified region.

    Args:
        region (str): AWS region name. Defaults to "us-west-2"

    Returns:
        boto3.client: Configured Bedrock client
    """
    global _bedrock_client
    if _bedrock_client is None:
        _bedrock_client = boto3.client(
            service_name='bedrock-runtime',
            region_name=region
        )
    return _bedrock_client



def invoke_claude_35(prompt, max_tokens=2048, temperature=0):
    client = get_bedrock_client()
    #model_id = "us.anthropic.claude-3-5-sonnet-20241022-v2:0"
    model_id = "us.anthropic.claude-3-5-haiku-20241022-v1:0"
    #model_id = "us.anthropic.claude-3-5-sonnet-20240620"
    body = json.dumps({
        "anthropic_version": "bedrock-2023-05-31",
        "max_tokens": max_tokens,
        "messages": [
            {
                "role": "user",
                "content": prompt
            }
        ],
        "temperature": temperature,
        "top_p": 1,
    })

    response = client.invoke_model(
        body=body,
        modelId=model_id,
        accept='application/json',
        contentType='application/json'
    )

    response_body = json.loads(response.get('body').read())
    return response_body['content'][0]['text']


def invoke_claude_37(prompt, max_tokens=2048, temperature=0):
    client = get_bedrock_client()
    model_id = "us.anthropic.claude-3-7-sonnet-20250219-v1:0"
    body = json.dumps({
        "anthropic_version": "bedrock-2023-05-31",
        "max_tokens": max_tokens,
        "messages": [
            {
                "role": "user",
                "content": prompt
            }
        ],
        "temperature": temperature,
        "top_p": 1,
    })

    response = client.invoke_model(
        body=body,
        modelId=model_id,
        accept='application/json',
        contentType='application/json'
    )

    response_body = json.loads(response.get('body').read())
    return response_body['content'][0]['text']


def invoke_nova(prompt, max_tokens=2048, temperature=0):
    client = get_bedrock_client()
    model_id = "amazon.nova-lite-v1:0"
    response = client.converse(
            modelId=model_id,
            messages=prompt,
            inferenceConfig={"maxTokens": 2046, "temperature": 0.1, "topP": 0.9},
        )

    response = client.invoke_model(
        body=body,
        modelId=model_id,
        accept='application/json',
        contentType='application/json'
    )

    # response_body = json.loads(response.get('body').read())
    return response["output"]["message"]["content"][0]["text"]
    



def invoke_claude_3(prompt: str, max_tokens: int = 2000, temperature: float = 0) -> str:

    """
    Invokes Anthropic Claude 3 Sonnet to run an inference using the input
    provided in the request body.

    Args:
        prompt (str): The prompt for the model.
        max_tokens (int): Maximum number of tokens in the response.
        temperature (float): Sampling temperature.

    Returns:
        str: Model's response.
    """
    client = get_bedrock_client()

    model_id = "anthropic.claude-3-sonnet-20240229-v1:0"

    try:
        response = client.invoke_model(
            modelId=model_id,
            body=json.dumps(
                {
                    "anthropic_version": "bedrock-2023-05-31",
                    "max_tokens": max_tokens,
                    "temperature":temperature,
                    "messages": [
                        {
                            "role": "user",
                            "content": prompt,
                        }
                    ],
                }
            ),accept=accept,
            contentType=contentType
        )

        # Process and print the response
        response_body = json.loads(response.get('body').read())
        processed_response = response_body.get("content")[0].get('text')

        return processed_response

    except Exception as e:
        logger.error(f"Error invoking Claude 3: {str(e)}")





def invoke_claude_2(prompt: str, max_tokens: int = 2000, temperature: float = 0) -> str:

    """
    Invoke Anthropic Claude 2 model.

    Args:
        prompt (str): The prompt for the model.
        max_tokens (int): Maximum number of tokens in the response.
        temperature (float): Sampling temperature.

    Returns:
        str: Model's response.
    """
    client = get_bedrock_client()
    try:
        body = json.dumps({
            "prompt": prompt,
            "max_tokens_to_sample": max_tokens,
            "temperature": temperature,
        })
        modelId = 'anthropic.claude-v2'
        accept = 'application/json'
        contentType = 'application/json'

        response = client.invoke_model(body=body, modelId=modelId, accept=accept,
                                        contentType=contentType)  ##call the model and get the response
        response_body = json.loads(response.get('body').read())  ##retrieving the response in json format
        processed_response = response_body.get(
            'completion')  ##extractracting the response from the broader json file which contains other keys like stop criteria, etc.

        return processed_response
    except Exception as e:
        logger.error(f"Error invoking Claude 2: {str(e)}")


def invoke_mistral_large(prompt: str, max_tokens: int = 2000, temperature: float = 0) -> str:

    """Invokes Mistral Large to run an inference using the input
    provided in the request body.

    Args:
        prompt (str): The prompt for the model.
        max_tokens (int): Maximum number of tokens in the response.
        temperature (float): Sampling temperature.

    Returns:
        str: Model's response.
    """
    client = get_bedrock_client()
    model_id = "mistral.mistral-large-2402-v1:0"
    formatted_prompt = f"<s>[INST] {prompt} [/INST]"

    native_request = {

        "max_tokens": max_tokens,
        "temperature": temperature,
    }

    request = json.dumps(native_request)

    try:
        response = client.invoke_model(
            modelId=model_id,
            body=json.dumps(
                {
                    "max_tokens": max_tokens,
                    "temperature":temperature,
                    "prompt": formatted_prompt,
                }
            )
        )

        # Process and print the response
        response_body = json.loads(response.get('body').read())
        processed_response = response_body.get("outputs")[0].get('text')
        return processed_response

    except Exception as e:
        logger.error(f"Error invoking Mistral Large: {str(e)}")



def create_modern_bert_instance(model_name='answerdotai/ModernBERT-base'):
    bert = ModernBertModel.from_pretrained(model_name)
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    return bert, tokenizer


def create_base_roberta_instance(model_name='roberta-base'):
    # import BERT-base pretrained model
    bert = AutoModel.from_pretrained(model_name)
    # Load the BERT tokenizer
    tokenizer = RobertaTokenizerFast.from_pretrained(model_name)
    return bert, tokenizer