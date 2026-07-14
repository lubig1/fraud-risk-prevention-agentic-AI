import torch
import numpy as np
from .models import create_modern_bert_instance
from sklearn.preprocessing import StandardScaler
from .RewardMLP import RewardMLP
from .utils import query_description_embedding_with_encodings, sentence_embedding_with_encodings

## Class for obtaining the reward in a given node
class RewardModel:
    def __init__(self, input_dim=768*3, reward_model_filename='best_val_roc_reward_model_claude35.pth'):
        self.name = "FeedbackGeneratorToPlanner"
        self.modernBERTModel, self.tokenizer = create_modern_bert_instance()
        self.input_dim = input_dim
        self.reward_model = RewardMLP(self.input_dim)
        self.reward_model.load_state_dict(torch.load('./mcts_planner/reward_model_weights_claude35/' +reward_model_filename))  # './mcts_planner/reward_model_weights/'
        self.max_len = 1000
        self.scaler = StandardScaler()
        self.train_joint_embedding_for_scaling = torch.from_numpy(np.load('./mcts_planner/reward_model_weights_claude35/reward_model_1_train_joint_embedding_claude35.npy'))  # './mcts_planner/reward_model_weights_new/reward_model_1_train_joint_embedding_claude37.npy' './mcts_planner/reward_model_weights_new/train_joint_embedding_plan_but_not_plan_output_claude37.npy'
        self.scaler.fit_transform(self.train_joint_embedding_for_scaling.cpu())

    ## Tokeninze the plan
    def tokenize(self, input_text):
        tokens = self.tokenizer.batch_encode_plus(
            input_text,
            max_length=self.max_len,
            padding='max_length',
            truncation=True,
            return_token_type_ids=False,
            return_tensors='pt'
        )
        return tokens

    ## Generate Embedding for the plan
    def embedding_generator(self, order_summary, plan_text, order_basic_info):
        order_summary_tokenized = self.tokenize(order_summary)
        plan_tokenized = self.tokenize(plan_text)
        order_basic_info_tokenized = self.tokenize(order_basic_info)
        embedding_plan_order_summary = query_description_embedding_with_encodings(
            plan_tokenized, 
            order_summary_tokenized, 
            self.modernBERTModel
        )
        basic_info_embedding = sentence_embedding_with_encodings(self.modernBERTModel, order_basic_info_tokenized)
        embedding = torch.cat((embedding_plan_order_summary, basic_info_embedding), 1)
        return embedding

    ## Obatins final reward for the current order and its corresponding plan
    def evaluate_order_and_plan(self, order_text, plan_text, order_prompt):
        embedding_BEFORE = self.embedding_generator(order_text, plan_text, order_prompt)
        embedding = torch.FloatTensor(self.scaler.transform(embedding_BEFORE.cpu())) # Normalization
        print(embedding_BEFORE - embedding)
        with torch.no_grad():
            reward = self.reward_model(embedding)
        return reward