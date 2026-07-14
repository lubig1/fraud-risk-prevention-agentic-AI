from .reward_model import RewardModel
from autoevolve import AutoEvolve
import json
import re

## Similates the reward and provides the next state
class Environment:
    """
        Environment: For planner
    """

    def __init__(self, data_stat, order_prompt, max_replanning=3, reward_model_name="claude_3.7", region = "us-west-2"):
        """
        Initialize the Environment object.
        """

        self.reward_model = RewardModel()
        self.max_planning = max_replanning + 1
        self.plans_list = []
        self.rewards_list = []
        self.reward_threshold = 0.91156226
        self.state = {
                        "plans_list": self.plans_list,
                        "rewards_list": self.rewards_list,
                     }
        self.task_examples, self.guidelines, self.instructions, self.hvo, self.gsi, self.rc = self.get_SOP()
        self.data_stat = data_stat
        self.order_prompt = order_prompt
        self.auto_evolve = AutoEvolve("claude_3.5")

    def load_SOP(self):
        summarization_folder = "./data/SOPs"
        with open('{}/Account_Investigation_Guidelines.txt'.format(summarization_folder), 'r') as f:
            guideline = f.read()
        with open('{}/Velocity_sop.txt'.format(summarization_folder), 'r') as f:
            instruction = f.read()
        with open('{}/high_value_order.txt'.format(summarization_folder), 'r') as f:
            hvo = f.read()
        with open('{}/GSI.txt'.format(summarization_folder), 'r') as f:
            gsi = f.read()
        with open('{}/related_customer.txt'.format(summarization_folder), 'r') as f:
            rc = f.read()
        return guideline, instruction, hvo, gsi, rc


    def get_SOP(self):
        with open("./data/fewshot_example/112-1953417-2415432.txt","r") as f:
            order1 = f.read()
            result1 = "The action action on the account is Sanitize; The sanitize tag is Account take over; This order is a fraudulent order."
            annotation1 = """
                A Veteran Customer with no email or origin market place and no chargeback noted in the account.
                No previous customer contacts or annotations noted in the account.
                Shipping address and the card used for order is old in the account with no token relations and payment velocity.Customer has low dollar order history.
                However recent orders comprising suspicious/risky items in huge velocity doesn’t corresponds to customer order history.
                New ordering IP has been captured in GSI with browser/IP/Password/UBID/FUBID changes which doesn’t corresponds to customer.
                No challenges were completed by the customer.
                Investigator has sanitized the account and changed the account status to Wrong and sent the blurb 'sanitized_first' for ATO in the account through GSI as changes noted in GSI attributes."""

        with open("./data/fewshot_example/111-1028869-4439419.txt","r") as f:
            order2 = f.read()
            result2 = 'The action on the account is HOLD;'
            annotation2 = """
                A Veteran Customer with no reinstates in the last 90days, order market place corresponds to origin market place.
                Account was created Old and earlier no cancel action noted on account,
                Ordering low value gift card which is not a OV(odd value).
                Unjustified order velocity noted and customer ordering 3P GC with default gift message on it and its been sent to self(recipient) where no recent gift card pattern noted for the customer.
                Payment used is the Card and no secondary payment been used for the order, using old card with low completed orders on it.
                Ordering IP is captured in GSI and no changes noted in GSI attributes., TIV was customer approved through SMS and change in email noted and it’s not verified to customer is Ekata.
                No MO or customer contact noted for the orders placed and customer call has not been made by the previous investigator.
                GWF Scorecard suggests Pass action but investigator disregards suggested action basis the judgement call and took Hold action with tag 'gc_fraud_first_hold'."""
        
        with open("./data/fewshot_example/113-8277601-8873802.txt","r") as f:
            order3 = f.read()
            result3 = 'The action on the account is Pass; This order is a normal order, it is a normal customer. '
            annotation3 = """
                A Veteran Customer where no email or origin market place or chargeback noted in the account.
                No previous customer contact or annotations noted in the account.
                Customer has low dollar order history and ordering moderate dollar suspicious/risky one-time purchase item and no order velocity noted.
                Shipping address and the card used is re-added and the card has completed orders and no token relations.
                New ordering IP used with no changes in GSI and ATO present in the account through GSI attributes. No challenges were completed by the customer
                Customer call has been made by sending the order authorization notification before the customer call and customer authorized the order.
                Hence Pass action has been taken by the investigator."""

        with open("./data/fewshot_example/112-3902497-9077802.txt","r") as f:
            order4 = f.read()
            result4 = 'The action action on the account is Sanitize; The sanitize tag is New payment with no relations/weak relations;'
            annotation4 = """A Veteran Customer where no email or origin market place change or chargeback noted in the account.
                No previous customer contact or annotations noted in the account.
                Customer has good completed order history and ordering low value non-suspicious items in unjustified order velocity.
                New card been used and the payment and account name are same and giving AVS i3.
                Card has VC token relation with only payment as shared attribute between CUI. Hence, the token relation corresponds to weak attribute relation.
                Ordering IP is not captured in GSI, but recent sign ins have been captured in GSI with no relations in OIP. No challenges were completed by the customer
                There is an ATO present in the account through GSI attributes but account has been sanitized because of new card that was used had weak payment relations.
                Hence the investigator used san tag as ‘New payment with no relations/weak relations. """
            
        task_examples = f'1. {order1, result1, annotation1}, 2. {order2, result2, annotation2}, 3. {order3, result3, annotation3}, 4. {order4, result4, annotation4}'
        guidelines, instructions, hvo, gsi, rc = self.load_SOP()
        return task_examples, guidelines, instructions, hvo, gsi, rc
        

    def reset(self):
        self.plan_counter = 0
        self.plans_list = []
        self.rewards_list = []
        self.state = {}
        return self.state
        
    
    def step(self, plan, plan_counter):
        self.plans_list.append(plan)
        reward = self.reward_model.evaluate_order_and_plan(self.data_stat, json.dumps(plan), self.order_prompt)
        self.rewards_list.append(reward.item())
        done = False
        if reward > self.reward_threshold:
            done = True
            #reward += self.max_planning - plan_counter
        if plan_counter >= self.max_planning:
            done = True
        curr_state = self.state
        next_state = {
                        "plans_list": self.plans_list,
                        "rewards_list": self.rewards_list,
                     }
        self.state = next_state
        return curr_state, plan, next_state, reward.item(), done

    def get_action(self, global_plan_and_rewards, current_path_plan_and_rewards):
        plan_output = self.auto_evolve._get_replanned_mcts_reasoning_modules(self.data_stat, self.task_examples, self.guidelines, self.instructions, self.hvo, self.gsi, self.rc, global_plan_and_rewards, current_path_plan_and_rewards)
        plan = self.parse_investigation_planner(plan_output)
        return plan_output, plan


    def get_init_action(self):
        plan_output = self.auto_evolve._get_reasoning_modules(self.data_stat, self.task_examples, self.guidelines, self.instructions, self.hvo, self.gsi, self.rc)
        plan = self.parse_investigation_planner(plan_output)
        return plan_output, plan

    
    def parse_investigation_planner(self, input_string):
        # Use regex to extract the JSON portion between <json> tags
        json_pattern = r'<json>\n([\s\S]*?)\n</json>'
        json_match = re.search(json_pattern, input_string)
        
        if json_match:
            json_str = json_match.group(1)
            try:
                # Parse the JSON string into a Python object
                parsed_data = json.loads(json_str)
                return parsed_data
            except json.JSONDecodeError as e:
                print(f"Error decoding JSON: {e}")
                return None
        else:
            print("No JSON data found between <json> tags")
            return None