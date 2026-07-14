
from typing import List, Callable

"""
This module has implementation of different steps of auto evolve paper
"""

# STAGE 1


def select_reasoning_modules(model: Callable, task: str, task_examples: str, guidelines: str, instructions: str, hvo: str, gsi: str, rc: str) -> str:

    """
    Step1
    Select relevant reasoning modules for the task.

    Args:
        model (Callable): The language model function to use.
        task_examples (str): List of task examples.

    Returns:
        str: Selected reasoning modules.
    """
    # json_example = """
    #                  {
    #                     "task_name": "using exact investigation task name",
    #                     "assigned_agent": "using exact agents we prepared",
    #                     #"base_priority": "<1-5>(from least to most critical)",
    #                     "required_data": ["data_point1", "data_point2"],
    #                     #"dependencies": ["task_id_1", "task_id_2"],
    #                     "search_term":["term1", "term2"]#only if task_name is External Information Search
    #                     "rational_explanations": "Your rational"
    #                   }
    # """
    json_example = """
                     {
                        "task_name": "using exact investigation task name",
                        "assigned_agent": "using exact agents we prepared",
                        "required_data": ["data_point1", "data_point2"],
                        "search_term":["term1", "term2"]#only if task_name is External Information Search
                        "rational_explanations": "Your rational"
                      }
    """
    prompt = f"""
Agent planner generation

Task: Develop a Customized Investigation Planner for agent workflow.

Objective: For the given incoming order, generate a planner through a tailored reasoning module that:
1. For different orders, dynamically determines the most 3 appropriate available investigation steps
2. For each called agent, we will feed the detailed current order and customer info.
3. For each investigation step, will assign an agent to solve it. If you need the External Information Search task, call tool agent, and provide the search_term ou want to use.
4. Provides a detailed rationale for the proposed investigation priority
5. Give reasons for skipped tasks


Investigation Tasks Available(not in a sequential order):
a. <Task1>Recent order history</Task1>
b. <Task2>Payment&Address information</Task2>
c. <Task3>Sign-in actions</Task3>
d. <Task4>Related customer connections</Task4>
e. <Task5>Recent Annotations</Task5>
f. <Task6>External Information Search</Task6>

We have prepared 6 agents:
a. <agent1>Recent Order Agent</agent1>,
b. <agent2>Payment&Address Agent</agent2>,
c. <agent3>Sign-in Event Agent</agent3>,
d. <agent4>Related Customers Agent</agent4>,
e. <agent5>Recent Annotation Agent</agent5>,
f. <agent6>Tool Agent</agent6>. 

Requirements for Priority Determination:
- Analyze the unique characteristics of the incoming order
- Justify why certain investigation steps should be prioritized
- Explain potential risk indicators driving the investigation sequence
- Provide a clear, logical reasoning for the proposed workflow
- To be noticed that payment methods section is the recent payment methods, and contain the payment for current transaction.

Specific Evaluation Criteria:
- Guidelines: {guidelines}
- High-Value Order considerations: {instructions}, {hvo}
- General Security Indicators: {gsi}
- Related Customers Analysis: {rc}


Incoming Order Information:
<incoming_order>{task}</incoming_order>

Generate a dynamic, order-specific investigation priority based on your reasoning module that demonstrates adaptive agent workflow, 
1. Since not all investigation steps are necessary for each incoming order, and we also want to optimize the investigation steps, please only list the most 3 important steps which risk signals are more than safe signals.
2. Additionally, for the external information search task, we can only provide search results for customer name, address, email and ip address, not all orders need external information search, please skip it unless you really need it because search tool sometimes will also introduce noises.
3. For veteran customer, consider this question, is recent order history more important than external tools?
4. Rank the steps based on the priority rather than the order I showed you, because this will impact the dependency.
5. please only return your task planner into json format in xml tag <json></json>, as shown in {json_example}.

"""

    selected_modules = model(prompt)
    return selected_modules


def reselect_reasoning_modules(model: Callable, task: str, task_examples: str, guidelines: str, instructions: str, hvo: str, gsi: str, rc: str, previous_plan: list[str], reward: list[float]) -> str:

    """
    Re-select relevant reasoning modules for the task based on previous plan and the achieved reward.

    Args:
        model (Callable): The language model function to use.
        task_examples (str): List of task examples.

    Returns:
        str: Selected reasoning modules.
    """
    # json_example = """
    #                  {
    #                     "task_name": "using exact investigation task name",
    #                     "assigned_agent": "using exact agents we prepared",
    #                     #"base_priority": "<1-5>(from least to most critical)",
    #                     "required_data": ["data_point1", "data_point2"],
    #                     #"dependencies": ["task_id_1", "task_id_2"],
    #                     "search_term":["term1", "term2"]#only if task_name is External Information Search
    #                     "rational_explanations": "Your rational"
    #                   }
    # """
    json_example = """
                     {
                        "task_name": "using exact investigation task name",
                        "assigned_agent": "using exact agents we prepared",
                        "required_data": ["data_point1", "data_point2"],
                        "search_term":["term1", "term2"]#only if task_name is External Information Search
                        "rational_explanations": "Your rational"
                      }
    """
    prompt_1 = f"""
Agent planner re-generation

Task: Re-Develop a Customized Investigation Planner for agent workflow.

Final Goal: Fraud detection, i.e., predicting correctly whether the current order is fraud or not.

Instructions: You are given a list of previous draft planners. This list of drafts have not been executed yet but were evaluated by a reward model whose job was to predict the probability of whether the draft planner would lead to achieving the final goal or not. Your task is to reflect on these reward feedbacks (one reward feedback for each previous planner) and improve the planner. Based on the order information, previous plans, the provided reward feedbacks, and the evaluation criteria; revise the reasoning module if needed and produce a better planner that can lead to tackling the final goal. Your planner will be interpreted and executed, so be precise and follow the formatting instructions. 

Investigation Tasks Available (not in a sequential order):
a. <Task1>Recent order history</Task1>
b. <Task2>Payment&Address information</Task2>
c. <Task3>Sign-in actions</Task3>
d. <Task4>Related customer connections</Task4>
e. <Task5>Recent Annotations</Task5>
f. <Task6>External Information Search</Task6>

We have prepared 6 agents:
a. <agent1>Recent Order Agent</agent1>,
b. <agent2>Payment&Address Agent</agent2>,
c. <agent3>Sign-in Event Agent</agent3>,
d. <agent4>Related Customers Agent</agent4>,
e. <agent5>Recent Annotation Agent</agent5>,
f. <agent6>Tool Agent</agent6>. 

Requirements for Priority Determination:
- Analyze the unique characteristics of the incoming order information.
- Justify why certain investigation steps should be prioritized.
- Explain potential risk indicators driving the investigation sequence.
- Provide a clear, logical reasoning for the proposed workflow.
- Please note that payment methods section is the recent payment methods, and contains the payment for current transaction.

Specific Evaluation Criteria:
- Guidelines: {guidelines}
- High-Value Order considerations: {instructions}, {hvo}
- General Security Indicators: {gsi}
- Related Customers Analysis: {rc}

Incoming Order Information:
<incoming_order>{task}</incoming_order>

Previous Plans and corresponding Reward Information:
<plans_and_rewards>
"""
    prompt_2 = '\n'.join(f"Plan {i+1}: '{plan}'\nReward: {reward}\n" 
                  for i, (plan, reward) in enumerate(zip(previous_plan, reward)))

    prompt_3 = f"""</plans_and_rewards>
<formatting_instruction>
Generate a dynamic, order-specific investigation priority based on your reasoning module that demonstrates adaptive agent workflow, 
1. For different orders, dynamically determines the most 3 appropriate available investigation steps.
2. Please only return your task planner into json format in xml tag <json></json>, as shown in {json_example}.
3. Provide a detailed rationale for the proposed investigation priority and give reasons for skipped tasks after the task planner which should start with '\nKey Resoning Points: \n'.
</formatting_instruction>

Some important points to consider for generating a planner are: 
1. Since not all investigation steps are necessary for each incoming order, and we also want to optimize the investigation steps, please only list the most 3 important steps for which risk signals are more than safe signals.
2. For each investigation step, we will assign an agent to solve it. If you need the External Information Search task, call tool agent, and provide the search_term you want to use.
3. Additionally, for the external information search task, we can only provide search results for customer name, address, email and ip address. Also, not all orders need external information search. Therefore, please skip it unless you really need it because search tool sometimes will also introduce noises.
4. For veteran customer, consider this question, is recent order history more important than external tools?
5. The assigned agents are permutation invariant. So just flipping their order would not change the final goal outcome. Hence, if you think that the current agents are not capable of solving the final task, please change at least one assigned agent to ensure that the final goal is achieved.
"""
    prompt = prompt_1 + prompt_2 + prompt_3

    #print('Generate prompt: ', prompt)
    selected_modules = model(prompt)
    return selected_modules
    

# Here are some examples for order investigations:
# <example> {task_examples} </example>
def implement_reasoning_structure(model: Callable, selected_modules: str, task_examples: str, guidelines: str, instructions: str, hvo: str, gsi: str, rc: str) -> str:

    """
    Implement the selected reasoning modules into an actionable reasoning structure.

    Args:
        model (Callable): The language model function to use.
        selected_modules (str): Selected reasoning modules.
        task_examples (str): String of task examples.

    Returns:
        str: Implemented reasoning structure in JSON format.
    """
    json_example = """
    {
        "Current Order": {
            "Step 1": {
                "Action": "",
                "Reasoning": "",
                "Effect on Risk Assessment": ""
            },
            "Step 2": {
                "Action": "",
                "Reasoning": "",
                "Effect on Risk Assessment": ""
            },
            // Additional steps as needed
        },
        "Recent Order": {
            "Step 1": {
                "Action": "",
                "Reasoning": "",
                "Effect on Risk Assessment": ""
            },
            "Step 2": {
                "Action": "",
                "Reasoning": "",
                "Effect on Risk Assessment": ""
            },
            // Additional factors as needed
        },
        "Sign-in Actions": {
            "Step 1": {
                "Action": "",
                "Reasoning": "",
                "Effect on Risk Assessment": ""
            },
            "Step 2": {
                "Action": "",
                "Reasoning": "",
                "Effect on Risk Assessment": ""
            },
            },
            
        "Related Customers": {
            "Step 1": {
                "Action": "",
                "Reasoning": "",
                "Effect on Risk Assessment": ""
            },
            "Step 2": {
                "Action": "",
                "Reasoning": "",
                "Effect on Risk Assessment": ""
            },
            
        "Incomplete Information": {
            "Missing Elements": "",
            "Impact on Assessment": ""
        },
        
    }
    """

    prompt = f"""
    Operationalize the reasoning modules into a step-by-step reasoning plan in JSON format for the fraud detection task. 

    Example of a reasoning step-by-step plan structure (note this is for a different task and should be adapted):
    {json_example}

    Reasoning Modules:
    {selected_modules}

    Task Examples:
    {task_examples}
    
    The task examples provide similar tasks that can be solved using reasoning modules, along with the corresponding annotations and suggested actions by human investigators.

    General guidelines and instructions for human investigators to evaluate the order are as follows. Please use them as applicable: 
    - Guidelines: {guidelines}
    - High-Value Order considerations (HVO) and order velocity: {instructions}, {hvo} 
    - General Security Indicators (GSI): {gsi}
    - Related Customers (RC): {rc}
    - Orders with test email IDs that contain terms such as 'test-tipoca' are considered safe. The accounts in those cases are purely created for testing by Amazon employees. You can assume that the orders from test accounts are safe, and 'Pass' such orders.

    Implement a reasoning structure, based on the reasoning modules, for solvers to follow step-by-step and arrive at correct answers for fraud detection in Amazon orders. 
    Adapt the JSON structure to fit the fraud detection task, ensuring it includes key elements such as Order Analysis, Risk Factors, Contextual Exception, and Action Recommendation.
    Do not work out the solution for any specific task and do not ignore any reasoning modules. 
    Make the JSON structure generalizable for fraud detection tasks, not specific to the examples shared.
    Limit the JSON structure to a maximum of 3 levels of nesting for clarity.
    Include sections for handling incomplete information, confidence levels, and escalation criteria.

    The output must be in JSON format without explanation.
    """
    reasoning_structure = model(prompt)
    return reasoning_structure


# STAGE 2

def execute_reasoning_structure(model: Callable, reasoning_structure: str, task_instance: str, task_examples: str, guidelines: str, instructions: str, hvo: str, gsi: str, rc: str, answer_format: str = "") -> str:
    """
    Execute the reasoning structure to solve a specific task instance.

    Args:
        model (Callable): The language model function to use.
        reasoning_structure (str): The reasoning structure to follow.
        task_instance (str): The specific task to solve.
        answer_format (str): Desired format for the answer.

    Returns:
        str: Solution generated by the model.
    """
    prompt = f"""
    Reasoning Structure:
    {reasoning_structure}
    
    Task Examples:
    {task_examples}
    
    The task examples provide similar tasks that can be solved using reasoning structure, along with the corresponding annotations and suggested actions by human investigators.

    General guidelines and instructions for human investigators to evaluate the order are as follows. Please use them as applicable: 
    - Guidelines: {guidelines}
    - High-Value Order considerations (HVO) and order velocity: {instructions}, {hvo} 
    - General Security Indicators (GSI): {gsi}
    - Related Customers (RC): {rc}
    - Orders with test email IDs that contain the term 'test-tipoca' are considered safe. The accounts in those cases are purely created for testing by Amazon employees. You can 'Pass' such orders.
    
    
    Task:
    {task_instance}
    
    Follow the step-by-step reasoning plan in 'Reasoning Structure' to correctly solve the task. 
    
    Fill in the values, following the keys in JSON, by reasoning specifically about the task given. 
    
    We have prepared 5 agents, <agent1>Current Order Agent</agent1>, <agent2>Recent Order Agent</agent2>, <agent3>Sign-in Event Agent</agent3>, <agent4>Related Customers Agent</agent4>, <agent5>Tool Agent</agent5>. For each secondary-level key, please insert a key as 'agent', value is the agent name you want to use. The agent in step1 and step 2 for each category must be the same. And if you need tool agent in section 'IncompleteInformation'.
    
    Please note that if any information is not available or labelled CONFIDENTIAL, that does not qualify as a risky signal. It just means that the information is not available. Please ignore the unavailable information while solving the task.
    
    While solving the task, do not simply rephrase the keys in JSON. 
    
    The output format must be JSON that is provided in the 'Reasoning Structure'. 
    
Keep the step-by-step analysis concise yet comprehensive.
    
    
    In your analysis, explicitly reference the provided guidelines and examples where relevant in each section as the explanation in the json. The final output only show the json, no other things.

    """

    solution = model(prompt)
    return solution



# #     prompt = f"""
    
# #     Suppose you are given the information related to an order placed by a customer at Amazon.com.
    
# #     The information may contain the current order summary, customer's order history, customer's sign in history, details of customers related to the current customer, customer's previous orders' annotations etc.
    
# #     Usually, we follow these investigation steps based on the given information.
    
# #     1. The investigation starts by checking customer information #(只用这里面list的items）
# #     2. It then proceeds to review:

# #         a. Current order details
# #         b. Recent order history
# #         c. Payment information
# #         d. Sign-in actions
# #         e. Related customer connections

# #     3. The process then moves to external information gathering if more information needed:

# #         a. External searches (Google)
# #             a1. Searching customer name
# #             a2. Searching customer email
# #             a3. Searching customer IP address

# #         b. Address checks using Google Maps

# #             b1. Billing address verification
# #             b2. Shipping address verification

# #         c. Using Pipl API for additional information gathering
    
# #     The task is to find whether the order contains fraudulent activities and suggest one of the following four actions: Sanitize, Hold, Pass, or Fraud. 
    
# #     During the investigation steps, general guidelines and instructions for human investigators to evaluate the order are as follows. Please use them as applicable: 
# #     - Guidelines: {guidelines}
# #     - High-Value Order considerations (HVO) and order velocity: {instructions}, {hvo} 
# #     - General Security Indicators (GSI): {gsi}
# #     - Related Customers (RC): {rc}
    
# #     Orders with test email IDs that contain terms such as 'test-tipoca' are considered safe. The accounts in those cases are purely created for testing by Amazon employees. You can assume that the orders from test accounts are safe, and 'Pass' such orders. Please add a reasoning module for this exception.
    
# #     Please note that if any order information is not available or labelled CONFIDENTIAL, that does not qualify as a risky signal. It just means that the information is not available. Please ignore the unavailable information.

# #     Here are a few examples with annotations and suggested actions by human investigators:
# #     <examples>{task_examples}</examples>
    
# #     Using the incoming order information:
# #     <incoming_order>{task}</incoming_order>

# #     follow the investigation steps investigation guidelines, and examples, please generate a set of high-level reasoning modules or strategies that could be useful for solving these fraud detection tasks, also please add "Recommended Investigation Priority (Most to Least Critical)".
#     """