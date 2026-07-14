from model import invoke_claude_2, invoke_claude_3, invoke_mistral_large, invoke_claude_35, get_bedrock_client


class Policy:

    def __init__(self, model_name="claude_3.7", region = "us-west-2", guidelines, instructions, hvo, gsi, rc):
        """
        Initialize the Policy object.

        Args:
            model_name (str): Name of the model to use. Defaults to 'claude_3.7'.
        """

        self.model_name = model_name
        # Initialize the Bedrock client with the specified region
        get_bedrock_client(region)
        self.model = self._get_model()
        self.guidelines = guidelines
        self.instructions = instructions
        self.hvo = hvo
        self.gsi = gsi
        self.rc = rc

    def _get_model(self):
        """
        Models Supported:
        Claude2: "claude_2",
        Claude3: "claude_3",
        Claude3.5: "claude_35"
        Mistral Large: "mistral_large"

        Get the appropriate model function based on the selected model name.

        Returns:
            callable: The selected model function.

        Raises:
            ValueError: If an invalid model name is provided.
        """

        if self.model_name == "claude_3":
            return invoke_claude_3
        elif self.model_name == "claude_3.5":
            return invoke_claude_35
        elif self.model_name == "claude_3.7":
            return invoke_claude_37
        elif self.model_name == "claude_2":
            return invoke_claude_2
        elif self.model_name == "mistral_large":
            return invoke_mistral_large
        elif self.model_name == "nova_lite":
            return invoke_claude_35
        else:
            raise ValueError("Invalid model name. Choose 'claude_3.5', 'claude_3.5', 'claude_3', 'claude_2', or 'mistral_large'.")

    def get_action(state, order_info):
        plans_list = state["plans_list"]
        rewards_list = state["rewards_list"]

        if plans_list == []:
            # Initial Plan
            return self.initial_plan(order_info)
        else:
            # Replan
            return self.re_plan(plans_list, rewards_list, order_info)

    def initial_plan(self, order_info):
        prompt = f"""
        You are a prompt generator for the investigation planner module. The prompt you generate will be sent to a planner whose task is to pick 3 most important widgets from the pool of available widgets. Please ensure that the prompt you generate modifies the below information so that when the prompt you generate is sent to the planner, it is able to selecte the three best widgets form the reward feedbacks that it will recieve on the selected plan.  
        
        Objective: For the given incoming order, generate a planner through a tailored reasoning module that:
        1. For different orders, dynamically determines the most 3 appropriate available investigation steps.
        2. For each called agent, we will feed the detailed current order and customer info.
        3. For each investigation step, will assign an agent to solve it. If you need the External Information Search task, call tool agent, and provide the search_term you want to use.
        4. Provides a detailed rationale for the proposed investigation priority.
        5. Give reasons for skipped tasks.
        
        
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
    selected_modules = invoke_with_retry(model, prompt)  # model(prompt)
    return selected_modules

    def re_plan(self, plans_list, rewards_list, order_info)
        prompt = ""
        return prompt

        

        