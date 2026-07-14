from tqdm import tqdm
import copy


## The below class is how one node of MCTS tree would look like.
class PlannerMCTSNode():
    def __init__(self, current_path_plans_and_rewards, depth, max_depth=3, parent: 'PlannerMCTSNode' = None, reward = 0., selected_agents=[], plan="", plan_output=""):
        self.children = []
        self.current_path_plans_and_rewards = current_path_plans_and_rewards
        self.depth = depth
        self._visited = False
        self.parent = parent
        self.max_depth = max_depth
        self.reward = reward
        self.terminal = False
        self.num_children = 4
        self.selected_agents = selected_agents
        self.selected_agents_prefix = self.selected_agents_prefix()
        self.plan = plan
        self.plan_output = plan_output
        self.reward_threshold = 0.91156226

    ## Used for the mapping from agents to their abbreviation
    def selected_agents_prefix(self):
        agents_map = {
            "Recent Order Agent": "RO",
            "Payment&Address Agent": "PA",
            "Sign-in Event Agent": "SI",
            "Related Customers Agent": "RC",
            "Recent Annotation Agent": "RA",
            "Tool Agent": "TO",        
        }
        output = []
        for i in self.selected_agents:
            output.append(agents_map[i])
        return output

    ## Used for creating the child nodes of current parent node
    def _child_node(self, current_path_plans_and_rewards, reward, selected_agents=[], plan="", plan_output=""):
        return PlannerMCTSNode(current_path_plans_and_rewards, self.depth + 1, max_depth=self.max_depth, parent=self, reward=reward, selected_agents=selected_agents, plan=plan, plan_output=plan_output)

    ## Used for generating the child nodes of current parent node
    def _get_children(self, plans_rewards_list, env):
        self._visited = True
        if self.is_terminal():
            return self.children

        plan_reward_per_child_list, plan_output_per_child_list = self.generate_new_plans_and_rewards(plans_rewards_list, env)
        for i in range(len(plan_reward_per_child_list)):
            curr_plan_reward_per_child_list = plan_reward_per_child_list[i]
            current_path_plans_and_rewards = copy.deepcopy(self.current_path_plans_and_rewards)
            current_path_plans_and_rewards.append(curr_plan_reward_per_child_list)
            selected_agents = set(task["assigned_agent"] for task in curr_plan_reward_per_child_list['plan_output'])
            self.children.append(self._child_node(current_path_plans_and_rewards, curr_plan_reward_per_child_list['reward'], selected_agents, plan=curr_plan_reward_per_child_list['plan'], plan_output=curr_plan_reward_per_child_list))
        return self.children

    ## Check if children already exist for the current parent node
    def find_children(self, plan_reward_list, env):
        if self.children:
            return self.children
        self.children = self._get_children(plan_reward_list, env)
        return self.children

    ## Check if the node is a terminal node
    def _static_terminal(self):
        print('Checking static terminal, depth: ', self.depth, ' Max Depth: ', self.max_depth, ' Reward: ', self.reward)
        if self.depth >= self.max_depth:
            self.terminal = True
            return True
        else:
            return False
    
    ## Check if this node is visited previously or not
    def visited(self):
        return self._visited

    ## Detailed functionality to check if the node is a terminal node
    def is_terminal(self):
        print('Checking static terminal, depth: ', self.depth, ' Max Depth: ', self.max_depth, ' Reward: ', self.reward)
        if self.terminal == True:
            return True
        if self.depth >= self.max_depth:
            self.terminal = True
            return True
        if self.reward > self.reward_threshold:
            self.terminal = True
            return True
        return self._static_terminal() or self.reward > self.reward_threshold

    ## Used for generating new plans and rewards for a given parent node
    def generate_new_plans_and_rewards(self, global_state, env):
        output = []
        plan_output_list = []
        selected_agents_dict = {}
        for i in range(self.num_children):
            print('Generating children #', i)
            plan_output, plan = env.get_action(global_state, self.current_path_plans_and_rewards)
            _, _, _, reward, done = env.step(plan, plan_counter=self.depth+1)
            selected_agents = set(task["assigned_agent"] for task in plan_output)
            selected_agents_tuple = tuple(selected_agents)
            selected_agents_dict[selected_agents_tuple] = done
            output.append({"plan": plan, "reward": reward})
            global_state.append({"plan": plan, "reward": reward})
            plan_output_list.append(plan_output)
        return output, plan_output_list

    ## Function for printing the information in the current node
    def print(self, file=None):
        def pprint(*args):
            if file is None:
                tqdm.write(*args)
            else:
                print(*args, file=file)
        p1 = '-' * (4 * self.depth - 4)
        prefix = ' ' * (4 * self.depth - 4)
        print('Length of current path plans: ', len(self.current_path_plans_and_rewards), ' Depth: ', self.depth)
        print(prefix, 'Reward: ', self.reward)
        print('Selected Agents: ', self.selected_agents)
        print('Is terminal? ', self.terminal)
        if not self.visited:
            return
        if self.reward < -1:
            if file is not None:
                print(prefix + question)
                # pprint(prefix + answer)
            return
        
        for child in self.children:
            print('Printing Child: ')
            child.print(file)
        if self.depth == 1:
            pprint("=" * 12)

    ## Function to set the state in the current node
    def __setstate__(self, state):
        self.__dict__.update(state)

    ## Function to get the state in the current node
    def __getstate__(self):
        state = self.__dict__.copy()
        return state