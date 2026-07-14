import math
import random
from collections import defaultdict
from abc import ABC, abstractmethod
from typing import Optional
from .planner_mcts_node import PlannerMCTSNode
from .environment import Environment


## Parent class for MCTS Tree Creation
class PlannerMCTS:
    def __init__(self, w_exp=1, discount=1, prior=True, aggr_reward='sum', aggr_child='max', data_stat="", order_prompt="", max_replanning=3):
        self.Q: dict[PlannerMCTSNode, float] = defaultdict(lambda:0.)
        self.N: dict[PlannerMCTSNode, int] = defaultdict(lambda:0)
        self.M: dict[PlannerMCTSNode, float] = defaultdict(lambda:-math.inf)
        self.children = dict()
        self.w_exp = w_exp
        self.discount = discount
        self.prior = prior
        self.aggr_reward = aggr_reward
        self.aggr_child = aggr_child
        self.global_plan_reward_list = []
        self.env = Environment(data_stat, order_prompt, max_replanning)
        self.max_depth = 3
        self.root = self.init_root()

    ## Creates the root node
    def init_root(self):
        plan_output, plan = self.env.get_init_action()
        _, _, _, reward, done = self.env.step(plan, plan_counter=0)
        current_path_plans_and_rewards = [{"plan": plan, "reward": reward}]
        #print('Init ROOT plan and rewards: ', current_path_plans_and_rewards, '\n\n\n\n\n')
        self.global_plan_reward_list.append(current_path_plans_and_rewards)
        selected_agents = set(task["assigned_agent"] for task in plan_output)
        
        return PlannerMCTSNode(current_path_plans_and_rewards, depth=0, max_depth=self.max_depth, parent=None, reward=reward, selected_agents=selected_agents, plan=plan, plan_output=plan_output)

    ## Retrieves the root node
    def get_root(self):
        self.root.print()
        return self.root

    ## One step of MCTS
    def rollout(self, node: PlannerMCTSNode):
        print('In rollout')
        if self.prior:
            print('In prior')
            path = self._select_prior(node)
        else:
            print('Outside prior')
            path = self._select(node)
            self._expand(path[-1])
            self._simulate(path)
        self._back_propagate(path)
        print('Returning from rollout')

    ## Prior based selection to exploit the knowledge acquired to deal with the huge LLM output space
    def _select_prior(self, node: PlannerMCTSNode):
        path = [node]
        while not node.is_terminal():
            print('Expanding Node...')
            self._expand(node)
            print('Expanded Node...')
            print('Here')
            if len(self.children[node]) == 0:
                print(len(self.children))
                print('Retunrning due to no child')
                return path
            print('UCT Selecting...')
            node = self._uct_select(node)
            print('UCT Selected...')
            path.append(node)
        print('Here 1')
        print('Expanding...')
        self._expand(node)
        print('Expanded...')
        return path

    ## Selection akin to typical MCTS step
    def _select(self, node: PlannerMCTSNode):
        path = []
        while True:
            path.append(node)
            if node not in self.children or node.is_terminal():
                return path
            for child in self.children[node]:
                if child not in self.children.keys():
                    path.append(child)
                    return path
            node = self._uct_select(node)

    ## Expansion akin to typical MCTS step
    def _expand(self, node: PlannerMCTSNode):
        print('Length of global plans and rewards: ', len(self.global_plan_reward_list))
        if node not in self.children:
            print('In _expand..')
            self.children[node] = node.find_children(self.global_plan_reward_list, self.env)  # pass the global one here
            print('Printing children...')
            for child in self.children[node]:
                child.print()
            print('Printed children...')
        else:
            print('Node has been expanded before...')
        print('Returning from _expand..')

    ## Simulation akin to typical MCTS step
    @staticmethod
    def _simulate(path: list[PlannerMCTSNode]):
        node = path[-1]
        while not node.is_terminal():
            node = node.find_one_child()
            if node:
                path.append(node)
            else:
                break

    ## Check for terminal node
    def max_terminal(self, cur: PlannerMCTSNode):
        if cur.is_terminal():
            if cur.visited:
                return cur, cur.reward
            else:
                return cur, -math.inf
        if cur not in self.children:
            return cur, -math.inf
        max_n, max_r = max((self.max_terminal(child) for child in self.children[cur]), key=lambda x: x[1])
        return max_n, max_r + cur.reward

    ## Reward returner for terminal nodes
    def max_mean_terminal(self, cur: PlannerMCTSNode, sum=0., cnt=0):
        if cur.is_terminal():
            if cur.visited:
                return cur, (sum + cur.reward) / (cnt + 1)
            else:
                return cur, -math.inf
        if cur not in self.children or not self.children[cur]:
            return cur, -math.inf
        
        
        return max((self.max_mean_terminal(child, sum + cur.reward, cnt + 1) for child in self.children[cur]), key=lambda x: x[1])

    ## Backpropagation for MCTS
    def _back_propagate(self, path: list[PlannerMCTSNode], reward=0.):
        coeff = 1
        for node in reversed(path):
            reward = reward * self.discount + node.reward
            coeff = coeff * self.discount + 1
            if self.aggr_reward == 'mean':
                c_reward = reward / coeff
            else:
                c_reward = reward
            if node not in self.N:
                self.Q[node] = c_reward
            else:
                self.Q[node] += c_reward
            self.N[node] += 1
            self.M[node] = max(self.M[node], c_reward)

    ## UCT Tree Construction
    def _uct(self, node: PlannerMCTSNode, log_n_f: float):
        # print("# in _uct (reward, uct)")
        if self.prior and self.N[node] == 0:
            # print("## unexplored: ", node.reward, node.reward + self.w_exp * math.sqrt(log_n_f))
            return node.reward + self.w_exp * math.sqrt(log_n_f)
        if self.aggr_child == 'max':
            # print("## explored: ", self.N[node], self.M[node], self.w_exp * math.sqrt(log_n_f / self.N[node]))
            return self.M[node] + self.w_exp * math.sqrt(log_n_f / self.N[node])
        elif self.aggr_child == 'mean':
            return self.Q[node] / self.N[node] + self.w_exp * math.sqrt(log_n_f / self.N[node])
    
    ## UCT Node Selection
    def _uct_select(self, node: PlannerMCTSNode):
        if self.prior and self.N[node] == 0:
            log_n = math.log(1)
        else:
            log_n = math.log(self.N[node])
        return max(self.children[node], key=lambda n: self._uct(n, log_n))