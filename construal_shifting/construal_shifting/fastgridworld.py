from itertools import product
from frozendict import frozendict
from msdm.core.utils.gridstringutils import  string_to_element_array
from msdm.domains import GridWorld
from msdm.domains.gridworld.mdp import TERMINALSTATE
from msdm.core.mdp import TabularMarkovDecisionProcess
from msdm.core.distributions import DictDistribution
from msdm.algorithms import PolicyIteration

import numpy as np
class GridWorld2(GridWorld, TabularMarkovDecisionProcess):
    def __init__(
        self,
        tile_array,
        feature_rewards=None,
        absorbing_features=("g",),  # goal
        wall_features=("#",),       # wall
        default_features=(".",),    # empty space
        initial_features=("s",),    # start
        step_cost=-1,
        wall_bump_cost=0,
        success_prob=1.0,
        discount_rate=1.0
    ):
        """An optimized gridworld implementation """

        self.discount_rate = discount_rate

        if feature_rewards is None:
            feature_rewards = {}

        h = len(tile_array)
        w = len(tile_array[0])
        self._height = h
        self._width = w
        self.tile_array = tile_array

        # creates every position on grid + terminal state
        # i.e.: (0,0), (0,1), (0,2), ... + TERMINALSTATE
        ss = [frozendict(x=x, y=y) for x, y in product(range(w), range(h))] + [TERMINALSTATE, ]

        self._state_list = ss
        aa = [                                  # agent actions
            frozendict({'dx': 0, 'dy': 0}),     # no movement
            frozendict({'dx': 1, 'dy': 0}),     # right
            frozendict({'dx': -1, 'dy': 0}),    # left
            frozendict({'dy': 1, 'dx': 0}),     # up
            frozendict({'dy': -1, 'dx': 0})     # down
        ]
        self._action_list = aa

        obs = []
        absorbing = []
        self._absorbingStates = []
        self._walls = []
        self._initStates = []
        self._locFeatures = {}
        state_reward = []
        initial_states = []
        for x in range(w):
            for y in range(h):
                s = frozendict(x=x, y=y)        # current state / location
                y_ = h - y - 1                  # row index, GridWorld uses row 0 at bottom
                f = tile_array[y_][x]           # character at that location
                self._locFeatures[s] = f
                if f in wall_features:          # identifies walls, 1 if yes
                    obs.append(1)
                    self._walls.append(s)
                else:
                    obs.append(0)
                if f in absorbing_features:     # identifies goal
                    absorbing.append(1)
                    self._absorbingStates.append(s)
                else:
                    absorbing.append(0)
                state_reward.append(feature_rewards.get(f, 0.0) + step_cost)
                if f in initial_features:       # identifies start
                    initial_states.append(1)
                    self._initStates.append(s)
                else:
                    initial_states.append(0)
        obs = np.array(obs + [0, ])
        absorbing = np.array(absorbing + [0, ])

        state_reward = np.array(state_reward)       # finds reward of entering tile, default is -1
        s0 = np.array(initial_states + [0,])        # initial start state probabilities
        s0 = s0/s0.sum()
        self._initial_state_vec = s0

        tf = np.zeros((w*h + 1, len(aa), w*h + 1))  # probability of ending at location after transition
                                                    # makes 3D array, shape: (states, actions, next states)
                                                    # each is tf[si, ai, nsi] = P(x | s, a)

        rf = np.zeros((w*h + 1, len(aa), w*h + 1))  # reward of that transition / step
                                                    # if successful, rf[si, ai, nsi] = state_reward[nsi]
                                                    # if not, rf[si, ai, nsi] = state_reward[si] + wall_bump_cost


        am = np.zeros((w*h + 1))
        for x, y in product(range(w), range(h)):
            s = frozendict(x=x, y=y)
            si = x*h + y                            # si = current state index
            if absorbing[si]:                               # if agent on goal, next state is TERMIANALSTATE
                tf[x*h + y, :, -1] = 1
                continue
            for ai, a in enumerate(aa):             # ai = action index
                nx, ny = x + a['dx'], y + a['dy']           # finds next attempted location
                nsi = nx*h + ny                     # nsi = next state index
                if (0 <= nx < w) and (0 <= ny < h) and (not obs[nsi]):
                    tf[si, ai, nsi] = 1                     # allowed if in grid and not wall
                    rf[si, ai, nsi] = state_reward[nsi]
                else:
                    tf[si, ai, si] += 1                     # else, do not move
                    rf[si, ai, si] = state_reward[si] + wall_bump_cost
        tf[-1, :, -1] = 1 #terminal state
        self._transition_matrix = tf
        self._reward_matrix = rf
        nt = np.ones(len(ss))
        nt[-1] = 0
        self._nonterminal_state_vec = nt

        # reachability, uses matrix operations to calculate
        mp = tf.sum(axis=1)                         # takes average over all 5 actions to make transition matrix
        mp /= mp.sum(axis=1, keepdims=True)
        mp = np.nan_to_num(mp, copy=False)
        oc = np.linalg.inv(np.eye(mp.shape[0]) - .9*mp*nt[:,None])
        rs = np.einsum("sn,s->n", oc, s0) > 0
        self._reachable_state_vec = rs

    @property
    def state_list(self):
        return self._state_list
    @property
    def action_list(self):
        return self._action_list
    @property
    def initial_state_vec(self):
        return self._initial_state_vec
    @property
    def transition_matrix(self):
        return self._transition_matrix
    @property
    def reward_matrix(self):
        return self._reward_matrix
    @property
    def nonterminal_state_vec(self):
        return self._nonterminal_state_vec
    @property
    def reachable_state_vec(self):
        return self._reachable_state_vec

    def next_state_dist(self, s, a):                # probability distribution for next state
        nsprobs = self.transition_matrix[self.state_list.index(s), self.action_list.index(a), :]
        return DictDistribution(zip(self.state_list, nsprobs))

    def initial_state_dist(self):                   # which initial starting state
        return DictDistribution(zip(self.state_list, self.initial_state_vec))

    def reward(self, s, a, ns):
        return self.reward_matrix[self.state_list.index(s), self.action_list.index(a), self.state_list.index(ns)]

    def actions(self, s):                           # possible actions
        return self.action_list

    def is_terminal(self, s):
        return s == TERMINALSTATE
