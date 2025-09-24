from datetime import datetime
import random

from aalpy import MealyMachine
from aalpy.automata import LearningTreeState, MealyState
from aalpy.base import SUL
from aalpy.base import Oracle

import logging
from functools import wraps

# Logger setup
logger = logging.getLogger("MyLogger")
logger.setLevel(logging.WARN)

ch = logging.StreamHandler()
formatter = logging.Formatter('[%(funcName)s] %(message)s')
ch.setFormatter(formatter)
logger.addHandler(ch)

# Decorator for auto start/end logs
def log_function(func):
    @wraps(func)
    def wrapper(*args, **kwargs):
        logger.info(f"--- START {func.__name__.upper()} ---")
        result = func(*args, **kwargs)
        logger.info(f"--- END {func.__name__.upper()} ---")
        return result
    return wrapper

class SymmetricMatrix:
  def __init__(self):
    self._data = {}

  def _key(self, a, b):
    return frozenset([a, b])

  def set(self, a, b, value):
    self._data[self._key(a, b)] = value

  def get(self, a, b, default=None):
    return self._data.get(self._key(a, b), default)

  def remove(self, a, b):
    self._data.pop(self._key(a, b), None)

  def __contains__(self, pair):
    a, b = pair
    return self._key(a, b) in self._data

  def items(self):
    return self._data.items()

  def count_keys_with(self, element):
    return sum(1 for key in self._data if element in key)

  def __str__(self):
    return str(self._data)

class LearningTree(MealyMachine):
  def __init__(self, sul: SUL, eq_oracle: Oracle):
    self.eq_oracle = eq_oracle
    self.SUL = sul
    self.id_count = -1
    self.base = set()
    self.frontier = set()
    self.identified_dict = {} # {f_state : b_state}
    self.apartness_dict = SymmetricMatrix() # {(state_a, state_b) : witness}
    self.test_data = {'rule1':0, 'rule2':0, 'rule3':0, 'rule4':0, 'io_query':0, 'eq_query':0, 'start_time': '', 'end_time': ''}
    self.learned = False
    self.cex_proc_dict = {} # f_state : b_state

    initial_state = LearningTreeState(self.get_id())
    self.add_to_base(initial_state)
    super().__init__(initial_state, [initial_state])

  def visualize(self, path='LearnedModel', file_type='pdf', display_same_state_transitions=True):
    MealyMachine(self.initial_state, self.states).visualize(path, file_type, display_same_state_transitions)

  def access(self, state): 
    if state is self.initial_state:
      return tuple()
    else:
      path = self.get_shortest_path(self.initial_state, state)
      return path

  def get_id(self):
    self.id_count += 1
    new_id = f's{self.id_count}'
    return new_id

  def grow_new_state(self):
    state = LearningTreeState(self.get_id())
    self.states.append(state)
    return state

  def add_to_base(self, state):
    self.base.add(state)
    state.is_base = True

    self.frontier.discard(state)
    state.is_frontier = False

    # Update identified_dict
    self.identified_dict = {
      f_state: b_state
      for f_state, b_state in self.identified_dict.items()
      if self.apart(f_state, state) and f_state is not state
    }
    for f_state in self.frontier:
      if f_state not in self.identified_dict:
        f_state.identified = None

    # Update frontier
    for f_state in state.transitions.values():
      self.add_to_frontier(f_state)

  def add_to_frontier(self, state):
    self.frontier.add(state)
    state.is_frontier = True

  def apart(self, state_0, state_1):
    # Check if known
    if known := self.apartness_dict.get(state_1, state_0):
      logger.info(f"{state_0.state_id} # {state_1.state_id} : {known}")
      return known

    # Calculate if apart. Code taken from aalpy codebase and modified
    to_explore = [(state_0, state_1, [])]
    while to_explore:
      (curr_s1, curr_s2, prefix) = to_explore.pop(0)
      for letter in self.eq_oracle.alphabet:
        if letter in curr_s1.transitions and letter in curr_s2.transitions:
          o1 = self.output_step(curr_s1, letter)
          o2 = self.output_step(curr_s2, letter)
          new_prefix = prefix + [letter]
          if o1 != o2:
            # Save in apartness_dict
            self.apartness_dict.set(state_1, state_0, new_prefix)
            logger.info(f"{state_0.state_id} # {state_1.state_id} : {new_prefix}")
            return new_prefix
          else:
            next_s1 = curr_s1.transitions[letter]
            next_s2 = curr_s2.transitions[letter]
            to_explore.append((next_s1, next_s2, new_prefix))

    logger.info(f"{state_0.state_id} # {state_1.state_id} : not apart")
    return None

  def add_edges(self, new_edges, curr_state = None):
    if not curr_state:
      curr_state = self.initial_state
    
    for i_letter, o_letter in new_edges:

      if curr_state in self.identified_dict:
        self.identified_dict.pop(curr_state)
        curr_state.identified = None

      # Check if it is an existing edge
      if i_letter in curr_state.output_fun:
        assert curr_state.output_fun[i_letter] == o_letter
        curr_state = curr_state.transitions[i_letter]
        continue

      # New edge
      n_state = self.grow_new_state()
      self.add_edge(curr_state, i_letter, o_letter, n_state)
      if curr_state.is_base:
        self.add_to_frontier(n_state)

      curr_state = n_state

  @staticmethod
  def add_edge(state_from, i_letter, o_letter, state_to):
    logger.info(f"{state_from.state_id} : {i_letter}{o_letter} : {state_to.state_id}")
    state_from.transitions[i_letter] = state_to
    state_from.output_fun[i_letter] = o_letter

  def build_hypothesis(self, alphabet):
    self.cex_proc_dict.clear()
    equiv_states = {} # {tree_state : hypothesis_state}
    states_to_link = {} # {tuple(state_from, state_to) : [letter_1, letter_2, ...]}
    id_count = 0
    first_state = MealyState(f's{id_count}')
    hypothesis = MealyMachine(first_state, [first_state])
    logger.info(f"Initial state added: {first_state.state_id}")
    equiv_states[self.initial_state] = first_state
    states_to_copy = [self.initial_state]

    while states_to_copy:
      current_state = states_to_copy.pop()

      for i_letter, next_state in current_state.transitions.items():
        state_to = None

        if next_state.is_base:
          id_count += 1
          new_state = MealyState(f's{id_count}')
          states_to_copy.append(next_state)
          equiv_states[next_state] = new_state
          hypothesis.states.append(new_state)
          state_to = new_state

        # next_state is FRONTIER from here
        elif next_state in self.identified_dict:
          identified_state = self.identified_dict[next_state]
          self.cex_proc_dict[next_state] = identified_state
          try:
            state_to = equiv_states[identified_state]
          except KeyError:
            states_to_link.setdefault((current_state, identified_state), []).append(i_letter)
        else:
          for b_state in self.base:
            if not self.apart(b_state, next_state):
              self.cex_proc_dict[next_state] = b_state
              try:
                state_to = equiv_states[b_state]
              except KeyError:
                states_to_link.setdefault((current_state, b_state), []).append(i_letter)
              break
        if state_to:
          self.add_edge(equiv_states[current_state], i_letter, current_state.output_fun[i_letter], state_to)

    for (state_form, state_to), i_list in states_to_link.items():
        for i_letter in i_list:
          self.add_edge(equiv_states[state_form], i_letter, state_form.output_fun[i_letter], equiv_states[state_to])

    for state in hypothesis.states:
      if len(state.output_fun) != len(alphabet):
        assert False

    return hypothesis

  def rule1(self):
    for f_state in self.frontier.copy():
      if not f_state.transitions: continue

      # Update apartness
      for b_state in self.base:
        self.apart(b_state, f_state)

      # Check if f_state is isolated
      if len(self.base) - self.apartness_dict.count_keys_with(f_state) == 0:
        self.learned = True
        self.add_to_base(f_state)
        self.test_data['rule1'] += 1

  def rule2(self):
    for b_state in self.base:
      missing_letters = set(self.eq_oracle.alphabet) - set(b_state.transitions.keys())

      # Check for missing edge
      if len(missing_letters) <= 0: continue

      # Add missing edges
      self.learned = True
      access = self.access(b_state)
      for letter in missing_letters:
        input_seq = access + (letter,)
        io_response = self.SUL.io_query(input_seq)
        self.test_data['io_query'] += 1
        self.add_edges(io_response)
        self.test_data['rule2'] += 1

  def rule3(self):
    for f_state in self.frontier:
      if not f_state.transitions: continue
      if f_state in self.identified_dict: continue

      not_apart_b_states = []
      for b_state in self.base:
        if not self.apart(b_state, f_state):
          not_apart_b_states.append(b_state)

      # isolated
      if len(not_apart_b_states) == 0: continue

      # identified
      if len(not_apart_b_states) == 1:
        identified = not_apart_b_states.pop()
        self.identified_dict[f_state] = identified
        f_state.identified = identified
        self.learned = True
        continue

      # learn
      self.learned = True
      self.test_data['rule3'] += 1
      b_state_0 = not_apart_b_states[0]
      b_state_1 = not_apart_b_states[1]
      witness = self.apart(b_state_0, b_state_1)

      io_response = self.SUL.io_query(self.access(f_state) + tuple(witness))
      self.test_data['io_query'] += 1
      self.add_edges(io_response)

      if len(not_apart_b_states) == 2:
        if not self.apart(b_state_0, f_state):
          self.identified_dict[f_state] = b_state_0
          f_state.identified = b_state_0
        else:
          self.identified_dict[f_state] = b_state_1
          f_state.identified = b_state_1

  def rule4(self):
    if not self.base_complete():
      return None

    if not self.no_isolated_f_states():
      return None

    self.test_data['rule4'] += 1
    hypothesis = self.build_hypothesis(self.eq_oracle.alphabet)
    cex = self.eq_oracle.find_cex(hypothesis)
    self.test_data['eq_query'] += 1

    if not cex:
      return hypothesis

    self.proc_counter_ex(list(cex))

    return None

  def proc_counter_ex(self, cex):
    curr_t = self.initial_state
    flag = True

    while cex:
      if flag:
        io_list = self.SUL.io_query(self.access(curr_t) + tuple(cex))
        self.add_edges(io_list)
        flag = False

      i_letter = cex.pop(0)
      curr_t = curr_t.transitions[i_letter]
      
      if curr_t in self.cex_proc_dict.keys():
        flag = True
        curr_t = self.cex_proc_dict[curr_t]

  def base_complete(self):
    for b_state in self.base:
      missing_letters = set(self.eq_oracle.alphabet) - set(b_state.transitions.keys())
      if missing_letters:
        return False
    return True

  def no_isolated_f_states(self):
    for f_state in self.frontier:
      not_apart_b_states = []
      for b_state in self.base:
        if not self.apart(b_state, f_state):
          not_apart_b_states.append(b_state)

      # isolated
      if len(not_apart_b_states) == 0:
        return False
    return True

def run_Lsharp(sul: SUL, eq_oracle: Oracle, fix_strategy: bool = True):
  l_tree = LearningTree(sul, eq_oracle)
  l_tree.test_data['start_time'] = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
  while True:
    if fix_strategy:# FIX strategy
      l_tree.learned = False
      l_tree.rule1()
      l_tree.rule2()
      l_tree.rule3()
      if not l_tree.learned:
        hypothesis = l_tree.rule4()
        if hypothesis:
          l_tree.test_data['end_time'] = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
          return hypothesis, l_tree.test_data

    else: # RANDOM strategy
      next_rule = random.randint(1, 4)
      match next_rule:
        case 1:
          l_tree.rule1()
        case 2:
          l_tree.rule2()
        case 3:
          l_tree.rule3()
        case 4:
          hypothesis = l_tree.rule4()
          if hypothesis:
            l_tree.test_data['end_time'] = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
            return hypothesis, l_tree.test_data
          
