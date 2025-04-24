import time
import dill as pickle
from abc import abstractmethod, ABC

from aalpy import MealyMachine, RandomWMethodEqOracle, run_Lstar, bisimilar, load_automaton_from_file, \
  PerfectKnowledgeEqOracle, generate_random_mealy_machine, AutomatonSUL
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

# Brainstorm make list prioritize then implement
# Count the queries
# Writing
#   Fix feedback
#   Write about what we are talking, optimisations - what I have implemented/ what I have not implementedke

class LearningTree(MealyMachine):
  def __init__(self, sul: SUL, eq_oracle: Oracle):
    self.eq_oracle = eq_oracle
    self.SUL = sul
    self.id_count = -1
    self.base = set()
    self.frontier = set()
    self.identified_dict = {} # {f_state : b_state}
    self.apartness_dict = SymmetricMatrix() # {(state_a, state_b) : witness}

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

  def add_edges(self, new_edges):
    curr_state = self.initial_state
    for i_letter, o_letter in new_edges:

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

  def add_edge(self, state_from, i_letter, o_letter, state_to):
    logger.info(f"{state_from.state_id} : {i_letter}{o_letter} : {state_to.state_id}")
    state_from.transitions[i_letter] = state_to
    state_from.output_fun[i_letter] = o_letter

  @log_function
  def build_hypothesis(self, alphabet):
    equiv_states = {} # {tree_state : hypothesis_state}
    states_to_link = {} # {tree_state : {tree_state : letter}}
    count = 0

    def add_edge(state_from, letter, output, state_to):
      state_from.transitions[letter] = state_to
      state_from.output_fun[letter] = output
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
        if t_state.is_base:
          count += 1
          new_h_state = MealyState(f's{count}')
          missing_states.append(t_state)
          equiv_states[t_state] = new_h_state
          hypothesis.states.append(new_h_state)
          state_to = new_h_state
        if next_state.is_base:
          id_count += 1
          new_state = MealyState(f's{id_count}')
          states_to_copy.append(next_state)
          equiv_states[next_state] = new_state
          hypothesis.states.append(new_state)
          state_to = new_state
          logger.info(f"Base state to add: {next_state.state_id} : {state_to.state_id}")
        elif next_state in self.identified_dict:
          identified_state = self.identified_dict[next_state]
          try:
            state_to = equiv_states[identified_state]
            logger.info(f"Identified state to add: {next_state.state_id} : {state_to.state_id}")
          except KeyError:
            states_to_link.setdefault((current_state, identified_state), []).append(i_letter)
            logger.info(f"Identified state to link: {next_state.state_id} : {identified_state.state_id}")
        else:
          # TODO Check if identified
          for b_state in self.base:
            if not self.apart(b_state, next_state):
              try:
                state_to = equiv_states[b_state]
                logger.info(f"Frontier state to add: {next_state.state_id} : {state_to.state_id}")
              except KeyError:
                states_to_link.setdefault(curr_t_state,{}).setdefault(b_state, []).append(letter)
                states_to_link.setdefault((current_state, b_state), []).append(i_letter)
                logger.info(f"Frontier state to link: {next_state.state_id} : {b_state.state_id}")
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
        self.add_to_base(f_state)

  def rule2(self):
    for b_state in self.base:
      difference = set(self.eq_oracle.alphabet) - set(b_state.transitions.keys())

      # Check for missing edge
      if len(difference) <= 0: continue

      # Add missing edges
      access = self.access(b_state)
      for letter in difference:
        input_seq = access + (letter,)
        io_response = self.SUL.io_query(input_seq)
        self.add_edges(io_response)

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
        continue

      # learn
      b_state_0 = not_apart_b_states[0]
      b_state_1 = not_apart_b_states[1]
      witness = self.apart(b_state_0, b_state_1)

      io_response = self.SUL.io_query(self.access(f_state) + tuple(witness))
      self.add_edges(io_response)

      if len(not_apart_b_states) == 2:
        if not self.apart(b_state_0, f_state):
          self.identified_dict[f_state] = b_state_0
          f_state.identified = b_state_0
        else:
          self.identified_dict[f_state] = b_state_1
          f_state.identified = b_state_1

  def rule4(self):
    hypothesis = self.build_hypothesis(self.eq_oracle.alphabet)
    cex = self.eq_oracle.find_cex(hypothesis)

    if not cex:
      return hypothesis

    self.add_edges(self.SUL.io_query(cex))
    return None

def run_Lsharp(sul: SUL, eq_oracle: Oracle):
  start_time = time.time()
  l_tree = LearningTree(sul, eq_oracle)
  while True:
    base_len = len(l_tree.base)
    tree_len = len(l_tree.states)

    l_tree.rule1()
    l_tree.rule2()
    l_tree.rule3()

    if base_len == len(l_tree.base) and tree_len == len(l_tree.states):
      hypothesis = l_tree.rule4()
      if hypothesis:
        total_time = time.time() - start_time
        print(f'Total time: {total_time}')
        return hypothesis

class AbstractVendingMachine(ABC):

    @abstractmethod
    # user can add any coin (0.5, 1, 2)
    # you can experiment with more to better understand how automata learning works, but it is not necessary
    def add_coin(self, coin):
        pass

    @abstractmethod
    # possible orders are 'coke', 'peanuts', 'water'
    def push_button(self, order):
        pass

    @abstractmethod
    def reset(self):
        pass

class VendingMachineSUL(SUL):
  def __init__(self, vending_machine: AbstractVendingMachine):
    super().__init__()
    self.vendingMachine = vending_machine
    self.alphabet = ['add_coin_0.5', 'add_coin_1', 'add_coin_2', 'get_coke', 'get_water', 'get_peanuts']

  def pre(self):
    self.vendingMachine.reset()

  def post(self):
    self.vendingMachine.reset()

  def step(self, letter):
    if 'add_coin_' in letter:
      return self.vendingMachine.add_coin(float(letter.split('_')[-1]))
    else:
      return self.vendingMachine.push_button(letter.split('_')[-1])

# with open("/home/mucki/Repos/qs-ss24/assignment_3/black_box_impl/vending_machine_tamim.pickle", 'rb') as f:
#   model = pickle.load(f)

alphabet = ['A', 'B'] # , 'C', 'D', 'E', 'F'
mealy = generate_random_mealy_machine(10, input_alphabet=alphabet, output_alphabet=['a', 'b']) # , 'c', 'd', 'e', 'f'
star_sul = AutomatonSUL(mealy)
sharp_sul = AutomatonSUL(mealy)

# sul = VendingMachineSUL(model)
star_eq_oracle = RandomWMethodEqOracle(alphabet, star_sul, 1000, 1000)
# eq_oracle = PerfectKnowledgeEqOracle(alphabet, sul, mealy)
l_star_automata = run_Lstar(star_eq_oracle.alphabet, star_sul, star_eq_oracle, 'mealy', print_level=0)
sharp_eq_oracle = RandomWMethodEqOracle(alphabet, sharp_sul, 1000, 1000)
# eq_oracle = PerfectKnowledgeEqOracle(alphabet, sul, mealy)
lsharp_automata = run_Lsharp(sharp_sul, sharp_eq_oracle)

print(f"Differences between l_star and l_sharp learned automatons: {bisimilar(mealy, lsharp_automata, return_cex=True)}")

print("SHARP data")
print(f"Oracle queries = {sharp_eq_oracle.num_queries}. SUL queries = {sharp_sul.num_queries}")

print("STAR data")
print(f"Oracle queries = {star_eq_oracle.num_queries}. SUL queries = {star_sul.num_queries}")
