

import time
import dill as pickle
from abc import abstractmethod, ABC

from aalpy import MealyMachine, RandomWMethodEqOracle, run_Lstar, bisimilar, load_automaton_from_file, \
  PerfectKnowledgeEqOracle, generate_random_mealy_machine, AutomatonSUL
from aalpy.automata import LearningTreeState, MealyState
from aalpy.base import SUL
from aalpy.base import Oracle
import logging

logging.basicConfig(
    level=logging.CRITICAL,
    format='%(message)s'
)
logger = logging.getLogger("LearningTree")

# Brainstorm make list prioritize then implement
# Count the queries
# Writing
#   Fix feedback
#   Write about what we are talking, optimisations - what I have implemented/ what I have not implementedke

class LearningTree(MealyMachine):
  def __init__(self):
    logger.debug("[INIT]\tInitializing LearningTree")
    self.id_count = -1
    self.base = []
    self.frontier = []
    self.identified_dict = {} # {f_state : b_state}
    self.apartness_dict = {} # {f_state : {b_state : witness}}

    initial_state = LearningTreeState(self.get_id())
    self.add_to_base(initial_state)
    super().__init__(initial_state, [initial_state])
    logger.debug("[INIT]\tLearningTree initialized")

  def visualize(self, path='LearnedModel', file_type='pdf', display_same_state_transitions=True):
    MealyMachine(self.initial_state, self.states).visualize(path, file_type, display_same_state_transitions)

  def access(self, state):
    logger.debug(f"[ACCESS]\tAccess path requested for state: {state.state_id}")
    if state is self.initial_state:
      logger.debug(f"[ACCESS]\tAccess path: ()")
      return ()
    else:
      path = self.get_shortest_path(self.initial_state, state)
      logger.debug(f"[ACCESS]\tAccess path: {path}")
      return path

  def get_id(self):
    self.id_count += 1
    new_id = f's{self.id_count}'
    logger.debug(f"[ID]\tGenerated new state ID: {new_id}")
    return new_id

  def add_state(self):
    state = LearningTreeState(self.get_id())
    self.states.append(state)
    logger.debug(f"[ADD]\tAdded new state: {state.state_id}")
    return state

  def add_to_base(self, b_state):
    logger.debug(f"[BASE]\tAdding state to base: {b_state.state_id}")
    self.base.append(b_state)
    try:
      self.frontier.remove(b_state)
    except ValueError:
      logger.debug(f"[BASE]\tState {b_state.state_id} not in frontier")
    b_state.is_base = True
    b_state.is_frontier = False
    for f_state in b_state.transitions.values():
      self.add_to_frontier(f_state)
    logger.debug(f"[BASE]\tState {b_state.state_id} added to base")

  def add_to_frontier(self, state):
    self.frontier.append(state)
    self.apartness_dict[state] = {}
    state.is_frontier = True
    logger.debug(f"[FRONTIER]\tAdded state to frontier: {state.state_id}")

  def apart(self, b_state, f_state, alphabet):
    logger.debug(f"[APART]\tChecking apartness: base={b_state.state_id}, frontier={f_state.state_id}")
    assert b_state.is_base
    assert f_state.is_frontier or f_state.is_base

    # Check if known
    try:
      result = self.apartness_dict[f_state][b_state]
      logger.debug(f"[APART]\tApartness cached: {result}")
      return result
    except KeyError:
      pass

    # Calculate if apart
    visited = set()
    to_explore = [(b_state, f_state, [])]
    while to_explore:
      (curr_s1, curr_s2, prefix) = to_explore.pop(0)
      visited.add((curr_s1, curr_s2))
      for i in alphabet:
        if i in curr_s1.transitions and i in curr_s2.transitions:
          o1 = self.output_step(curr_s1, i)
          o2 = self.output_step(curr_s2, i)
          new_prefix = prefix + [i]
          if o1 != o2:
            # Save in apart list
            self.apartness_dict.setdefault(f_state, {})[b_state] = new_prefix
            logger.debug(f"[APART]\tStates are apart via: {new_prefix}")
            return new_prefix
          else:
            next_s1 = curr_s1.transitions[i]
            next_s2 = curr_s2.transitions[i]
            if (next_s1, next_s2) not in visited:
              to_explore.append((next_s1, next_s2, new_prefix))
    logger.debug("[APART]\tStates are not apart")
    return None

  def add_edges(self, new_edges):
    logger.debug(f"[ADD_EDGE]\tAdding edges: {new_edges}")
    curr_state = self.initial_state
    for i_str, o_str in new_edges:

      # Remove apart relations
      if curr_state.is_base:
        for apart_dict in self.apartness_dict.values():
          apart_dict.pop(curr_state, None)
        self.identified_dict = {
          f_state: b_state for f_state, b_state in self.identified_dict.items() if b_state is not curr_state}
      if curr_state.is_frontier:
        self.identified_dict.pop(curr_state, None)
        try:
          self.apartness_dict[curr_state].clear()
        except KeyError:
          pass

      if i_str not in curr_state.output_fun:
        # New edge
        n_state = self.add_state()
        curr_state.output_fun[i_str] = o_str
        curr_state.transitions[i_str] = n_state
        if curr_state.is_base:
          self.add_to_frontier(n_state)
        logger.debug(f"[ADD_EDGE]\tAdded edge: {curr_state.state_id} --{i_str}/{o_str}--> {n_state.state_id}")
      else:
        # Old edge (Check correctness)
        assert curr_state.output_fun[i_str] == o_str

      curr_state = curr_state.transitions[i_str]

  def build_hypothesis(self, alphabet):
    logger.debug("[HYPOTHESIS]\tBuilding hypothesis...")
    equiv_states = {} # {tree_state : hypothesis_state}
    states_to_link = {} # {tree_state : {tree_state : letter}}
    count = 0

    def add_edge(state_from, letter, output, state_to):
      state_from.transitions[letter] = state_to
      state_from.output_fun[letter] = output
      logger.debug(f"[HYPOTHESIS]\tEdge added in hypothesis: {state_from.state_id} --{letter}/{output}--> {state_to.state_id}")

    i_state = MealyState(f's{count}')
    hypothesis = MealyMachine(i_state, [i_state])
    equiv_states[self.initial_state] = i_state

    missing_states = [self.initial_state]
    while True:
      if not missing_states:
        break

      curr_t_state = missing_states.pop()

      for letter, t_state in curr_t_state.transitions.items():
        state_to = None
        if t_state.is_base:
          count += 1
          new_h_state = MealyState(f's{count}')
          missing_states.append(t_state)
          equiv_states[t_state] = new_h_state
          hypothesis.states.append(new_h_state)
          state_to = new_h_state
        else:
          # TODO Check if identified
          for b_state in self.base:
            if not self.apart(b_state, t_state, alphabet):
              try:
                state_to = equiv_states[b_state]
              except KeyError:
                states_to_link.setdefault(curr_t_state,{}).setdefault(b_state, []).append(letter)
              break
        if state_to:
          add_edge(
            state_from=equiv_states[curr_t_state],
            letter=letter,
            output=curr_t_state.output_fun[letter],
            state_to=state_to
          )

    for state_form, state_to_dict in states_to_link.items():
      for state_to, letter_list in state_to_dict.items():
        for letter in letter_list:
          add_edge(
            state_from=equiv_states[state_form],
            letter=letter,
            output=state_form.output_fun[letter],
            state_to=equiv_states[state_to]
          )

    for state in hypothesis.states:
      if len(state.output_fun) != len(alphabet):
        logger.warning(f"[HYPOTHESIS]\tIncomplete transitions in state {state.state_id}")
        assert False

    logger.debug("[HYPOTHESIS]\tHypothesis built successfully")
    return hypothesis

l_tree = LearningTree()

def rule1(eq_oracle: Oracle):
  change = False
  for f_state in l_tree.frontier:
    if not f_state.transitions: continue

    # Check if f_state is isolated
    if len(l_tree.base) - len(l_tree.apartness_dict[f_state]) == 0:
      l_tree.add_to_base(f_state)
      change = True
      continue

    # Update apartness table
    for b_state in l_tree.base:
      l_tree.apart(b_state, f_state, eq_oracle.alphabet)

    # Check if f_state is isolated
    if len(l_tree.base) - len(l_tree.apartness_dict[f_state]) == 0:
      l_tree.add_to_base(f_state)
      change = True

  return change

def rule2(sul: SUL, eq_oracle: Oracle):
  change = False
  for b_state in l_tree.base:
    difference = set(eq_oracle.alphabet) - set(b_state.transitions.keys())

    # Check for missing edge
    if len(difference) <= 0: continue

    # Add missing edges
    change = True
    access = l_tree.access(b_state)
    for letter in difference:
      input_seq = access + (letter,)
      io_response = sul.io_query(input_seq)
      l_tree.add_edges(io_response)

  return change

def rule3(sul: SUL, eq_oracle: Oracle):
  change = False
  for f_state in l_tree.frontier:
    if not f_state.transitions: continue
    try:
      l_tree.identified_dict[f_state]
    except KeyError:
      not_apart = []
      for b_state in l_tree.base:
        if not l_tree.apart(b_state, f_state, eq_oracle.alphabet):
          not_apart.append(b_state)

      if len(not_apart) == 1:
        l_tree.identified_dict[f_state] = not_apart.pop()
      elif len(not_apart) > 1:
        change = True
        b_state_0 = not_apart[0]
        b_state_1 = not_apart[1]
        witness = l_tree.apart(b_state_0, b_state_1, eq_oracle.alphabet)

        io_response = sul.io_query(l_tree.access(f_state) + tuple(witness))
        l_tree.add_edges(io_response)

        if len(not_apart) == 2:
          if not l_tree.apart(b_state_0, f_state, eq_oracle.alphabet):
            l_tree.identified_dict[f_state] = b_state_0
          else:
            l_tree.identified_dict[f_state] = b_state_1
  return change

def rule4(sul: SUL, eq_oracle: Oracle):
  hypothesis = l_tree.build_hypothesis(eq_oracle.alphabet)
  cex = eq_oracle.find_cex(hypothesis)

  if not cex:
    return hypothesis

  l_tree.add_edges(sul.io_query(cex))
  return None

def run_Lsharp(sul: SUL, eq_oracle: Oracle):
  start_time = time.time()
  while True:
    r1_change = rule1(eq_oracle)
    r2_change = rule2(sul, eq_oracle)
    # r3_change = rule3(sul, eq_oracle)

    if not r1_change and not r2_change:# and not r3_change:
      hypothesis = rule4(sul, eq_oracle)
      if hypothesis:
        total_time = time.time() - start_time
        print(f'Total time: {total_time}')
        return hypothesis



# interface that all loaded implementations implement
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

alphabet = ['A', 'B', 'C', 'D', 'E', 'F']
mealy = generate_random_mealy_machine(100, input_alphabet=alphabet, output_alphabet=['a', 'b', 'c', 'd', 'e', 'f'])
sul_mealy = AutomatonSUL(mealy)

# sul = VendingMachineSUL(model)
perf_oracle = PerfectKnowledgeEqOracle(alphabet, sul_mealy, mealy)
# eq_oracle = RandomWMethodEqOracle(sul.alphabet, sul, 1000, 1000)
l_star_automata = run_Lstar(perf_oracle.alphabet, sul_mealy, perf_oracle, 'mealy')
# eq_oracle = RandomWMethodEqOracle(sul.alphabet, sul, 1000, 1000)
lsharp_automata = run_Lsharp(sul_mealy, perf_oracle)
lsharp_automata.visualize('l_sharp')
print(bisimilar(mealy, lsharp_automata, return_cex=True))
