import json
import time
from abc import ABC, abstractmethod

from aalpy import SUL, generate_random_mealy_machine, AutomatonSUL, RandomWMethodEqOracle, run_Lstar, bisimilar
from aalpy.learning_algs.deterministic.LSharp import run_Lsharp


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
time_stamp = time.time()
i_alphabet = ['A', 'B']
o_alphabet = ['a', 'b']

for i in range(5):
  power = i + 1
  num_states = pow(10, power)
  mealy = generate_random_mealy_machine(num_states, input_alphabet=i_alphabet, output_alphabet=o_alphabet)

  for run_no in range(10):
    star_sul = AutomatonSUL(mealy)
    sharp_sul = AutomatonSUL(mealy)

    star_eq_oracle = RandomWMethodEqOracle(i_alphabet, star_sul, 1000, 1000)
    l_star_automata = run_Lstar(star_eq_oracle.alphabet, star_sul, star_eq_oracle, 'mealy', print_level=0)
    sharp_eq_oracle = RandomWMethodEqOracle(i_alphabet, sharp_sul, 1000, 1000)
    lsharp_automata, test_data = run_Lsharp(sharp_sul, sharp_eq_oracle)

    results = {
      'run_no': run_no,
      'number_of_states': num_states,
      'i_alphabet': i_alphabet,
      'o_alphabet': o_alphabet,
      'rule1': test_data['rule1'],
      'rule2': test_data['rule2'],
      'rule3': test_data['rule3'],
      'rule4': test_data['rule4'],
      'sharp_io_queries': sharp_sul.num_queries,
      'sharp_eq_queries': sharp_eq_oracle.num_eq_queries,
      'sharp_i_for_cex': sharp_eq_oracle.num_queries,
      'star_io_queries': star_sul.num_queries,
      'star_eq_queries': star_eq_oracle.num_eq_queries,
      'star_i_for_cex': star_eq_oracle.num_queries}

    with open(f'{time_stamp}_results.json', 'a') as f:
      f.write(json.dumps(results) + '\n')
