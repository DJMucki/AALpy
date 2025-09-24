import json
import time
from abc import ABC, abstractmethod
from tqdm import tqdm

try:
  from aalpy.base.SUL import SUL
  from aalpy.utils import generate_random_mealy_machine, bisimilar
  from aalpy.SULs import AutomatonSUL
  from aalpy.oracles import RandomWMethodEqOracle
  from aalpy.learning_algs import run_Lsharp
except ImportError:
  import sys
  from pathlib import Path

  p = Path(__file__).parent.resolve()
  sys.path.append(str(p))
  sys.path.append(str(p.parent))

  from aalpy.base.SUL import SUL
  from aalpy.utils import generate_random_mealy_machine, bisimilar
  from aalpy.SULs import AutomatonSUL
  from aalpy.oracles import RandomWMethodEqOracle
  from aalpy.learning_algs import run_Lsharp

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

test_num = 100

time_stamp = time.time()
i_alphabet = ['A', 'B', 'C', 'D',
              'E', 'F', 'G', 'H',
              'I', 'J', 'K', 'L', 
              'M', 'N', 'O', 'P']
o_alphabet = ['a', 'b', 'c', 'd', 
              'e', 'f', 'g', 'h', 
              'i', 'j', 'k', 'l', 
              'm', 'n', 'o', 'p']  

num_states = 30
data_random_rand = []
data_fix_rand = []

for i in tqdm(range(test_num)):
  mealy = generate_random_mealy_machine(num_states, input_alphabet=i_alphabet, output_alphabet=o_alphabet)
  sul = AutomatonSUL(mealy)

  rand_oracle_rand = RandomWMethodEqOracle(i_alphabet, sul, 1000, 1000)
  rand_oracle_fix = RandomWMethodEqOracle(i_alphabet, sul, 1000, 1000)

  learned_rand_rand_i, data_random_rand_i = run_Lsharp(sul, rand_oracle_rand, fix_strategy=False)
  data_random_rand.append(data_random_rand_i)
  learned_fix_rand_i, data_fix_rand_i = run_Lsharp(sul, rand_oracle_fix, fix_strategy=True)
  data_fix_rand.append(data_fix_rand_i)

full_final = {
  'input_alphabet': i_alphabet,
  'output_alphabet': o_alphabet,
  'num_states': num_states,
  'test_num': test_num,
  'data_fix_rand': data_fix_rand,
  'data_random_rand': data_random_rand
}

with open('tests/results/' + str(time_stamp) + '.txt', 'w') as f:
  json.dump(full_final, f, indent=2, ensure_ascii=False)

