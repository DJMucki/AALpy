import json
import os

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from datetime import datetime

files = os.listdir('tests/results/')

time_list = []
eq_query_list = []
io_query_list = []
rule3_list = []
rule2_list = []

scatter_data = []

fix_time = []
fix_eq = []
fix_io = []
fix_rule3 = []

rand_time = []
rand_eq = []
rand_io = [] 
rand_rule3 = []

complexity_list = []
num_states_list = []
alphabet_size_list = []

for file in files:
  with open('tests/results/' + file) as f:
    data = json.load(f)
    alphabet_size = len(data['input_alphabet'])
    num_states = data['num_states']
    complexity = alphabet_size * num_states

    for item in data['data_fix_rand']:
      end = datetime.strptime(item['end_time'], "%Y-%m-%d %H:%M:%S")
      start = datetime.strptime(item['start_time'], "%Y-%m-%d %H:%M:%S")
      time = (end - start).total_seconds()
      
      fix_eq.append(item['eq_query'])
      fix_io.append(item['io_query'])
      fix_time.append(time)
      fix_rule3.append(item['rule3'])

      complexity_list.append(complexity)
      alphabet_size_list.append(alphabet_size)
      num_states_list.append(num_states)

    for item in data['data_random_rand']:
      end = datetime.strptime(item['end_time'], "%Y-%m-%d %H:%M:%S")
      start = datetime.strptime(item['start_time'], "%Y-%m-%d %H:%M:%S")
      time = (end - start).total_seconds()
      
      rand_eq.append(item['eq_query'])
      rand_io.append(item['io_query'])
      rand_time.append(time)
      rand_rule3.append(item['rule3'])

    for item in data['data_fix_rand']:
      end = datetime.strptime(item['end_time'], "%Y-%m-%d %H:%M:%S")
      start = datetime.strptime(item['start_time'], "%Y-%m-%d %H:%M:%S")
      time = (end - start).total_seconds()
      eq_query = item['eq_query']
      io_query = item['io_query']
      rule3 = item['rule3']
      rule2 = item['rule2']
      
      time_list.append({'complexity': complexity, 'time': time, 'strategy': 'fix'})
      eq_query_list.append({'complexity': complexity, 'query': eq_query, 'strategy': 'fix'})
      io_query_list.append({'complexity': complexity, 'query': io_query, 'strategy': 'fix'})
      rule3_list.append({'complexity': complexity, 'rule3': rule3, 'strategy': 'fix'})
      rule2_list.append({'complexity': complexity, 'rule2': rule2, 'strategy': 'fix'})
    
    for item in data['data_random_rand']:
      end = datetime.strptime(item['end_time'], "%Y-%m-%d %H:%M:%S")
      start = datetime.strptime(item['start_time'], "%Y-%m-%d %H:%M:%S")
      time = (end - start).total_seconds()
      eq_query = item['eq_query']
      io_query = item['io_query']
      rule3 = item['rule3']
      rule2 = item['rule2']

      time_list.append({'complexity': complexity, 'time': time, 'strategy': 'rand'})
      io_query_list.append({'complexity': complexity, 'query': io_query, 'strategy': 'rand'})
      eq_query_list.append({'complexity': complexity, 'query': eq_query, 'strategy': 'rand'})
      rule3_list.append({'complexity': complexity, 'rule3': rule3, 'strategy': 'rand'})
      rule2_list.append({'complexity': complexity, 'rule2': rule2, 'strategy': 'rand'})

time_label = 'Time (s)'
io_label = 'Number of Output Queries'
eq_label = 'Number of Equivalence Queries'
fix_label = ' - Fix strategy'
rand_label = ' - Random strategy'
input_label = 'Alphabet size'
states_label = 'Number of states'
complexity_label = input_label + ' * ' + states_label

scatter_data = pd.DataFrame({
      'Run': range(1, len(fix_time) + 1),
      time_label + fix_label  : fix_time,
      eq_label + fix_label    : fix_eq,
      io_label + fix_label    : fix_io,
      'Fix r3'                : fix_rule3, 
      time_label + rand_label : rand_time,
      eq_label + rand_label   : rand_eq,
      io_label + rand_label   : rand_io,
      'Rand r3'               : rand_rule3,
      complexity_label        : complexity_list,
      input_label             : alphabet_size_list,
      states_label            : num_states_list
    })


sns.set_theme(style="darkgrid")

# figure = sns.scatterplot(
#   data = scatter_data, 
#   x = io_label + rand_label, 
#   y = io_label + fix_label, 
#   alpha = 0.6)

# xlim = figure.get_xlim()
# ylim = figure.get_ylim()
# minval = min(xlim[0], ylim[0])
# maxval = max(xlim[1], ylim[1])
# figure.plot((minval, maxval), (minval , maxval))
# figure.set_title('Output Queries comparison')

# plt.savefig(f'plot/plots/IOPLot.png', bbox_inches='tight')


# figure = sns.scatterplot(
#   data = scatter_data, 
#   x = time_label + rand_label, 
#   y = time_label + fix_label,
#   alpha = 0.6)

# xlim = figure.get_xlim()
# ylim = figure.get_ylim()
# minval = min(xlim[0], ylim[0])
# maxval = max(xlim[1], ylim[1])
# figure.plot((minval, maxval), (minval , maxval))
# figure.set_title('Time comparison')

# plt.savefig(f'plot/plots/TimePLot.png', bbox_inches='tight')


figure = sns.scatterplot(
  data = scatter_data, 
  x = eq_label + rand_label, 
  y = eq_label + fix_label, 
  alpha = 0.6)

xlim = figure.get_xlim()
ylim = figure.get_ylim()
minval = min(xlim[0], ylim[0])
maxval = max(xlim[1], ylim[1])
figure.plot((minval, maxval), (minval , maxval))
figure.set_title('Equivalence Queries comparison')

plt.savefig(f'plot/plots/EQPlot.png', bbox_inches='tight')

# def plot_box(data_list, y, title):
#   sns.catplot(data=pd.DataFrame(data_list), x='complexity', y=y, hue="strategy", kind='box')
#   plt.title(title)
#   plt.savefig(f'plot/plots/{title}.png', bbox_inches='tight')

# plot_box(time_list, 'time', 'Execution Time Distribution by Complexity')
# plot_box(io_query_list, 'query', 'IO-Query Distribution by Complexity')
# plot_box(eq_query_list, 'query', 'EQ-Query Distribution by Complexity')
# plot_box(eq_query_list, 'query', 'EQ-Query Distribution by Complexity')
# plot_box(rule3_list, 'rule3', 'Rule 3 Distribution by Complexity')
# plot_box(rule2_list, 'rule2', 'Rule 2 Distribution by Complexity')
