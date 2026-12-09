# Modeling Social Role Inference as Functional Fixedness in a Gridworld

Studies of functional fixedness in a simplified, small-scale case of goal-directed gridworld traversal.

## Overview

This repo is derived from Mark Ho's code for his 2023 APS article "Rational Simplification and Rigidity in Human Planning". The repo is organized into the following files and directories:
- `gridworld.py`, which defines the gridworld and allowed moveset
- `model.py`, which is the agent that is trained and tested to traverse the gridworld
- `experiments`, which contains a CSV of data collected from human participants relating to path solving 
- `visualize.py`, which generates visualizations and graphs for the final writeup
- `figures`, which contains exported figures from 'visualize.py'

## Set up

It is easiest to run the notebooks in a Python virtual environment. These
steps are one way to do it: 

1. Set up the appropriate virtual environment (from root). For example:
```
$ virtualenv -p python3 env
```

2. Load the virtual environment:
```
$ source env/bin/activate
```

3. Install dependencies:
```
$ pip install -r requirements.txt
```

4. Install project code as a python package (`-e` flag tracks edits):
```
$ pip install -e construal_shifting
```


