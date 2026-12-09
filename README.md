# PS13 - Smart Hospital Emergency Route Optimization using ACO
A hospital is modelled as a weighted, undirected graph. Nodes are departments and edge weights
are corridor travel times in minutes. The program finds the minimum-time route between a
source and a destination department using Ant Colony Optimization (ACO), and checks the result
against Dijkstra's algorithm as the reference optimum.

## Files

| File | What it is |
|---|---|
| `ps13_aco.py` | Complete implementation (single file) |
| `inputPS13.txt` | Sample input with the two test cases |
| `outputPS13.txt` | Output generated from the sample input |

## How to run

Requires Python 3. No extra packages are needed.

```
python3 ps13_aco.py
```

For each test case the program asks for the source and destination node ids. For the sample file:

- Test case 1: source `0`, destination `5`
- Test case 2: source `0`, destination `6`

To pass the answers in without typing:

```
printf '0\n5\n0\n6\n' | python3 ps13_aco.py
```

To use other files (input first, then output):

```
python3 ps13_aco.py myInput.txt myOutput.txt
```

Results are printed and written to `outputPS13.txt`.

## Input format

```
TESTCASE 1
NODES 6
0 Emergency Department
1 Diagnostic Laboratory
...
EDGES 9
0 1 4
0 2 6
...
```

- `TESTCASE` is optional. A file can hold several test cases.
- Lines starting with `#` and blank lines are ignored.
- Each corridor line is `<node u> <node v> <travel time in minutes>`.

## ACO setup

| Parameter | Scenario 1 | Scenario 2 |
|---|---|---|
| Ants | 10 | 10 |
| Iterations | 100 | 100 |
| Initial pheromone | 1.0 | 1.0 |
| Q | 100 | 100 |
| alpha | 1.0 | 2.5 |
| beta | 2.0 | 1.0 |
| rho | 0.5 | 0.3 |

- Heuristic: eta = 1 / travel time.
- Each ant builds a path without revisiting nodes and stops at the destination or at a dead end.
- Pheromone evaporates each iteration, then every successful ant adds Q / path length on its edges.

## Error handling

Invalid node ids, zero or negative travel times, malformed input, disconnected source and
destination, and dead ends are all handled with clear messages.

## Notes

ACO is random, so results can differ from run to run. Dijkstra gives the exact optimum
(14 minutes for test case 1 and 16 minutes for test case 2).