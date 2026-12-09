"""
PS13 - Smart Hospital Emergency Route Optimization using ACO

Run:  python ps13_aco.py [input_file] [output_file]
      (defaults: inputPS13.txt and outputPS13.txt)
The program asks for the source and destination node ids at run time.

Input file format (a file can hold several test cases):
    TESTCASE 1
    NODES 6
    0 Emergency Department
    ...
    EDGES 9
    0 1 4
    ...
"""

import heapq
import math
import os
import random
import re
import sys
from collections import deque

# Section 1: Configuration

DEFAULT_INPUT_FILE = "inputPS13.txt"
DEFAULT_OUTPUT_FILE = "outputPS13.txt"

# the two parameter sets given in the assignment
SCENARIOS = [
    {"name": "Scenario 1", "num_ants": 10, "iterations": 100, "tau0": 1.0,
     "Q": 100.0, "alpha": 1.0, "beta": 2.0, "rho": 0.5},
    {"name": "Scenario 2", "num_ants": 10, "iterations": 100, "tau0": 1.0,
     "Q": 100.0, "alpha": 2.5, "beta": 1.0, "rho": 0.3},
]

MAX_PROMPT_ATTEMPTS = 3
FLOAT_REL_TOL = 1e-9


class GraphError(Exception):
    """Bad graph or input file."""


class QueryError(Exception):
    """Source/destination can't be used."""


class ParameterError(Exception):
    """ACO parameter out of range."""


# Section 2: Input parsing and validation

def _tokens(text):
    """Split a line on spaces, tabs or commas."""
    return [t for t in re.split(r"[,\s]+", text.strip()) if t]


def _parse_node_id(token, line_no):
    if not re.fullmatch(r"\d+", token):
        raise GraphError("line %d: invalid node identifier '%s' "
                         "(must be a non-negative integer)" % (line_no, token))
    return int(token)


def _parse_weight(token, line_no):
    try:
        weight = float(token)
    except ValueError:
        raise GraphError("line %d: travel time '%s' is not a number"
                         % (line_no, token))
    if not math.isfinite(weight):
        raise GraphError("line %d: travel time '%s' is not a finite number"
                         % (line_no, token))
    if weight <= 0:
        raise GraphError("line %d: travel time %s must be greater than zero "
                         "(zero and negative times are not allowed)"
                         % (line_no, token))
    return weight


def _parse_count(tokens, keyword, line_no):
    if len(tokens) != 2 or not re.fullmatch(r"\d+", tokens[1]):
        raise GraphError("line %d: expected '%s <count>' with a non-negative "
                         "integer count" % (line_no, keyword))
    return int(tokens[1])


def parse_graph_block(lines):
    """
    Parse one test case from a list of (line_no, text).
    Returns (graph, names, warnings); raises GraphError on bad input.
    """
    warnings = []
    if not lines:
        raise GraphError("the test case is empty")

    # nodes
    line_no, text = lines[0]
    head = _tokens(text)
    if not head or head[0].upper() != "NODES":
        raise GraphError("line %d: expected a 'NODES <count>' line" % line_no)
    declared_nodes = _parse_count(head, "NODES", line_no)
    if declared_nodes == 0:
        raise GraphError("line %d: the graph must contain at least one node"
                         % line_no)

    index = 1
    names = {}
    while index < len(lines):
        line_no, text = lines[index]
        parts = re.split(r"[,\s]+", text.strip(), maxsplit=1)
        if parts[0].upper() == "EDGES":
            break
        node = _parse_node_id(parts[0], line_no)
        if node in names:
            raise GraphError("line %d: node %d is defined more than once"
                             % (line_no, node))
        names[node] = parts[1].strip() if len(parts) > 1 and parts[1].strip() \
            else "Node %d" % node
        index += 1

    if index >= len(lines):
        raise GraphError("missing 'EDGES <count>' section")
    if len(names) != declared_nodes:
        raise GraphError("NODES declares %d node(s) but %d node line(s) were "
                         "found" % (declared_nodes, len(names)))

    # edges
    line_no, text = lines[index]
    declared_edges = _parse_count(_tokens(text), "EDGES", line_no)
    index += 1

    graph = {node: {} for node in names}
    edge_lines = 0
    while index < len(lines):
        line_no, text = lines[index]
        index += 1
        fields = _tokens(text)
        if fields and fields[0].upper() in ("NODES", "EDGES"):
            raise GraphError("line %d: unexpected '%s' keyword inside the "
                             "edge list" % (line_no, fields[0]))
        if len(fields) != 3:
            raise GraphError("line %d: malformed corridor '%s' (expected "
                             "'<node u> <node v> <travel time>')"
                             % (line_no, text.strip()))
        u = _parse_node_id(fields[0], line_no)
        v = _parse_node_id(fields[1], line_no)
        for node in (u, v):
            if node not in names:
                raise GraphError("line %d: invalid node identifier %d "
                                 "(not defined in NODES)" % (line_no, node))
        if u == v:
            raise GraphError("line %d: corridor %d-%d connects a department "
                             "to itself" % (line_no, u, v))
        weight = _parse_weight(fields[2], line_no)
        if v in graph[u]:
            # same corridor listed twice, keep the shorter time
            kept = min(weight, graph[u][v])
            warnings.append("corridor %d-%d is listed more than once; "
                            "keeping the shortest travel time (%g)"
                            % (u, v, kept))
            weight = kept
        graph[u][v] = weight
        graph[v][u] = weight
        edge_lines += 1

    if edge_lines != declared_edges:
        raise GraphError("EDGES declares %d corridor(s) but %d corridor "
                         "line(s) were found" % (declared_edges, edge_lines))
    return graph, names, warnings


def load_test_cases(path):
    """
    Read the input file and return one dict per test case
    (label, graph, names, warnings, error). A bad test case only records its
    error, the others still run. An unreadable file raises GraphError.
    """
    try:
        with open(path, "r", encoding="utf-8") as handle:
            raw_lines = handle.read().splitlines()
    except FileNotFoundError:
        raise GraphError("input file '%s' was not found" % path)
    except (OSError, UnicodeDecodeError) as exc:
        raise GraphError("input file '%s' could not be read (%s)" % (path, exc))

    blocks = []
    current = None
    for line_no, raw in enumerate(raw_lines, start=1):
        text = raw.split("#", 1)[0].strip()
        if not text:
            continue
        fields = _tokens(text)
        if fields[0].upper() == "TESTCASE":
            label_suffix = " ".join(fields[1:]) if len(fields) > 1 \
                else str(len(blocks) + 1)
            current = ("Test case %s" % label_suffix, [])
            blocks.append(current)
            continue
        if current is None:
            # no TESTCASE header, treat the whole file as one test case
            current = ("Test case 1", [])
            blocks.append(current)
        current[1].append((line_no, text))

    if not blocks:
        raise GraphError("input file '%s' contains no data" % path)

    cases = []
    for label, lines in blocks:
        case = {"label": label, "graph": None, "names": None,
                "warnings": [], "error": None}
        try:
            graph, names, warnings = parse_graph_block(lines)
            case.update(graph=graph, names=names, warnings=warnings)
        except GraphError as exc:
            case["error"] = str(exc)
        cases.append(case)
    return cases


def is_connected(graph, src, dst):
    """BFS check that dst can be reached from src."""
    seen = {src}
    queue = deque([src])
    while queue:
        node = queue.popleft()
        if node == dst:
            return True
        for neighbour in graph[node]:
            if neighbour not in seen:
                seen.add(neighbour)
                queue.append(neighbour)
    return False


def validate_query(graph, src, dst):
    """Make sure both nodes exist and a route between them exists."""
    for role, node in (("source", src), ("destination", dst)):
        if node not in graph:
            raise QueryError("invalid %s node %s: not a department in this "
                             "hospital graph" % (role, node))
    if not is_connected(graph, src, dst):
        raise QueryError("no route exists between source %d and destination "
                         "%d (the departments are disconnected)" % (src, dst))


# Section 3: Dijkstra (reference answer)

def dijkstra(graph, src, dst):
    """Returns (shortest travel time, shortest path)."""
    dist = {node: math.inf for node in graph}
    prev = {}
    dist[src] = 0.0
    heap = [(0.0, src)]
    while heap:
        d, node = heapq.heappop(heap)
        if d > dist[node]:
            continue
        if node == dst:
            break
        for neighbour, weight in graph[node].items():
            candidate = d + weight
            if candidate < dist[neighbour]:
                dist[neighbour] = candidate
                prev[neighbour] = node
                heapq.heappush(heap, (candidate, neighbour))
    if not math.isfinite(dist[dst]):
        raise QueryError("no route exists between source %d and destination "
                         "%d" % (src, dst))
    path = [dst]
    while path[-1] != src:
        path.append(prev[path[-1]])
    path.reverse()
    return dist[dst], path


# Section 4: Ant Colony Optimization

def edge_key(a, b):
    """Same key for (a, b) and (b, a) since corridors are undirected."""
    return (a, b) if a <= b else (b, a)


def validate_params(params):
    required = ("num_ants", "iterations", "tau0", "Q", "alpha", "beta", "rho")
    for key in required:
        if key not in params:
            raise ParameterError("missing ACO parameter '%s'" % key)
    if params["num_ants"] < 1 or int(params["num_ants"]) != params["num_ants"]:
        raise ParameterError("num_ants must be a positive integer")
    if params["iterations"] < 1 or \
            int(params["iterations"]) != params["iterations"]:
        raise ParameterError("iterations must be a positive integer")
    if params["tau0"] <= 0:
        raise ParameterError("tau0 (initial pheromone) must be positive")
    if params["Q"] <= 0:
        raise ParameterError("Q (pheromone constant) must be positive")
    if params["alpha"] < 0 or params["beta"] < 0:
        raise ParameterError("alpha and beta must not be negative")
    if not 0 < params["rho"] <= 1:
        raise ParameterError("rho (evaporation rate) must be in (0, 1]")


def build_adjacency(graph):
    """Per node: list of (neighbour, edge key, eta = 1/time, time)."""
    adjacency = {}
    for node, neighbours in graph.items():
        adjacency[node] = [(nbr, edge_key(node, nbr), 1.0 / w, w)
                           for nbr, w in neighbours.items()]
    return adjacency


def choose_next_node(candidates, tau, alpha, beta, rng):
    """
    Roulette wheel over the unvisited neighbours, with
    P(j) = tau^alpha * eta^beta / sum of the same over all candidates.
    """
    scores = []
    for _, key, eta, _ in candidates:
        try:
            scores.append((tau[key] ** alpha) * (eta ** beta))
        except OverflowError:
            scores.append(math.inf)
    total = sum(scores)
    if not math.isfinite(total) or total <= 0.0:
        # pheromone under/overflowed, fall back to the heuristic alone
        scores = [c[2] for c in candidates]
        total = sum(scores)
    threshold = rng.random() * total
    running = 0.0
    for candidate, score in zip(candidates, scores):
        running += score
        if threshold <= running:
            return candidate
    return candidates[-1]


def construct_ant_path(adjacency, tau, src, dst, alpha, beta, rng):
    """
    One ant walks from src; never revisits a node and stops at dst or at a
    dead end. Returns (path, cost), or (None, None) if it got stuck.
    """
    path = [src]
    visited = {src}
    cost = 0.0
    current = src
    while current != dst:
        candidates = [c for c in adjacency[current] if c[0] not in visited]
        if not candidates:
            return None, None
        nxt, _, _, weight = choose_next_node(candidates, tau, alpha, beta, rng)
        path.append(nxt)
        visited.add(nxt)
        cost += weight
        current = nxt
    return path, cost


def run_aco(graph, src, dst, params, seed=None):
    """
    Run ACO for src -> dst. Each iteration: ants build routes, pheromone
    evaporates, then every successful ant adds Q / route_cost on its edges
    (ants stuck in a dead end add nothing).

    Returns (best_path, best_cost, convergence_iter); convergence_iter is the
    iteration in which the best route was first found. best_path is None if
    no ant ever reached dst.
    """
    validate_params(params)
    rng = random.Random(seed)
    num_ants = int(params["num_ants"])
    iterations = int(params["iterations"])

    if src == dst:
        return [src], 0.0, 1

    adjacency = build_adjacency(graph)
    tau = {}
    for node, entries in adjacency.items():
        for _, key, _, _ in entries:
            tau[key] = float(params["tau0"])

    best_path, best_cost = None, math.inf
    convergence_iter = None

    for iteration in range(1, iterations + 1):
        routes = []
        for _ant in range(num_ants):
            path, cost = construct_ant_path(adjacency, tau, src, dst,
                                            params["alpha"], params["beta"],
                                            rng)
            if path is None:
                continue
            routes.append((path, cost))
            if cost < best_cost and not math.isclose(
                    cost, best_cost, rel_tol=FLOAT_REL_TOL):
                best_path, best_cost = path, cost
                convergence_iter = iteration

        # evaporate first, then deposit
        for key in tau:
            tau[key] *= (1.0 - params["rho"])
        for path, cost in routes:
            deposit = params["Q"] / cost
            for a, b in zip(path, path[1:]):
                tau[edge_key(a, b)] += deposit

    if best_path is None:
        return None, None, None
    return best_path, best_cost, convergence_iter


# Section 5: Report

def format_path(path):
    return " \u2192 ".join(str(node) for node in path)


def format_number(value):
    """14.0 -> 14, 14.5 -> 14.5"""
    return "%d" % value if float(value).is_integer() else "%.4g" % value


def _same_cost(a, b):
    return a is not None and math.isclose(a, b, rel_tol=FLOAT_REL_TOL)


def build_test_case_report(case, src, dst, ref_cost, ref_path, results):
    """Build the output lines for one test case."""
    names = case["names"]
    out = ["=" * 60, case["label"], "=" * 60]
    for warning in case["warnings"]:
        out.append("Warning: " + warning)
    out.append("Source: %d (%s)" % (src, names[src]))
    out.append("Destination: %d (%s)" % (dst, names[dst]))
    out.append("")

    out.append("OPTIMAL REFERENCE RESULT")
    out.append("%s minutes" % format_number(ref_cost))
    out.append("Path: " + format_path(ref_path))
    out.append("Algorithm: Dijkstra's algorithm (reference optimum)")
    out.append("")

    for params, (path, cost, conv_iter) in results:
        out.append("ACO RESULT - %s" % params["name"])
        out.append("Parameters: ants=%d, iterations=%d, tau0=%g, Q=%g, "
                   "alpha=%g, beta=%g, rho=%g"
                   % (params["num_ants"], params["iterations"], params["tau0"],
                      params["Q"], params["alpha"], params["beta"],
                      params["rho"]))
        if path is None:
            out.append("No ant reached the destination.")
        else:
            out.append("%s minutes" % format_number(cost))
            out.append("Path: " + format_path(path))
            out.append("Convergence iteration: %d" % conv_iter)
            out.append("Reached optimal travel time: %s"
                       % ("YES" if _same_cost(cost, ref_cost) else "NO"))
        out.append("")

    out.append("COMPARISON")
    out.append("%-14s%-14s%-24s%s"
               % ("Algorithm", "Travel time", "Convergence iteration",
                  "Optimal"))
    out.append("%-14s%-14s%-24s%s"
               % ("Dijkstra", format_number(ref_cost), "-", "-"))
    for params, (path, cost, conv_iter) in results:
        if path is None:
            row = ("none", "-", "NO")
        else:
            row = (format_number(cost), str(conv_iter),
                   "YES" if _same_cost(cost, ref_cost) else "NO")
        out.append("%-14s%-14s%-24s%s" % ((params["name"],) + row))
    out.append("")
    return out


# Section 6: Console interaction and main

def read_node_id(prompt, graph):
    """Ask for a node id (up to MAX_PROMPT_ATTEMPTS tries), QueryError if it fails."""
    last_problem = "no input was provided"
    for _ in range(MAX_PROMPT_ATTEMPTS):
        try:
            answer = input(prompt)
        except EOFError:
            raise QueryError("input ended before a node id was entered")
        answer = answer.strip()
        if not re.fullmatch(r"\d+", answer):
            last_problem = "'%s' is not a valid node identifier" % answer
            print("  Invalid input: %s. Enter a non-negative integer."
                  % last_problem)
            continue
        node = int(answer)
        if node not in graph:
            last_problem = "node %d does not exist in this graph" % node
            print("  Invalid input: %s. Valid ids: %s"
                  % (last_problem, ", ".join(str(n) for n in sorted(graph))))
            continue
        return node
    raise QueryError("%s (gave up after %d attempts)"
                     % (last_problem, MAX_PROMPT_ATTEMPTS))


def process_test_case(case):
    """Handle one test case start to finish and return its output lines."""
    header = ["=" * 60, case["label"], "=" * 60]
    if case["error"]:
        return header + ["ERROR in input data: " + case["error"], ""]

    graph = case["graph"]
    print("\n%s - departments: %s" % (case["label"],
          ", ".join("%d=%s" % (n, case["names"][n]) for n in sorted(graph))))
    try:
        src = read_node_id("Enter source department (node id): ", graph)
        dst = read_node_id("Enter destination department (node id): ", graph)
        validate_query(graph, src, dst)
    except QueryError as exc:
        return header + ["ERROR in query: " + str(exc), ""]

    ref_cost, ref_path = dijkstra(graph, src, dst)
    results = [(params, run_aco(graph, src, dst, params))
               for params in SCENARIOS]
    return build_test_case_report(case, src, dst, ref_cost, ref_path, results)


def main(argv=None):
    args = sys.argv[1:] if argv is None else argv
    input_path = args[0] if len(args) > 0 else DEFAULT_INPUT_FILE
    output_path = args[1] if len(args) > 1 else DEFAULT_OUTPUT_FILE
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    report = []
    exit_code = 0
    try:
        cases = load_test_cases(input_path)
    except GraphError as exc:
        report.append("ERROR: " + str(exc))
        exit_code = 1
        cases = []

    for case in cases:
        lines = process_test_case(case)
        if any(line.startswith("ERROR") for line in lines):
            exit_code = 1
        report.extend(lines)

    try:
        with open(output_path, "w", encoding="utf-8") as handle:
            handle.write("\n".join(report) + "\n")
    except OSError as exc:
        print("ERROR: could not write '%s' (%s)" % (output_path, exc))
        return 1
    print("\n".join(report))
    print("Results written to " + os.path.abspath(output_path))
    return exit_code


if __name__ == "__main__":
    sys.exit(main())
