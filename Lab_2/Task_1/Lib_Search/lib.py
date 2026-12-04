import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(PROJECT_ROOT))

from Lab_2.Task_1.Code_Sample import path_planning as pp
import random
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd



def init_map(size_, with_obstacles=True):
    obstacle_info = (None, None, None)  # Initialize obstacle_info with default values
    if with_obstacles:
        new_map, obstacle_info = pp.generateMap2d_obstacle(size_)
    else:
        new_map = pp.generateMap2d(size_)
    print(f"Map size: {new_map.shape[1]} x {new_map.shape[0]}")

    # Extract start and goal points
    start_point = (np.where(new_map == -2)[0][0], np.where(new_map == -2)[1][0])
    goal_point = (np.where(new_map == -3)[0][0], np.where(new_map == -3)[1][0])
    start_point = tuple(map(int, start_point))
    goal_point = tuple(map(int, goal_point))
    print(f"Start point: {start_point}")
    print(f"Goal point: {goal_point}")

    # Extract obstacle information
    ytop, ybot, minx = obstacle_info
    print(f"Top wall: {ytop}")
    print(f"Bottom wall: {ybot}")
    print(f"Vertical wall left boundary: {minx}")

    return new_map, start_point, goal_point, obstacle_info

def formatting(search_pf=False):
    path, cost, expanded_nodes = search_pf()
    print("\n===== SEARCH RESULTS =====")
    print(f"Path length: {len(path) - 1}")
    print(f"Total cost: {cost}")
    print(f"expanded nodes: {expanded_nodes}")
    print(f"Number of positions: {len(path)}")
    print("\nPath:")
    path = np.array(path)
    for i, position in enumerate(path):
        print(f"Step {i}: {position}")
    return (path, cost, expanded_nodes)

def plot_path(map, path=np.array([[xx, xx*2] if xx % 2 == 0 else [xx, xx+1] for xx in range(20)]), title_="Path Planning"):
    # Convert only for visualization
    plot_path = np.asarray(path)[:, ::-1]
    pp.plotMap(map, plot_path, title_=title_)

def plot_diagnostics(map, path, diagnostics, title_prefix="A*"):
    diagnostic_info = [
        ("h", "Heuristic h(x)"),
        ("g", "Movement cost g(x)"),
        ("f", "Total cost f(x)"),
        ("order", "Expansion order")
    ]

    for key, label in diagnostic_info:
        diagnostic_map = np.array(map, dtype=float, copy=True)

        values = diagnostics[key]

        # Preserve the original start, goal and obstacle markers.
        mask = (values > 0) & (map == 0)
        diagnostic_map[mask] = values[mask]

        pp.plotMap(
            diagnostic_map,
            np.asarray(path)[:, ::-1],
            title_=f"{title_prefix} - {label}",
            colorbar_label=label
        )

def performance(algo_names=[], path_length=[ ], cost=[ ], 
                expanded_nodes=[ ], run_time=[ ], optimal_run_hit=[ ], 
                optimal_run_miss=[ ], title="Performance Metrics"):

    fig, axes = plt.subplots(1, 6, figsize=(18, 7))

    # Path Length
    axes[0].plot(range(len(algo_names)), [path_length[i][0] for i in range(len(path_length))], marker='o')
    axes[0].set_title("Path Length")
    axes[0].set_xlabel("Search Algorithm")
    axes[0].set_ylabel("Length")
    axes[0].set_xticks(range(len(algo_names)))
    axes[0].set_xticklabels(algo_names, rotation=35, ha="right")

    # Total Cost
    axes[1].plot(range(len(algo_names)), [cost[i][0] for i in range(len(cost))], marker='o', color='orange')
    axes[1].set_title("Total Cost")
    axes[1].set_xlabel("Search Algorithm")
    axes[1].set_ylabel("Cost")
    axes[1].set_xticks(range(len(algo_names)))
    axes[1].set_xticklabels(algo_names, rotation=35, ha="right")

    # Expanded Nodes
    axes[2].plot(range(len(algo_names)), [expanded_nodes[i][0] for i in range(len(expanded_nodes))], marker='o', color='green')
    axes[2].set_title("Expanded Nodes")
    axes[2].set_xlabel("Search Algorithm")
    axes[2].set_ylabel("Nodes")
    axes[2].set_xticks(range(len(algo_names)))
    axes[2].set_xticklabels(algo_names, rotation=35, ha="right")

    # Run Time
    axes[3].plot(range(len(algo_names)), [run_time[i][0] for i in range(len(run_time))], marker='o', color='purple')
    axes[3].set_title("Run Time")
    axes[3].set_xlabel("Search Algorithm")
    axes[3].set_ylabel("Time (s)")
    axes[3].set_xticks(range(len(algo_names)))
    axes[3].set_xticklabels(algo_names, rotation=35, ha="right")

    # Optimal run hit
    axes[4].plot(range(len(algo_names)), [optimal_run_hit[i][0] for i in range(len(optimal_run_hit))], marker='o', color='blue')
    axes[4].set_title("Optimal Run Hit")
    axes[4].set_xlabel("Search Algorithm")
    axes[4].set_ylabel("Hit")
    axes[4].set_xticks(range(len(algo_names)))
    axes[4].set_xticklabels(algo_names, rotation=35, ha="right")

    # Optimal run miss
    axes[5].plot(range(len(algo_names)), [optimal_run_miss[i][0] for i in range(len(optimal_run_miss))], marker='o', color='red')
    axes[5].set_title("Optimal Run Miss")
    axes[5].set_xlabel("Search Algorithm")
    axes[5].set_ylabel("Miss")
    axes[5].set_xticks(range(len(algo_names)))
    axes[5].set_xticklabels(algo_names, rotation=35, ha="right")

    plt.suptitle(title)

    plt.tight_layout()
    plt.show()

def calculate_performance_metrics(algo_names=[ ], path_length_list=[ ], cost_list=[ ], 
                                  expanded_nodes_list=[ ], run_time_list=[ ],
                                  optimal_run_list=[ ]):
    path_length_avg = []
    cost_avg = []
    expanded_nodes_avg = []
    run_time_avg = []
    optimal_run_hit_avg = []
    optimal_run_miss_avg = []

    for algo_idx in range(len(algo_names)):
        valid_path_lengths = [
            test[algo_idx]
            for test in path_length_list
            if np.isfinite(test[algo_idx])
        ]
        valid_costs = [
            test[algo_idx]
            for test in cost_list
            if np.isfinite(test[algo_idx])
        ]

        path_length_mean = np.mean(valid_path_lengths) if len(valid_path_lengths) > 0 else float('nan')
        path_length_std = np.std(valid_path_lengths, ddof=0) if len(valid_path_lengths) > 0 else float('nan')
        path_length_avg.append((path_length_mean, path_length_std))

        cost_mean = np.mean(valid_costs) if len(valid_costs) > 0 else float('nan')
        cost_std = np.std(valid_costs, ddof=0) if len(valid_costs) > 0 else float('nan')
        cost_avg.append((cost_mean, cost_std))

        expanded_nodes_mean = np.mean([test[algo_idx] for test in expanded_nodes_list])
        expanded_nodes_std = np.std([test[algo_idx] for test in expanded_nodes_list])
        expanded_nodes_avg.append((expanded_nodes_mean, expanded_nodes_std))

        run_time_mean = np.mean([test[algo_idx] for test in run_time_list])
        run_time_std = np.std([test[algo_idx] for test in run_time_list])
        run_time_avg.append((run_time_mean, run_time_std))

        valid_hits = [
            test[algo_idx][0]
            for test in optimal_run_list
            if test[algo_idx][0] is not None
        ]

        valid_misses = [
            test[algo_idx][1]
            for test in optimal_run_list
            if test[algo_idx][1] is not None
        ]

        if len(valid_hits) > 0:
            optimal_run_hit_mean = np.mean(valid_hits)
            optimal_run_hit_std = np.std(valid_hits, ddof=0)
        else:
            optimal_run_hit_mean = float('nan')
            optimal_run_hit_std = float('nan')

        if len(valid_misses) > 0:
            optimal_run_miss_mean = np.mean(valid_misses)
            optimal_run_miss_std = np.std(valid_misses, ddof=0)
        else:
            optimal_run_miss_mean = float('nan')
            optimal_run_miss_std = float('nan')

        optimal_run_hit_avg.append(
            (optimal_run_hit_mean, optimal_run_hit_std)
        )

        optimal_run_miss_avg.append(
            (optimal_run_miss_mean, optimal_run_miss_std)
        )

    return path_length_avg, cost_avg, expanded_nodes_avg, run_time_avg, optimal_run_hit_avg, optimal_run_miss_avg


def export_results_to_csv(
    algorithms,
    path_length_avg,
    cost_avg,
    expanded_nodes_avg,
    map_size,
    start_point,
    goal_point,
    num_tests,
    run_time,       
    optimal_run_hit_avg,
    optimal_run_miss_avg,
    filename="Task_1b_Results.csv"
):

    length_algorithms = len(algorithms)

    results = {
        "Map Width": [map_size[0]] * length_algorithms,
        "Map Height": [map_size[1]] * length_algorithms,
        "Start Point": [str(start_point)] * length_algorithms,
        "Goal Point": [str(goal_point)] * length_algorithms,
        "Number of Tests": [num_tests] * length_algorithms,
        "Algorithm": algorithms,
        "Run Time": [f'{run_time[i][0]:.5f} ± {run_time[i][1]:.5f}' for i in range(length_algorithms)],
        "Average Path Length": [f'{path_length_avg[i][0]:.2f} ± {path_length_avg[i][1]:.2f}' for i in range(length_algorithms)],
        "Average Cost": [f'{cost_avg[i][0]:.2f} ± {cost_avg[i][1]:.2f}' for i in range(length_algorithms)],
        "Average Expanded Nodes": [f'{expanded_nodes_avg[i][0]:.2f} ± {expanded_nodes_avg[i][1]:.2f}' for i in range(length_algorithms)],
        "Optimal Run Hit": [f'{optimal_run_hit_avg[i][0]:.5f} ± {optimal_run_hit_avg[i][1]:.5f}' for i in range(length_algorithms)],
        "Optimal Run Miss": [f'{optimal_run_miss_avg[i][0]:.5f} ± {optimal_run_miss_avg[i][1]:.5f}' for i in range(length_algorithms)]
    }

    df = pd.DataFrame(results)

    output_path = (
    Path(__file__).resolve().parent.parent
    / "Performance_results"
    / filename)

    output_path.parent.mkdir(parents=True, exist_ok=True)

    df.to_csv(output_path, index=False, encoding="utf-8-sig")

    print(f"Results exported to: {output_path}")

def measure_time(search_pf=False):
    import time
    start_time = time.time()
    path, cost, expanded_nodes = search_pf()
    end_time = time.time()
    elapsed_time = end_time - start_time
    if path is not None:
        path = np.array(path)
    return path, cost, expanded_nodes, elapsed_time

def measure_optimal_run(shortest_path_length, algo_path_length):

    optimal_run_hit = 0.0
    optimal_run_miss = 0.0

    # The map itself is unsolvable: exclude this trial
    if not np.isfinite(shortest_path_length):
        return None, None

    # The map is solvable, but this algorithm failed
    if not np.isfinite(algo_path_length):
        optimal_run_hit = 0.0
        optimal_run_miss = 1.0

    if algo_path_length == shortest_path_length:
        optimal_run_hit = 1.0
        optimal_run_miss = 0.0
    else:
        optimal_run_hit = 0.0
        optimal_run_miss = 1.0

    return optimal_run_hit, optimal_run_miss
