import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(PROJECT_ROOT))

from Lab_2.Task_1.Code_Sample import path_planning as pp
import random
import numpy as np
import matplotlib.pyplot as plt

import Lab_2.Task_1.Task_1_a.unin_random as unin_ran
import Lab_2.Task_1.Task_1_a.unin_BFS as BFS
import Lab_2.Task_1.Task_1_a.unin_DFS as DFS
import Lab_2.Task_1.Task_1_a.in_greedy as greedy
import Lab_2.Task_1.Task_1_a.in_astar as astar
import Lab_2.Task_1.Task_1_a.validation as val
import in_astar_new as astar_new
from Lab_2.Task_1.Lib_Search import lib as library

all_path_length_list = []
all_cost_list = []
all_expanded_nodes_list = []
all_run_time_list = []
all_optimal_run_list = []

if __name__ == "__main__":

    number_of_tests = int(input("Enter the number of tests to run: "))
    plot_results_each_test = input("Do you want to plot the results each test? (y/n): ").lower()
    validate_results = input("Do you want to validate the results each test? (y/n): ").lower()
    plot_results_avg = input("Do you want to plot the average results of all tests? (y/n): ").lower()
    csv_output = input("Do you want to save the results to a CSV file? (y/n): ").lower()

    for test_num in range(number_of_tests):

        optimal_data_per_test = []

        shortest_path_length = float('inf')

        size_x, size_y = random.randint(30, 100), random.randint(45, 100)
        new_map, start_point, goal_point, obstacle_info = library.init_map([size_x, size_y], with_obstacles=True)

        # BFS run #0
        BFS_path, BFS_cost, BFS_expanded_nodes, BFS_run_time = \
        library.measure_time(
            search_pf=lambda: BFS.BFS(map=new_map, start=start_point, goal=goal_point
                                    ))
        shortest_path_length = len(BFS_path) - 1 if BFS_path is not None else float('inf')
        BFS_path_length = len(BFS_path) - 1 if BFS_path is not None else float('inf')
        optimal_run_hit_bfs, unsolved_run_hit_bfs = library.measure_optimal_run(shortest_path_length, BFS_path_length)
        optimal_data_per_test.append((optimal_run_hit_bfs, unsolved_run_hit_bfs))

        # Greedy with euclidean heuristic run #1
        greedy_path_euclidean, greedy_cost_euclidean, greedy_expanded_nodes_euclidean, greedy_run_time_euclidean = \
        library.measure_time(
            search_pf=lambda: greedy.greedy_search(map=new_map, start=start_point, goal=goal_point, 
                                                   heuristic=greedy.euclidean_distance
                                                ))
        greedy_path_euclidean_length = len(greedy_path_euclidean) - 1 if greedy_path_euclidean is not None else float('inf')
        optimal_run_hit_greedy_euclidean, unsolved_run_hit_greedy_euclidean = library.measure_optimal_run(shortest_path_length, greedy_path_euclidean_length)
        optimal_data_per_test.append((optimal_run_hit_greedy_euclidean, unsolved_run_hit_greedy_euclidean))

        # Greedy with manhattan heuristic run #2
        greedy_path_manhattan, greedy_cost_manhattan, greedy_expanded_nodes_manhattan, greedy_run_time_manhattan = \
        library.measure_time(
            search_pf=lambda: greedy.greedy_search(map=new_map, start=start_point, goal=goal_point, 
                                                   heuristic=greedy.manhattan_distance
                                                ))
        greedy_path_manhattan_length = len(greedy_path_manhattan) - 1 if greedy_path_manhattan is not None else float('inf')
        optimal_run_hit_greedy_manhattan, unsolved_run_hit_greedy_manhattan = library.measure_optimal_run(shortest_path_length, greedy_path_manhattan_length)
        optimal_data_per_test.append((optimal_run_hit_greedy_manhattan, unsolved_run_hit_greedy_manhattan))

        # A* with euclidean heuristic run #3
        astar_path_euclidean, astar_cost_euclidean, astar_expanded_nodes_euclidean, astar_run_time_euclidean = \
        library.measure_time(
            search_pf=lambda: astar.A_star_search(map=new_map, start=start_point, goal=goal_point, 
                                                  heuristic=astar.euclidean_distance
                                                ))
        astar_path_euclidean_length = len(astar_path_euclidean) - 1 if astar_path_euclidean is not None else float('inf')
        optimal_run_hit_astar_euclidean, unsolved_run_hit_astar_euclidean = library.measure_optimal_run(shortest_path_length, astar_path_euclidean_length)
        optimal_data_per_test.append((optimal_run_hit_astar_euclidean, unsolved_run_hit_astar_euclidean))

        # A* with manhattan heuristic run #4
        astar_path_manhattan, astar_cost_manhattan, astar_expanded_nodes_manhattan, astar_run_time_manhattan = \
        library.measure_time(
            search_pf=lambda: astar.A_star_search(map=new_map, start=start_point, goal=goal_point, 
                                                  heuristic=astar.manhattan_distance
                                                ))
        astar_path_manhattan_length = len(astar_path_manhattan) - 1 if astar_path_manhattan is not None else float('inf')
        optimal_run_hit_astar_manhattan, unsolved_run_hit_astar_manhattan = library.measure_optimal_run(shortest_path_length, astar_path_manhattan_length)
        optimal_data_per_test.append((optimal_run_hit_astar_manhattan, unsolved_run_hit_astar_manhattan))

        # A* with custom heuristic run #5
        astar_path_custom, astar_cost_custom, astar_expanded_nodes_custom, astar_run_time_custom = \
        library.measure_time(
            search_pf=lambda: astar_new.A_star_search_custom(
                map=new_map, start=start_point, goal=goal_point, obstacle_info=obstacle_info, 
                heuristic=None, 
                make_custom_heuristic=astar_new.make_custom_heuristic, 
                plot_map=None, diagnostics=None
                ))
        astar_path_custom_length = len(astar_path_custom) - 1 if astar_path_custom is not None else float('inf')
        optimal_run_hit_astar_custom, unsolved_run_hit_astar_custom = library.measure_optimal_run(shortest_path_length, astar_path_custom_length)
        optimal_data_per_test.append((optimal_run_hit_astar_custom, unsolved_run_hit_astar_custom))

        # Random search run #6
        rand_path, rand_cost, rand_expanded_nodes, rand_run_time = \
        library.measure_time(
            search_pf=lambda: unin_ran.randomS(map=new_map, start=start_point, goal=goal_point
                                            ))
        rand_path_length = len(rand_path) - 1 if rand_path is not None else float('inf')
        optimal_run_hit_rand, unsolved_run_hit_rand = library.measure_optimal_run(shortest_path_length, rand_path_length)
        optimal_data_per_test.append((optimal_run_hit_rand, unsolved_run_hit_rand))

        # DFS run #7
        DFS_path, DFS_cost, DFS_expanded_nodes, DFS_run_time = \
        library.measure_time(
            search_pf=lambda: DFS.DFS(map=new_map, start=start_point, goal=goal_point
                                    ))
        DFS_path_length = len(DFS_path) - 1 if DFS_path is not None else float('inf')
        optimal_run_hit_dfs, unsolved_run_hit_dfs = library.measure_optimal_run(shortest_path_length, DFS_path_length)
        optimal_data_per_test.append((optimal_run_hit_dfs, unsolved_run_hit_dfs))

        if validate_results == "y":
            val.validate_path(new_map, greedy_path_euclidean, start_point, goal_point)
            val.validate_path(new_map, greedy_path_manhattan, start_point, goal_point)
            val.validate_path(new_map, astar_path_euclidean, start_point, goal_point)
            val.validate_path(new_map, astar_path_manhattan, start_point, goal_point)
            val.validate_path(new_map, astar_path_custom, start_point, goal_point)
            val.validate_path(new_map, rand_path, start_point, goal_point)
            val.validate_path(new_map, BFS_path, start_point, goal_point)
            val.validate_path(new_map, DFS_path, start_point, goal_point)

        all_path_length = [
            BFS_path_length,
            greedy_path_euclidean_length,
            greedy_path_manhattan_length,
            astar_path_euclidean_length,
            astar_path_manhattan_length,
            astar_path_custom_length,
            rand_path_length,
            DFS_path_length 
            ]
        
        all_cost = [
            BFS_cost,
            greedy_cost_euclidean, 
            greedy_cost_manhattan, 
            astar_cost_euclidean, 
            astar_cost_manhattan,
            astar_cost_custom,
            rand_cost, 
            DFS_cost, 
        ]
        
        all_expanded_nodes = [
            BFS_expanded_nodes,
            greedy_expanded_nodes_euclidean, 
            greedy_expanded_nodes_manhattan, 
            astar_expanded_nodes_euclidean, 
            astar_expanded_nodes_manhattan,
            astar_expanded_nodes_custom, 
            rand_expanded_nodes, 
            DFS_expanded_nodes, 
            ]

        all_run_time = [
            BFS_run_time,
            greedy_run_time_euclidean, 
            greedy_run_time_manhattan, 
            astar_run_time_euclidean, 
            astar_run_time_manhattan,
            astar_run_time_custom,
            rand_run_time, 
            DFS_run_time, 
            ]

        algo_names = [
        "BFS",
        "Greedy (Euclidean)",
        "Greedy (Manhattan)",
        "A* (Euclidean)",
        "A* (Manhattan)",
        "A* (Custom Heuristic)",
        "Random",
        "DFS",
        ]

        all_path_length_list.append(all_path_length)
        all_cost_list.append(all_cost)
        all_expanded_nodes_list.append(all_expanded_nodes)
        all_run_time_list.append(all_run_time)
        all_optimal_run_list.append(optimal_data_per_test)

        if plot_results_each_test == "y":
            library.plot_path(new_map, greedy_path_euclidean, title_="Greedy Search with Euclidean Heuristic")
            library.plot_path(new_map, greedy_path_manhattan, title_="Greedy Search with Manhattan Heuristic")
            library.plot_path(new_map, astar_path_euclidean, title_="A* Search with Euclidean Heuristic")
            library.plot_path(new_map, astar_path_manhattan, title_="A* Search with Manhattan Heuristic")
            library.plot_path(new_map, rand_path, title_="Random Search")
            library.plot_path(new_map, BFS_path, title_="Breadth-First Search")
            library.plot_path(new_map, DFS_path, title_="Depth-First Search")
            library.plot_path(new_map, astar_path_custom, title_="A* Search with Custom Heuristic")

        # Generate diagnostic plots for the first trial only.
        if test_num == 0 and plot_results_each_test == "y":

            diagnostic_data = {}

            diagnostic_path, _, _ = astar_new.A_star_search_custom(
                map=new_map,
                start=start_point,
                goal=goal_point,
                obstacle_info=obstacle_info,
                heuristic=None,
                make_custom_heuristic=astar_new.make_custom_heuristic,
                plot_map=None,
                diagnostics=diagnostic_data
            )

            if diagnostic_path is not None:
                library.plot_diagnostics(
                    new_map,
                    diagnostic_path,
                    diagnostic_data,
                    title_prefix="A* Custom Heuristic - Rotated H"
                )

    # Calculate average metrics after all tests
    average_path_length, average_cost, average_expanded_nodes, average_run_time, \
    average_optimal_run_hit, average_optimal_run_miss = \
    library.calculate_performance_metrics(algo_names, all_path_length_list, all_cost_list, 
                                              all_expanded_nodes_list, all_run_time_list, all_optimal_run_list)

    if csv_output == "y":
        library.export_results_to_csv(algo_names, average_path_length, average_cost, average_expanded_nodes, 
                                          [size_x, size_y], start_point, goal_point, number_of_tests,
                                          average_run_time, average_optimal_run_hit, average_optimal_run_miss,
                                          filename="performance_metrics_1b.csv")

    # for average performance metrics across all tests, plot the results
    if plot_results_avg == "y":
        library.performance(algo_names, average_path_length, average_cost, average_expanded_nodes, 
                                average_run_time, average_optimal_run_hit, average_optimal_run_miss, 
                                title="Average Performance Metrics Across All Tests")


