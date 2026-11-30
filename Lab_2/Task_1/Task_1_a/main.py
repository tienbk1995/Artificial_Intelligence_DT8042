import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(PROJECT_ROOT))

from Lab_2.Task_1.Code_Sample import path_planning as pp
import random
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd

import unin_random as unin_ran
import unin_BFS as BFS
import unin_DFS as DFS
import in_greedy as greedy
import in_astar as astar
import validation as val
from Lab_2.Task_1.Lib_Search import lib as library

if __name__ == "__main__":
    size_x, size_y = random.randint(20, 100), random.randint(20, 100)
    new_map, start_point, goal_point, obstacle_info = library.init_map([size_x, size_y], with_obstacles=False)

    search_func = input("Enter the search function to use (random, BFS, DFS, greedy, astar): ").strip().lower()
    heuristic_choice = None

    match search_func:
        case "greedy":
            heuristic_choice = input("Enter the heuristic to use (eucl, manh): ").strip().lower()
            if heuristic_choice not in ["eucl", "manh"]:
                print("Invalid heuristic choice. Please choose 'euclidean' or 'manhattan'.")
                exit(1)
            elif heuristic_choice == "eucl":
                greedy_path_euclidean, greedy_cost_euclidean, greedy_expanded_nodes = library.formatting(search_pf=lambda: greedy.greedy_search(map=new_map, start=start_point, goal=goal_point, heuristic=greedy.euclidean_distance))
                val.validate_path(new_map, greedy_path_euclidean, start_point, goal_point)
                library.plot_path(new_map, greedy_path_euclidean, title_="Greedy Search with Euclidean Heuristic")
            elif heuristic_choice == "manh":
                greedy_path_manhattan, greedy_cost_manhattan, greedy_expanded_nodes = library.formatting(search_pf=lambda: greedy.greedy_search(map=new_map, start=start_point, goal=goal_point, heuristic=greedy.manhattan_distance))
                val.validate_path(new_map, greedy_path_manhattan, start_point, goal_point)
                library.plot_path(new_map, greedy_path_manhattan, title_="Greedy Search with Manhattan Heuristic")
        case "astar":
            heuristic_choice = input("Enter the heuristic to use (eucl, manh): ").strip().lower()
            if heuristic_choice not in ["eucl", "manh"]:
                print("Invalid heuristic choice. Please choose 'euclidean' or 'manhattan'.")
                exit(1)
            elif heuristic_choice == "eucl":
                astar_path_euclidean, astar_cost_euclidean, astar_expanded_nodes = library.formatting(search_pf=lambda: astar.A_star_search(map=new_map, start=start_point, goal=goal_point, heuristic=astar.euclidean_distance))
                val.validate_path(new_map, astar_path_euclidean, start_point, goal_point)
                library.plot_path(new_map, astar_path_euclidean, title_="A* Search with Euclidean Heuristic")
            elif heuristic_choice == "manh":
                astar_path_manhattan, astar_cost_manhattan, astar_expanded_nodes = library.formatting(search_pf=lambda: astar.A_star_search(map=new_map, start=start_point, goal=goal_point, heuristic=astar.manhattan_distance))
                val.validate_path(new_map, astar_path_manhattan, start_point, goal_point)
                library.plot_path(new_map, astar_path_manhattan, title_="A* Search with Manhattan Heuristic")
        case "random":
            print("Random search selected. Note: This may not find a path in some cases.")
            rand_path, rand_cost, rand_expanded_nodes = library.formatting(search_pf=lambda: unin_ran.randomS(map=new_map, start=start_point, goal=goal_point))
            val.validate_path(new_map, rand_path, start_point, goal_point)
            library.plot_path(new_map, rand_path, title_="Random Search")
        case "bfs":
            print("BFS search selected.")
            BFS_path, BFS_cost, BFS_expanded_nodes = library.formatting(search_pf=lambda: BFS.BFS(map=new_map, start=start_point, goal=goal_point))
            val.validate_path(new_map, BFS_path, start_point, goal_point)
            library.plot_path(new_map, BFS_path, title_="Breadth-First Search")
        case "dfs":
            print("DFS search selected.")
            DFS_path, DFS_cost, DFS_expanded_nodes = library.formatting(search_pf=lambda: DFS.DFS(map=new_map, start=start_point, goal=goal_point))
            val.validate_path(new_map, DFS_path, start_point, goal_point)
            library.plot_path(new_map, DFS_path, title_="Depth-First Search")


