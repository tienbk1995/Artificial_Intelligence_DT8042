import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(PROJECT_ROOT))

def validate_path(map, path, start, goal):

    valid_rules = False

    if path is None:
        print("Error: no path found")
        return valid_rules

    # Check starting position
    if tuple(path[0]) != start:
        print("Error: Incorrect starting position")
        return valid_rules


    # Check goal position
    if tuple(path[-1]) != goal:
        print("Error: Incorrect goal position")
        return valid_rules


    # Check obstacles and movements
    for i in range(len(path)):

        x, y = path[i]

        # Check obstacle
        if map[x][y] == -1:
            print("Error: Path crosses an obstacle")
            return valid_rules


        # Check movement between consecutive positions
        if i > 0:
            previous = path[i - 1]

            distance = abs(x - previous[0]) + abs(y - previous[1])

            if distance != 1:
                print("Error: Invalid movement")
                return valid_rules

    valid_rules = True

    print("all rules are valid!")

    return valid_rules