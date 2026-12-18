import numpy as np
import time

# Init map parameters
def Init_map(map_file):
    file1 = open(f"C:\\Users\\Tien Phan\\OneDrive\\Desktop\\Halmstad_2026\\Programme\\Materials\\Semester_1\\Artificial_Intelligence_DT8042\\Lab\\All_Lab\\Lab_3\\Task\\{map_file}", 'r') 
    (W, H) = [t(s) for t,s in zip((int,int),file1.readline().split())]
    noise = [t(s) for t,s in zip((float,str),file1.readline().split())][0]
    immediate_rewards = [t(s) for t,s in zip((float,str),file1.readline().split())][0]
    N = W*H #total number of states
    NA = 4 #number of actions
    T = np.zeros((N,N,NA)) #state transition probabilities
    Directions = np.array(['L','R','U','D'])
    Rewards = np.zeros((N,1)) + immediate_rewards #immediate rewards
    Terminals = np.zeros((N,1)) #terminal states
    Walls = np.zeros((N,1)) #(internal) wall states
    prob1 = 1-noise
    prob2 = noise/2
    while True: 
        line = file1.readline() 
        if not line: 
            break
        if line.find('T') != -1:
            (_,x, y, r) = [t(s) for t,s in zip((str,int,int,float),line.split())]
            Terminals[y*W+x] = 1
            Rewards[y*W+x] = r
        if line.find('W') != -1:
            (_,x, y) = [t(s) for t,s in zip((str,int,int),line.split())]
            Walls[y*W+x] = 1     
    file1.close()
    for i in range(W):
        for j in range(H):
            if i+1<W and Walls[j*W+i+1]==0: #not wall on the right
                T[j*W+i,j*W+i+1,1] += prob1 
                T[j*W+i,j*W+i+1,2] += prob2
                T[j*W+i,j*W+i+1,3] += prob2
            else:
                T[j*W+i,j*W+i,1] += prob1 
                T[j*W+i,j*W+i,2] += prob2
                T[j*W+i,j*W+i,3] += prob2
            if i-1>=0 and Walls[j*W+i-1]==0: #not wall on the left
                T[j*W+i,j*W+i-1,0] += prob1 
                T[j*W+i,j*W+i-1,2] += prob2
                T[j*W+i,j*W+i-1,3] += prob2
            else:
                T[j*W+i,j*W+i,0] += prob1 
                T[j*W+i,j*W+i,2] += prob2
                T[j*W+i,j*W+i,3] += prob2
            if j+1<H and Walls[(j+1)*W+i]==0: #not wall below
                T[j*W+i,(j+1)*W+i,3] += prob1 
                T[j*W+i,(j+1)*W+i,0] += prob2
                T[j*W+i,(j+1)*W+i,1] += prob2
            else:
                T[j*W+i,j*W+i,3] += prob1 
                T[j*W+i,j*W+i,0] += prob2
                T[j*W+i,j*W+i,1] += prob2       
            if j-1>=0 and Walls[(j-1)*W+i]==0: #not wall above
                T[j*W+i,(j-1)*W+i,2] += prob1 
                T[j*W+i,(j-1)*W+i,0] += prob2
                T[j*W+i,(j-1)*W+i,1] += prob2
            else:
                T[j*W+i,j*W+i,2] += prob1 
                T[j*W+i,j*W+i,0] += prob2
                T[j*W+i,j*W+i,1] += prob2
    return W, H, N, NA, T, Directions, Rewards, Terminals, Walls
# End of map parameters initialization

# Performance helper - Measure the execution time of a function

factor_util = {
    "vi_iterations": 0,
    "pi_evaluations": 0,
    "pi_improvements": 0
}

def measure_convergence_time(func, *args):
    start_time = time.time()  # Record the start time
    result = func(*args)  # Execute the function with provided arguments
    end_time = time.time()  # Record the end time
    convergence_time = end_time - start_time  # Calculate the execution time
    return result, convergence_time  # Return the result of the function and its execution time

# Helper - Visualize the Grid World environment
def visualize_grid_world(W, H, Walls, Terminals, Rewards):
    grid = np.full((H, W), '.', dtype=object)

    # Mark internal walls
    for s in range(N):
        if Walls[s] == 1:
            y, x = divmod(s, W)
            grid[y, x] = '#'

    # Mark terminal states
    for s in range(N):
        if Terminals[s] == 1:
            y, x = divmod(s, W)
            grid[y, x] = f'{Rewards[s, 0]:+.0f}'

    print("Grid World:")
    print(grid)

# Helper - Display map results for each algorithm
def display_map(algo_value, algo_policy):
    print(algo_value.reshape((H,W)))
    maze = Directions[algo_policy.astype(int)]
    maze[Walls==1] = 'W'
    maze[Terminals==1] = 'G'
    print(maze.reshape((H,W)))



# Main algorithms for solving the Grid World environment
def value_iteration(gamma, T, Rewards, Terminals, Walls):   
    N, NA = T.shape[0], T.shape[2] # Init states and actions
    V = np.zeros((N,1)) # Init value function
    Policy = np.zeros((N,1)) # Init policy, choosing the first action for each state
    while True: # Keep iterating until convergence
        V_old = np.copy(V) # Store the old value function for convergence check
        for s in range(N): # Loop through all states
            if Walls[s]==1: continue # Skip wall states
            if Terminals[s]==1: # Update the value function for terminal states and skip further evaluation
                V[s] = Rewards[s]
                continue
            Q = np.zeros((NA,1)) # Create a Q-value array to evaluate all actions for the current state
            for a in range(NA): # Loop through all actions to compute their Q-values
                # Compute the Q-value for the current state-action pair using the Bellman equation
                Q[a,0] = Rewards[s,0] + gamma*np.dot(T[s,:,a],V[:,0])
                factor_util["vi_iterations"] += 1  # Increment the iteration count for performance tracking
            # Update the value function and policy for the current state based on the maximum Q-value
            V[s] = np.max(Q)
            # Update the policy for the current state to choose the action with the highest Q-value
            Policy[s] = np.argmax(Q)
        # Check for convergence by taking difference between the old and new value functions against a small threshold
        if np.sum(np.abs(V-V_old))<1e-10:
            # If the value function has converged, break the loop and return the final value function and policy
            break
    return V, Policy


def policy_iteration(gamma, T, Rewards, Terminals, Walls): 
    N, NA = T.shape[0], T.shape[2] # Init states and actions
    VP = np.zeros((N,1)) # Init value function
    # Policy = np.random.randint(0,NA,size=(N,1)) # Init random policy, choosing a random action for each state
    Policy = np.ones((N,1)) # Init policy, choosing the second action for each state
    convergence = 1e-10 # Convergence threshold for policy evaluation
    Is_Policy_Stable = False
    # Implement PI
    while not Is_Policy_Stable: # Keep evaluating and improving the policy until it becomes stable
        # 1. Policy Evaluation
        while True:
            # Keep evaluating the value function until convergence
            VP_old = np.copy(VP) # Store the old value function for convergence check
            for s in range(N): # Loop through all states
                if Walls[s]==1: continue # Skip wall states
                if Terminals[s]==1: # Skip terminal states
                    VP[s] = Rewards[s] # Achieve the reward for terminal states and skip further evaluation
                    continue
                # Update the value function based on the current policy
                a = int(Policy[s,0])
                factor_util["pi_evaluations"] += 1
                VP[s,0] = Rewards[s,0] + gamma*np.dot(T[s,:,a],VP[:,0])
            # Break if the value function has converged
            if np.sum(np.abs(VP-VP_old))<convergence:
                break
        # 2. Policy Improvement
        Is_Policy_Stable = True # Assume the policy is stable until proven otherwise
        for s in range(N): # Loop through all states again to improve the policy
            if Walls[s]==1: continue # Skip wall states
            # Skip terminal states, do not assign rewards since we only update the policy for non-terminal states
            if Terminals[s]==1:
                continue
            old_policy = int(Policy[s,0]) # Store the old policy for comparison
            Q = np.zeros((NA,1)) # Create a Q-value array to evaluate all actions for the current state
            for a in range(NA): # Loop through all actions to compute their Q-values
                Q[a,0] = Rewards[s,0] + gamma*np.dot(T[s,:,a],VP[:,0])
            new_policy = np.argmax(Q) # Choose the action with the highest Q-value as the new policy
            if new_policy != old_policy: # Compare the new policy with the old one to check for stability
                Is_Policy_Stable = False # Policy has changed, so it is not stable yet, keep Policy iteration going
            factor_util["pi_improvements"] += 1
            Policy[s] = new_policy # Update the current policy for the next iteration or final output
    return VP, Policy


def TD_learning(N_episodes, alpha, gamma, T, Rewards, Terminals, Walls):
    # Initialize the value function and policy for the agent 
    N, NA = T.shape[0], T.shape[2]
    max_steps = 1000 # Maximum number of steps per episode to prevent infinite loops
    V = np.zeros((N,1))
    # Initialize a random policy for the agent to follow during the learning process
    # Policy = np.random.randint(0,NA,size=(N,1))
    Policy = np.ones((N,1)) # Init policy, choosing the second action for each state

    V[Terminals[:,0]==1] = Rewards[Terminals[:,0]==1]
    # Implement TD
    # Keep iterating through episodes to learn the value function under a fixed policy
    # An episode starts from a random non-terminal state
    # and continues until a terminal state is reached
    for e in range(N_episodes):
        step_count = 0 # Initialize step count for the current episode
        s = np.random.randint(0,N) # Start from a random state
        while Terminals[s]==1 or Walls[s]==1: # Change the state arbitrarily if it is a terminal or wall state
            s = np.random.randint(0,N)
         # Continue the episode until a terminal state is reached or the maximum number of steps is exceeded
        while Terminals[s]==0 and step_count < max_steps:
            a = int(Policy[s,0]) # Choose the action based on the current policy
            # Simulate the next state based on the transition probabilities
            # Inverse transform sampling
            u = np.random.uniform(0,1)
            s1 = np.argmax(u<np.cumsum(T[s,:,a]))
            # Update the value function using the TD update rule
            V[s,0] = V[s,0] + alpha*(Rewards[s,0] + gamma*V[s1,0] - V[s,0])
            # Move to the next state for the next iteration of the current episode
            s = s1
            step_count += 1 # Increment the step count for the current episode
        # Agent reaches a terminal state, update alpha for annealing per episode
        # Potentially leading to convergence of the value function as learning progresses
        alpha = alpha*0.9999 # Modify here for other annealing regimes
    return V, Policy


def Q_learning(N_episodes, epsilon, alpha, gamma, T, Rewards, Terminals, Walls): 
    N, NA = T.shape[0], T.shape[2] # Init states and actions
    Q = np.zeros((N,NA)) # Init Q-values (state-action pairs)
    # Set the Q-values for terminal states to their corresponding rewards
    Q[Terminals[:,0]==1, :] = Rewards[Terminals[:,0]==1]

    # Implement Q-learning
    # Keep iterating through episodes to learn the optimal Q-values and policy
    # An episode starts from a random non-terminal state
    # and continues until a terminal state is reached
    for e in range(N_episodes):
        s = np.random.randint(0,N) # Start from a random state
        while Terminals[s]==1 or Walls[s]==1: # Change the state arbitrarily if it is a terminal or wall state
            s = np.random.randint(0,N)
        # Continue the episode until a terminal state is reached
        while Terminals[s]==0:
            # generate a random number to decide whether to explore or exploit
            u = np.random.uniform(0,1)
            if u<epsilon: # Explore: choose a random action if the random number is less than epsilon
                a = int(np.floor(np.random.uniform(0,NA)))
            else: # Exploit: choose the action with the highest Q-value for the current state
                a = np.argmax(Q[s,:])
            # generate a random number to determine the next state based on the transition probabilities
            u = np.random.uniform(0,1)
            # Use the cumulative sum of transition probabilities to find the next state
            # Inverse transform sampling
            s1 = np.argmax(u<np.cumsum(T[s,:,a]))
            # Update the Q-value for the current state-action pair using the Q-learning update rule
            Q[s,a] += alpha*(Rewards[s,0] + gamma*np.max(Q[s1,:]) - Q[s,a])
            # Update current state for the next iteration of the current episode
            s = s1
        # Agent reaches a terminal state, update epsilon and alpha for annealing
        # Encourages exploration in the beginning and exploitation towards the end of learning
        # Reduce learning rate alpha and exploration rate epsilon per episode to allow the agent to converge to an optimal policy
        epsilon = epsilon*0.9999 # Modify here for other annealing regimes
        alpha = alpha*0.9999 # Modify here for other annealing regimes
    # Finish all episodes, compute the value function and policy from the learned Q-values
    V = np.max(Q,axis=1)
    V = V[:,None]
    V[Terminals==1] = Rewards[Terminals==1]
    # Compute the optimal policy by selecting the action with the highest Q-value for each state
    Policy = np.array(np.argmax(Q,axis=1)).reshape((N,1))
    return V, Policy


# Main execution block to run the algorithms and display results
if __name__ == "__main__":
    gamma = 1 # Discount factor for future rewards
    alpha = 0.9 # Learning rate for TD and Q-learning
    epsilon = 0.5 # Exploration rate for Q-learning
    N_episodes = 20000 # Number of episodes for TD and Q-learning

    grid_files = ["grid1.txt", "grid2.txt", "grid3.txt"]  # List of grid files to test

    for grid_file in grid_files:
        print(f"Testing on grid file: {grid_file}")
        print("---------------------------------------------------------------------------------------")

        W, H, N, NA, T, Directions, Rewards, Terminals, Walls = Init_map(grid_file)  # Initialize the map parameters using the first grid file

        List_of_algorithms = [
                            "V_VU", 
                            "V_PI", 
                            "V_TD", 
                            "V_Q"
                            ]

        #Value iteration
        if "V_VU" in List_of_algorithms:
            print("---------Start of Value Iteration--------------------------------------------------")
            (V_VI, Policy_VI), convergence_time = measure_convergence_time(value_iteration, gamma, T, Rewards, Terminals, Walls)
            print("Value Iteration:")
            display_map(V_VI, Policy_VI)
            print(f"Value Iteration Convergence Time: {convergence_time:.6f} seconds")
            print("Value Iterations:", factor_util["vi_iterations"])
            print("---------End of Value Iteration----------------------------------------------------")

        #Policy iteration
        if "V_PI" in List_of_algorithms:
            print("---------Start of Policy Iteration--------------------------------------------------")
            (V_PI, Policy_PI), convergence_time = measure_convergence_time(policy_iteration, gamma, T, Rewards, Terminals, Walls)
            print("Policy Iteration:")
            display_map(V_PI, Policy_PI)
            print(f"Policy Iteration Convergence Time: {convergence_time:.6f} seconds")
            print("Policy Evaluations:", factor_util["pi_evaluations"])
            print("Policy Improvements:", factor_util["pi_improvements"])
            print("---------End of Policy Iteration----------------------------------------------------")

        #TD-Learning
        if "V_TD" in List_of_algorithms:
            print("---------Start of TD-Learning--------------------------------------------------")
            (V_TD, Policy_TD), convergence_time = measure_convergence_time(TD_learning, N_episodes, alpha, gamma, T, Rewards, Terminals, Walls)
            print("TD-Learning:")
            display_map(V_TD, Policy_TD)
            print(f"TD-Learning Convergence Time: {convergence_time:.6f} seconds")
            print("---------End of TD-Learning----------------------------------------------------")

        #Q-Learning
        if "V_Q" in List_of_algorithms:
            print("---------Start of Q-Learning--------------------------------------------------")
            (V_Q, Policy_Q), convergence_time = measure_convergence_time(Q_learning, N_episodes, epsilon, alpha, gamma, T, Rewards, Terminals, Walls)
            print("Q-Learning:")
            display_map(V_Q, Policy_Q)
            print(f"Q-Learning Convergence Time: {convergence_time:.6f} seconds")
            print("---------End of Q-Learning----------------------------------------------------")

        print(f"---------------------End of Test: {grid_file}--------------------------------\n")
