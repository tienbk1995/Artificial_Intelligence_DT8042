#---------------------------------------------Phan Dinh Nhat Tien---------------------------------------------
#--------------------------Task 1, 2, 3a----------------------------------------------------------------------
import numpy as np
import os, time, random, bisect
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
os.chdir(os.path.dirname(os.path.abspath(__file__)))
# Init map parameters
def Init_map(map_file):
    file1 = open(map_file, 'r')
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
        for k in factor_util: factor_util[k] = 0
        print(f"Testing on grid file: {grid_file}")
        print("---------------------------------------------------------------------------------------")

        W, H, N, NA, T, Directions, Rewards, Terminals, Walls = Init_map(grid_file)  # Initialize the map parameters using the first grid file

        List_of_algorithms = [
                            "V_VI", 
                            "V_PI", 
                            "V_TD", 
                            "V_Q"
                            ]

        #Value iteration
        if "V_VI" in List_of_algorithms:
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

#-------------------------------------End of Tien-------------------------------------------------------------------
#-------------------------------------------------------------------------------------------------------------------
#---------------------------------------------Habiba Khalid---------------------------------------------------------
# ===== Task 3b-e: uses ONLY the functions written above =====
SEEDS = range(5)

def run_task3(grid):
    W,H,N,NA,T,Directions,Rewards,Terminals,Walls = Init_map(grid)
    free = (Terminals[:,0]==0) & (Walls[:,0]==0)
    V_opt,_ = value_iteration(1, T, Rewards, Terminals, Walls)
    V_pi,_ = policy_iteration(1, T, Rewards, Terminals, Walls)
    print("\n########", grid, "max |VI-PI| =", np.abs(V_opt-V_pi).max())

    print("--- 3b: immediate reward")
    for r in (-2, -0.4, -0.04, -0.001):
        R = Rewards.copy(); R[Terminals==0] = r
        V,P = value_iteration(1, T, R, Terminals, Walls)
        V2,P2 = policy_iteration(1, T, R, Terminals, Walls)
        maze = Directions[P.astype(int)]; maze[Walls==1]='W'; maze[Terminals==1]='G'
        print("r =", r, "max |VI-PI| =", round(float(np.abs(V-V2).max()),8)); print(maze.reshape((H,W)))

    # exact values of the fixed "always Right" policy, only used to measure the TD error
    A = np.eye(N); b = Rewards[:,0].copy()
    A[free] -= T[free,:,1]; b[Walls[:,0]==1] = 0
    V_right = np.linalg.solve(A,b)

    def rmse(V,ref): return np.sqrt(np.mean((V[:,0][free]-ref[free])**2))
    def policy_ok(P):
        q = np.stack([Rewards[:,0]+T[:,:,a]@V_opt[:,0] for a in range(NA)],1)
        return 100*np.mean(q[np.arange(N),P[:,0].astype(int)][free] >= q.max(1)[free]-1e-6)

    def test(label, episodes=20000, alpha=0.9, epsilon=0.5, td=True):
        rows=[]
        for seed in SEEDS:
            np.random.seed(seed); e_td = np.nan
            if td:
                V,_ = TD_learning(episodes, alpha, 1, T, Rewards, Terminals, Walls)
                e_td = rmse(V, V_right)
            np.random.seed(seed)
            V,P = Q_learning(episodes, epsilon, alpha, 1, T, Rewards, Terminals, Walls)
            rows.append([e_td, rmse(V,V_opt[:,0]), policy_ok(P)])
        t,q,p = np.mean(rows,axis=0)
        print(f"{label}: TD {t:.3f} | Q {q:.3f} | policy {p:.1f}", flush=True)

    print("--- 3c: defaults");           test("default")
    print("--- 3d: alpha");              [test(f"alpha {a}", alpha=a) for a in (0.1,0.5,0.9)]
    print("--- 3d: epsilon");            [test(f"epsilon {e}", epsilon=e, td=False) for e in (0,0.1,0.5,0.9,1.0)]
    print("--- 3e: number of episodes"); [test(f"episodes {n}", episodes=n) for n in (100,500,1000,5000,20000,50000)]

# ===== Task 4: diagonal moves (own code) =====
import os, time, random, bisect
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

M4 = {'L':(-1,0),'R':(1,0),'U':(0,-1),'D':(0,1)}
# clockwise order: the noise goes to the two neighbouring directions (+-45 degrees)
M8 = {'U':(0,-1),'UR':(1,-1),'R':(1,0),'DR':(1,1),'D':(0,1),'DL':(-1,1),'L':(-1,0),'UL':(-1,-1)}
GRID_DIR = "."
GRIDS = ["grid1.txt","grid2.txt","grid3.txt"]

def load(path, moves, reward=None):
    L = [l.split('#')[0].split() for l in open(path)]
    L = [l for l in L if l]
    W,H = int(L[0][0]), int(L[0][1]); noise = float(L[1][0])
    r = float(L[2][0]) if reward is None else reward
    N = W*H; names = list(moves); NA = len(names)
    R = np.full(N, r); term = np.zeros(N,bool); wall = np.zeros(N,bool)
    for l in L[3:]:
        s = int(l[2])*W+int(l[1])
        if l[0]=='T': term[s]=True; R[s]=float(l[3])
        else: wall[s]=True
    side = ({'L':'UD','R':'UD','U':'LR','D':'LR'} if NA==4 else
            {n:(names[(i-1)%8],names[(i+1)%8]) for i,n in enumerate(names)})
    T = np.zeros((N,N,NA))
    for s in range(N):
        x,y = s%W, s//W
        for a,n in enumerate(names):
            for d,p in [(n,1-noise)]+[(k,noise/2) for k in side[n]]:
                dx,dy = moves[d]; i,j = x+dx, y+dy
                s1 = j*W+i if 0<=i<W and 0<=j<H and not wall[j*W+i] else s
                T[s,s1,a] += p
    return dict(W=W,H=H,N=N,NA=NA,T=T,R=R,term=term,wall=wall,names=names)

def free(m): return np.where(~m['term'] & ~m['wall'])[0]
def qvals(m,V,s,g=1.0): return m['R'][s] + g*(V @ m['T'][s])

def ex_value_iteration(m, tol=1e-10, maxit=5000):
    V = np.where(m['term'], m['R'], 0.0); P = np.zeros(m['N'],int)
    for it in range(1,maxit+1):
        old = V.copy()
        for s in free(m):
            q = qvals(m,V,s); V[s]=q.max(); P[s]=q.argmax()
        if np.abs(V-old).sum()<tol: break
    return V,P,it

def evaluate(m,P,V=None,tol=1e-10,maxit=5000):
    V = np.where(m['term'], m['R'], 0.0) if V is None else V.copy()
    for it in range(1,maxit+1):
        old = V.copy()
        for s in free(m): V[s] = m['R'][s] + V @ m['T'][s,:,P[s]]
        if np.abs(V-old).sum()<tol: break
    return V,it

def ex_policy_iteration(m):
    P = np.full(m['N'],1); V = None; sweeps = 0
    for rounds in range(1,101):
        V,k = evaluate(m,P,V); sweeps += k; stable = True
        for s in free(m):
            q = qvals(m,V,s); a = q.argmax()
            if q[a] > q[P[s]] + 1e-9: P[s]=a; stable=False
        if stable: break
    return V,P,rounds,sweeps

def alpha_at(kind, a0, e, n):
    if kind=="const": return a0
    if kind=="decay": return a0*0.9999**e
    return 10.0/(9.0+n)          # "visits": 1/n-type schedule

def td(m,P,episodes,alpha=0.9,kind="decay",seed=0,max_steps=1000):
    rng = random.Random(seed); S = free(m).tolist()
    cdf = [np.cumsum(m['T'][s,:,P[s]]).tolist() for s in range(m['N'])]
    V = np.where(m['term'], m['R'], 0.0).tolist(); R = m['R'].tolist()
    term = m['term'].tolist(); n = [0]*m['N']; last = m['N']-1
    for e in range(episodes):
        s = rng.choice(S); k = 0
        al = alpha_at(kind,alpha,e,1)
        while not term[s] and k<max_steps:
            s1 = min(bisect.bisect_right(cdf[s], rng.random()), last)
            n[s]+=1
            if kind=="visits": al = 10.0/(9.0+n[s])
            V[s] += al*(R[s]+V[s1]-V[s]); s=s1; k+=1
    return np.array(V)

def q_learning(m,episodes,alpha=0.9,epsilon=0.5,kind="decay",eps_decay=0.9999,seed=0,max_steps=1000):
    rng = random.Random(seed); S = free(m).tolist(); NA = m['NA']; last = m['N']-1
    cdf = [[np.cumsum(m['T'][s,:,a]).tolist() for a in range(NA)] for s in range(m['N'])]
    R = m['R'].tolist(); term = m['term'].tolist()
    Q = [[R[s] if term[s] else 0.0]*NA for s in range(m['N'])]
    n = [[0]*NA for _ in range(m['N'])]; eps = epsilon
    for e in range(episodes):
        s = rng.choice(S); k = 0
        al = alpha_at(kind,alpha,e,1)
        while not term[s] and k<max_steps:
            q = Q[s]
            a = rng.randrange(NA) if rng.random()<eps else q.index(max(q))
            s1 = min(bisect.bisect_right(cdf[s][a], rng.random()), last)
            n[s][a]+=1
            if kind=="visits": al = 10.0/(9.0+n[s][a])
            q[a] += al*(R[s]+max(Q[s1])-q[a]); s=s1; k+=1
        eps *= eps_decay
    Q = np.array(Q)
    V = np.where(m['term'], m['R'], np.where(m['wall'],0.0,Q.max(1)))
    return V, Q.argmax(1)

def rmse(m,V,ref): f=free(m); return float(np.sqrt(np.mean((V[f]-ref[f])**2)))
def agreement(m,P,Vstar):
    f = free(m); ok=0
    for s in f:
        q = qvals(m,Vstar,s); ok += q[P[s]] >= q.max()-1e-6
    return 100*ok/len(f)

def show(m,V,P):
    g = np.array([m['names'][a] for a in P],dtype=object)
    g[m['wall']]='W'; g[m['term']]='G'
    print(np.round(V,3).reshape(m['H'],m['W'])); print(g.reshape(m['H'],m['W']))

def avg(rows): return np.round(np.mean(rows,axis=0),3), np.round(np.std(rows,axis=0),3)

def run(label, moves):
    for g in GRIDS:
        path = os.path.join(GRID_DIR,g); m = load(path,moves); print(f"\n######## {label} {g}")
        ts=[]; 
        for _ in range(3):
            t=time.perf_counter(); V,P,it = ex_value_iteration(m); t1=time.perf_counter()-t
            t=time.perf_counter(); Vp,Pp,rounds,sw = ex_policy_iteration(m); ts.append((t1,time.perf_counter()-t))
        print("VI/PI time s", np.median(ts,axis=0).round(4), "VI sweeps",it,"PI rounds",rounds,"PI eval sweeps",sw, "max diff",np.abs(V-Vp).max())
        show(m,V,P)
        for r in (-2,-0.4,-0.04,-0.001):
            mr=load(path,moves,r); Vr,Pr,_=ex_value_iteration(mr); print("reward",r); show(mr,Vr,Pr)
        right = np.full(m['N'], m['names'].index('R')); Vright,_ = evaluate(m,right)
        a = avg([[rmse(m,td(m,right,20000,seed=k),Vright), rmse(m,td(m,P,20000,seed=k),V)] for k in SEEDS])
        print("TD rmse [fixed Right vs its V^pi, optimal pi vs V*]", a)
        res=[]
        for k in SEEDS:
            t=time.perf_counter(); Vq,Pq=q_learning(m,20000,seed=k)
            res.append([rmse(m,Vq,V), agreement(m,Pq,V), time.perf_counter()-t])
        print("Q [rmse, policy%, time]", avg(res))
        t=time.perf_counter(); td(m,P,20000); print("TD time",round(time.perf_counter()-t,2))
        print("-- alpha (TD under pi*, Q)")
        for kind,al in [("const",0.1),("const",0.5),("const",0.9),("decay",0.1),("decay",0.5),("decay",0.9),("visits",None)]:
            rows=[]
            for k in SEEDS:
                Vq,Pq=q_learning(m,20000,alpha=al or 1,kind=kind,seed=k)
                rows.append([rmse(m,td(m,P,20000,al or 1,kind,k),V), rmse(m,Vq,V), agreement(m,Pq,V)])
            print(kind,al,"[td_rmse,q_rmse,q_pol]",avg(rows))
        print("-- epsilon")
        for eps,d in [(0,0.9999),(0.1,0.9999),(0.5,0.9999),(0.9,0.9999),(1,0.9999),(0.1,1.0),(0.5,1.0),(0.9,1.0)]:
            rows=[]
            for k in SEEDS:
                Vq,Pq=q_learning(m,20000,epsilon=eps,eps_decay=d,seed=k)
                rows.append([rmse(m,Vq,V), agreement(m,Pq,V)])
            print("eps",eps,"decay",d,"[rmse,pol]",avg(rows))
        print("-- episodes")
        Ns=[100,500,1000,5000,20000,50000]; curve=[]
        for N in Ns:
            rows=[]
            for k in SEEDS:
                Vq,Pq=q_learning(m,N,seed=k)
                rows.append([rmse(m,td(m,P,N,seed=k),V), rmse(m,Vq,V), agreement(m,Pq,V)])
            mean,std=avg(rows); curve.append(mean); print(N,"[td_rmse,q_rmse,q_pol]",mean,std)
        curve=np.array(curve)
        plt.figure(figsize=(5,3.2))
        plt.loglog(Ns,curve[:,0],'o-',label='TD (pi*)'); plt.loglog(Ns,curve[:,1],'s-',label='Q-learning')
        plt.xlabel('episodes'); plt.ylabel('RMSE vs V*'); plt.title(f'{g[:-4]}, {label}'); plt.legend(); plt.tight_layout()
        plt.savefig(f"episodes_{g[:-4]}_{label}.png",dpi=150); plt.close()

if __name__=="__main__":
    for g in GRIDS:
        run_task3(g)
    run("8moves", M8)
#-------------------------------------End of Habiba Khalid-------------------------------------------------------------------
