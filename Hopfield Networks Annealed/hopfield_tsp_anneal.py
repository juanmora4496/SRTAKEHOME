"""
Hopfield-Tank (1985) TSP implementation with Simulated Annealing Comparison.

This module generates random TSP instances, calculates statistical baselines,
runs both Standard and Annealed Hopfield networks, and saves all data for analysis.
"""

from __future__ import annotations

import time
import numpy as np
import matplotlib.pyplot as plt


def activation(u: np.ndarray, u0: float) -> np.ndarray:
    """Implements activation function. Maps internal state u to output V in range [0, 1]."""
    return 0.5 * (1.0 + np.tanh(u / u0))


def calculate_tour_length(cities: np.ndarray, tour_indices: list[int] | np.ndarray) -> float:
    """Computes total Euclidean distance of a complete tour."""
    N = len(cities)
    total_dist = 0.0
    for i in range(N):
        p1 = cities[tour_indices[i]]
        p2 = cities[tour_indices[(i + 1) % N]]
        total_dist += np.linalg.norm(p1 - p2)
    return float(total_dist)


def is_valid_tour(V_matrix: np.ndarray) -> tuple[bool, list[int] | None]:
    """Checks if matrix is a valid TSP tour."""
    # Round the values in the permutation matrix to the nearest integer
    V_rounded = np.round(V_matrix).astype(int)
    row_sums = np.sum(V_rounded, axis=1)
    col_sums = np.sum(V_rounded, axis=0)

    # A tour will be valid if its permutation metrics sum exactly 1 for each column and 1 for each row
    if np.all(row_sums == 1) and np.all(col_sums == 1):
        tour = []
        for j in range(V_matrix.shape[0]):
            tour.append(int(np.argmax(V_rounded[:, j])))
        return True, tour
    return False, None


def generate_random_paths(N: int, cities: np.ndarray, seed: int, num_paths: int = 10000) -> np.ndarray:
    """Generates 10,000 random tour lengths for the histogram background."""
    # stream generator
    rng = np.random.default_rng(seed)
    # initialize length array
    lengths = []

    # Pre calculate distance matrix (euclidean distance between every pair of nodes)
    dist_mat = np.zeros((N, N))
    for i in range(N):
        for j in range(N):
            dist_mat[i, j] = np.linalg.norm(cities[i] - cities[j])

    # generate random tours
    for p in range(num_paths):
        # Fast permutation of indices
        tour = rng.permutation(N)
        # Calculate length of each tour using the pre calculated matrix
        L = 0.0
        for i in range(N):
            # retrieve the distance between each two cities from the distance matrix
            # use module %N for the distance between the last city and initial point
            step_length = dist_mat[tour[i], tour[(i + 1) % N]]
            L += step_length
        lengths.append(L)

    return np.array(lengths)


def runNnet(cities, seed, max_cycles=10000, annealing_schedule=None):
    """
    Runs the Hopfield Network to solve TSP for the given cities.
    Includes optional Simulated Annealing logic.
    """
    N = cities.shape[0]
    
    # set up random values
    rand_stream = np.random.default_rng(seed)
    seed_noise = rand_stream.integers(0, 10**9)
    seed_updates = rand_stream.integers(0, 10**9)
    
    rng_noise = np.random.default_rng(seed_noise)
    rng_updates = np.random.default_rng(seed_updates)

    # Use annealing start temp if provided, otherwise standard 0.02
    start_u0 = 0.02
    if annealing_schedule is not None and len(annealing_schedule) > 0:
        start_u0 = annealing_schedule[0]

    params = {
        'A': 500, 
        'B': 500, 
        'C': 800,    
        'D': 200,    
        'u0': start_u0, 
        'dt': 0.0001,
        'N': N
    }
    
    # Calculate how many cycles to spend at each temperature step
    stage_length = max_cycles
    if annealing_schedule is not None:
        stage_length = max(1, max_cycles // len(annealing_schedule))

    # Calculate neutral bias u_init where V ~ 1/N
    u_init = params['u0'] * np.arctanh((2/N - 1))

    # noise calculation
    noise = (rng_noise.random((N, N)) - 0.5) * 0.2 * params['u0']
    U = np.full((N, N), u_init) + noise
    
    # Compute initial V outputs
    V = activation(U, params['u0'])
    
    # Pre-calculate Distance Matrix
    dist_matrix = np.zeros((N, N))
    for r in range(N):
        for c in range(N):
            if r != c:
                dist_matrix[r, c] = np.linalg.norm(cities[r] - cities[c])

    epsilon = 1e-5 
    stability_threshold = 50  # Check stability over 50 consecutive cycles
    stable_cycles = 0         # Counter

    for cycle in range(max_cycles):
        
        # If annealing, update the temperature (u0) based on current cycle
        if annealing_schedule is not None:
            stage_idx = min(cycle // stage_length, len(annealing_schedule) - 1)
            params['u0'] = annealing_schedule[stage_idx]

        max_change = 0.0
        
        # Random permutation for asynchronous update order
        indices = rng_updates.permutation(N * N)
        
        for idx in indices:
            x = idx // N  # pick row (City)
            i = idx % N   # pick column (Position)
            
            # Term A: row constraint (Sum of row x, excluding self)
            sum_row = np.sum(V[x, :]) - V[x, i]
            term_A = -params['A'] * sum_row
            
            # Term B: column constraint (Sum of col i, excluding self)
            sum_col = np.sum(V[:, i]) - V[x, i]
            term_B = -params['B'] * sum_col
            
            # Term C: global constraint (Total sum - N)
            term_C = -params['C'] * (np.sum(V) - N)
            
            # Term D: Weighted sum of distance between nodes neighbors
            next_p = (i + 1) % N
            prev_p = (i - 1) % N
            neighbor_sum = V[:, next_p] + V[:, prev_p]
            term_D = -params['D'] * np.dot(dist_matrix[x, :], neighbor_sum)
            
            # Update equation
            du_dt = (-U[x, i] / 1.0) + term_A + term_B + term_C + term_D
            
            # Update internal state 
            U[x, i] += du_dt * params['dt']
            
            # Store previous output state for stability comparison
            v_old = V[x, i]
            
            # Recalculate neuron output using the sigmoid activation function
            V[x, i] = activation(U[x, i], params['u0'])
            
            # Compute the magnitude of change to assess convergence
            change = abs(V[x, i] - v_old)
            if change > max_change:
                max_change = change
        
        # Check if we are at the final temperature step
        is_done_cooling = True
        if annealing_schedule is not None:
            is_done_cooling = (params['u0'] == annealing_schedule[-1])

        # stop if max_change stays below epsilon for 'stability_threshold' cycles
        if max_change < epsilon and is_done_cooling:
            stable_cycles += 1
        else:
            stable_cycles = 0  # Reset if network fluctuates
            
        if stable_cycles >= stability_threshold:
            break

    return V
def histoGeneration(annealing_schedule, N, M, seed, instance_id):
    """
    Main driver: Generates map, random stats, runs Hopfield M times (Standard & Annealed),
    plots histogram AND plots the best tours for both methods.
    """
    print(f"\n--- Processing {instance_id} (N={N}) ---")
    start_time = time.time()
    
    # Master random stream generator
    rand_stream = np.random.default_rng(seed)
    
    # pick a subseed from the master stream that will be used to generate the specific City Map
    seed_instance = rand_stream.integers(0, 10**9)
    
    # pick another different subseed to generate the 10,000 random tours
    seed_10k = rand_stream.integers(0, 10**9)
    
    # draw M additional seeds (one per Hopfield run) so each run explores a different trajectory
    run_seeds = [rand_stream.integers(0, 10**9) for _ in range(M)]
    
    # Initialize the generator dedicated solely to creating the city coordinates
    rng_inst = np.random.default_rng(seed_instance)
    
    # generate list of city coordinate pairs with 4 decimals
    cities = np.round(rng_inst.random((N, 2)), 4)

    # --- SAVE CITIES TO CSV ---
    cities_filename = f"{instance_id}_cities.csv"
    np.savetxt(cities_filename, cities, delimiter=",", header="x,y", comments="")
    print(f"Saved cities to {cities_filename}")
    
    print("Generating 10,000 random tours...")
    
    # generate 10k random tour lengths
    random_lengths = generate_random_paths(N, cities, seed_10k, num_paths=10000)

    # --- SAVE RANDOM LENGTHS TO NPY ---
    lengths_filename = f"{instance_id}_random_lengths_10000.npy"
    np.save(lengths_filename, random_lengths)
    print(f"Saved random lengths to {lengths_filename}")
    
    # Calculate mean and standard deviation of random tour lengths
    mean_len = np.mean(random_lengths)
    std_dev = np.std(random_lengths)
    
    # estimated optimal formula from Basel paper
    final_optimal = np.exp(1.798 + 0.927 * np.log(std_dev))
        
    print(f"Stats: Mean={mean_len:.2f}, Est.Optimal={final_optimal:.4f}")

    # --- STANDARD HOPFIELD ---
    print(f"\n[Standard] Running Hopfield Network {M} times...")
    start_std = time.time()
    best_std_len = float('inf')
    best_std_tour = None  # Track best standard tour
    valid_std = 0
    
    for i in range(M):
        max_cycles = 10000
        # Run Hopfield with fixed parameters (annealing_schedule=None)
        final_state = runNnet(cities, run_seeds[i], max_cycles=max_cycles, annealing_schedule=None)
        
        valid, tour = is_valid_tour(final_state)
        
        if valid:
            length = calculate_tour_length(cities, tour)
            print(f"   Run {i+1}: Valid! Length = {length:.4f}")
            if length < best_std_len:
                best_std_len = length
                best_std_tour = tour[:]  # Copy tour
            valid_std += 1
        else:
            print(f"   Run {i+1}: Invalid tour.")

    std_duration = time.time() - start_std
    print(f"[Standard] Best: {best_std_len} (Valid: {valid_std}/{M}) | Time: {std_duration:.2f}s")

    # --- ANNEALED HOPFIELD ---
    print(f"\n[Annealed] Running Hopfield Network {M} times...")
    start_ann = time.time()
    best_ann_len = float('inf')
    best_ann_tour = None  # Track best annealed tour
    valid_ann = 0
    
    for i in range(M):
        max_cycles = 10000
        # Run Hopfield WITH annealing schedule
        final_state = runNnet(cities, run_seeds[i], max_cycles=max_cycles, annealing_schedule=annealing_schedule)
        
        valid, tour = is_valid_tour(final_state)
        
        if valid:
            length = calculate_tour_length(cities, tour)
            print(f"   Run {i+1}: Valid! Length = {length:.4f}")
            if length < best_ann_len:
                best_ann_len = length
                best_ann_tour = tour[:]  # Copy tour
            valid_ann += 1
        else:
            print(f"   Run {i+1}: Invalid tour.")

    ann_duration = time.time() - start_ann
    print(f"[Annealed] Best: {best_ann_len} (Valid: {valid_ann}/{M}) | Time: {ann_duration:.2f}s")

    # --- HISTOGRAM PLOT ---
    plt.figure(figsize=(10, 6))
    plt.hist(random_lengths, bins=50, color='skyblue', edgecolor='black', alpha=0.6, label='Random Tours')
  
    plt.axvline(mean_len, color='blue', linestyle='--', linewidth=2, label=f'Mean ({mean_len:.2f})')
    plt.axvline(final_optimal, color='red', linestyle='-', linewidth=3, label=f'Est. Optimal ({final_optimal:.2f})')

    if best_std_len != float('inf'):
        plt.axvline(best_std_len, color='green', linestyle='-', linewidth=3, label=f'Standard Best ({best_std_len:.2f})')
    
    if best_ann_len != float('inf'):
        plt.axvline(best_ann_len, color='lime', linestyle='--', linewidth=3, label=f'Annealed Best ({best_ann_len:.2f})')

    plt.title(f"TSP Distribution (N={N}) - {instance_id}")
    plt.xlabel("Tour Length")
    plt.ylabel("Frequency")
    plt.legend()
    plt.grid(alpha=0.3)
    
    filename = f"Hop_Vs_HopAnneal_{N}_{instance_id}.png"
    plt.savefig(filename)
    print(f"Saved histogram plot to {filename}")
    plt.close() 
    
    # --- PLOT BEST STANDARD TOUR ---
    if best_std_tour is not None:
        tour_idx = np.array(best_std_tour + [best_std_tour[0]], dtype=int)
        tour_coords = cities[tour_idx]

        plt.figure(figsize=(7, 7))
        plt.plot(tour_coords[:, 0], tour_coords[:, 1], marker='o', linewidth=2, color='green', label='Standard Path')
        
        # Start marker
        start_city = cities[best_std_tour[0]]
        plt.plot(start_city[0], start_city[1], marker='*', color='green', markersize=15, label='Start')

        plt.title(f"Best Standard Tour (N={N}) - {instance_id}\nLength = {best_std_len:.4f}")
        plt.xlabel("x")
        plt.ylabel("y")
        plt.legend()
        plt.grid(alpha=0.3)

        tour_filename = f"tour_std_{N}_{instance_id}.png"
        plt.savefig(tour_filename)
        print(f"Saved Best Standard Tour to {tour_filename}")
        plt.close()
    else:
        print("No valid Standard tour to plot.")

    # --- PLOT BEST ANNEALED TOUR ---
    if best_ann_tour is not None:
        tour_idx = np.array(best_ann_tour + [best_ann_tour[0]], dtype=int)
        tour_coords = cities[tour_idx]

        plt.figure(figsize=(7, 7))
        # Using a lime color to differentiate visually from the standard green
        plt.plot(tour_coords[:, 0], tour_coords[:, 1], marker='o', linewidth=2, color='lime', label='Annealed Path')
        
        # Start marker
        start_city = cities[best_ann_tour[0]]
        plt.plot(start_city[0], start_city[1], marker='*', color='green', markersize=15, label='Start')

        plt.title(f"Best Annealed Tour (N={N}) - {instance_id}\nLength = {best_ann_len:.4f}")
        plt.xlabel("x")
        plt.ylabel("y")
        plt.legend()
        plt.grid(alpha=0.3)

        tour_filename = f"tour_ann_{N}_{instance_id}.png"
        plt.savefig(tour_filename)
        print(f"Saved Best Annealed Tour to {tour_filename}")
        plt.close()
    else:
        print("No valid Annealed tour to plot.")

    print(f"Time elapsed: {time.time() - start_time:.2f}s")