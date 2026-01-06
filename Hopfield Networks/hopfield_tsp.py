"""
Hopfield-Tank (1985) TSP implementation helpers for a symbolic reasoning final exam.

This module contains ONLY function definitions (no top-level execution) to support
reproducible experiments and easy grading.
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


def runNnet(cities: np.ndarray, seed: int, max_cycles: int = 10000) -> np.ndarray:
    """
    Runs the Hopfield Network to solve TSP for the given cities.
    Corrected to match Hopfield-Tank (1985) parameters and Homework requirements.
    """
    N = cities.shape[0]

    # set up random values
    rand_stream = np.random.default_rng(seed)
    seed_noise = rand_stream.integers(0, 10**9)
    seed_updates = rand_stream.integers(0, 10**9)

    rng_noise = np.random.default_rng(seed_noise)
    rng_updates = np.random.default_rng(seed_updates)

    params = {
        'A': 500.0,
        'B': 500.0,
        'C': 800.0,
        'D': 200.0,
        'u0': 0.02,
        'dt': 0.0001,
        'N': N
    }

    # Calculate neutral bias u_init where V ~ 1/N
    u_init = params['u0'] * np.arctanh((2.0 / N - 1.0))

    # Noise Calculation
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

        # stop if max_change stays below epsilon for 'stability_threshold' cycles
        if max_change < epsilon:
            stable_cycles += 1
        else:
            stable_cycles = 0  # Reset if network fluctuates

        if stable_cycles >= stability_threshold:
            break

    return V
def histoGeneration(N, M, seed, instance_id):
    """
    Main driver: Generates map, random stats, runs Hopfield M times,
    plots histogram AND plots the best Hopfield tour (if found).
    """
    print(f"\n--- Processing {instance_id} (N={N}) ---")
    start_time = time.time()
    
    # Master random stream generator
    rand_stream = np.random.default_rng(seed)
    seed_instance = rand_stream.integers(0, 10**9)
    seed_10k = rand_stream.integers(0, 10**9)
    
    rng_inst = np.random.default_rng(seed_instance)
    cities = np.round(rng_inst.random((N, 2)), 4)

    # save cities to csv
    cities_filename = f"{instance_id}_cities.csv"
    np.savetxt(cities_filename, cities, delimiter=",", header="x,y", comments="")
    print(f"Saved cities to {cities_filename}")
    
    print("Generating 10,000 random tours...")
    random_lengths = generate_random_paths(N, cities, seed_10k, num_paths=10000)

 
    lengths_filename = f"{instance_id}_random_lengths_10000.npy"
    np.save(lengths_filename, random_lengths)
    print(f"Saved random lengths to {lengths_filename}")
    
    mean_len = np.mean(random_lengths)
    std_dev = np.std(random_lengths)
    
    # Optimal Length Approximation
    final_optimal = np.exp(1.798 + 0.927 * np.log(std_dev))
    
    print(f"Stats: Mean={mean_len:.2f}, Est.Optimal={final_optimal:.4f}")

    # --- RUN HOPFIELD M TIMES ---
    print(f"Running Hopfield Network {M} times...")
    best_hopfield_len = float('inf')
    best_hopfield_tour = None  
    successful_runs = 0
    
    for i in range(M):
        run_seed = rand_stream.integers(0, 10**9)
        max_cycles = 10000 

        final_state = runNnet(cities, run_seed, max_cycles)
        valid, tour = is_valid_tour(final_state)
        
        if valid:
            length = calculate_tour_length(cities, tour)
            print(f"   Run {i+1}: Valid! Length = {length:.4f}")
            successful_runs += 1

            if length < best_hopfield_len:
                best_hopfield_len = length
                best_hopfield_tour = tour[:]  
        else:
            print(f"   Run {i+1}: Invalid tour.")
    
    print(f"Hopfield finished. Valid Runs: {successful_runs}/{M}. Best Length: {best_hopfield_len}")


    plt.figure(figsize=(10, 6))
    plt.hist(random_lengths, bins=50, color='skyblue', edgecolor='black', alpha=0.6, label='Random Tours')
    
    plt.axvline(mean_len, color='blue', linestyle='--', linewidth=2, label=f'Mean ({mean_len:.2f})')
    plt.axvline(final_optimal, color='red', linestyle='-', linewidth=3, label=f'Est. Optimal ({final_optimal:.2f})')
    
    if best_hopfield_tour is not None:
        plt.axvline(best_hopfield_len, color='green', linestyle='-', linewidth=3,
                    label=f'Hopfield Best ({best_hopfield_len:.2f})')
    else:
        plt.title(f"{instance_id}: Hopfield FAILED to find valid tour", color='red')

    plt.title(f"TSP Distribution (N={N}) - {instance_id}")
    plt.xlabel("Tour Length")
    plt.ylabel("Frequency")
    plt.legend()
    plt.grid(alpha=0.3)
    
    hist_filename = f"hist_{N}_{instance_id}.png"
    plt.savefig(hist_filename)
    print(f"Saved plot to {hist_filename}")
    plt.close()


    if best_hopfield_tour is not None:
        # Close the cycle by repeating the first city at the end
        tour_idx = np.array(best_hopfield_tour + [best_hopfield_tour[0]], dtype=int)
        tour_coords = cities[tour_idx]

        plt.figure(figsize=(7, 7))
        plt.plot(tour_coords[:, 0], tour_coords[:, 1], marker='o', linewidth=2, label='Path')
        
        # Mark the start city (first in the list) with a Green Star
        start_city = cities[best_hopfield_tour[0]]
        plt.plot(start_city[0], start_city[1], marker='*', color='green', markersize=15, label='Start')

        plt.title(f"Best Hopfield Tour (N={N}) - {instance_id}\nLength = {best_hopfield_len:.4f}")
        plt.xlabel("x")
        plt.ylabel("y")
        plt.legend()
        plt.grid(alpha=0.3)

        tour_filename = f"tour_{N}_{instance_id}.png"
        plt.savefig(tour_filename)
        print(f"Saved best tour plot to {tour_filename}")
        plt.close()
    else:
        print("No valid Hopfield tour to plot.")

    print(f"Time elapsed: {time.time() - start_time:.2f}s")