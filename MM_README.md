# Project10
Note: See Project08 and 09 READMEs for descriptions of HMM setup, Viterbi, and Forward-Backward algorithm classes and functions

Here we expand upon our Forward-Backward algorithm by implementing Baum-Welch, a special case of the Expectation Maximization algorithm. 

Baum-Welch is an unsupervised learning algorithm that estimates model parameters without labeled data. 

### Core concepts:
* Maximum likelihood to increase the observation probability
* Iteration to improve estimates
* Convergence when probability stops changing

### Key feature: 
* Baum Welch guarantees that likelihood will never decrease. 


#### Dependencies
python 3.12
#### Imports
numpy



### Steps:
0. initialize random guess, weighted or unweighted
1. E-step: Use Forward, Backward, and Forward-Backward algorithms to get the expected state and transition
2. Replace emission counts
3. Replace transition counts
4. Sum everything to give expected count for each set of probabilities
5. M-Step: Normalize expected counts by row totals to update the model
6. Convergence: the updated model increases the likelihoods, repeat until probability stops changing

The E step uses the current model parameters. The M-step calculates new parameters. 
Once M-step finished, the current parameters are replaced with the new parameters 
and the next iteration begins until reaching convergence. 

### Formulas:


### Functions:
- init_baum_welch(self)
- def e_step(self, sequences)
- def m_step(self, initial_counts, transition_counts, emission_counts, sequences)
- def baum_welch(self, sequences, iterations=500, tolerance=1e-6)


### Pseudocode
```
class BaumWelchMixin

    init_baum_welch
        Convert FB dicts to numpy arrays
        
    e-step
        initialize arrays to hold initial, transition, and emission counts
        initialize total probability to 0
        FOR each sequence
            call forward backward algorithm
            access everything returned by fb algorithm (alpha, beta, gamma tables and the log probabilities
            add probabilities into total probability
        
            # initial counts
            FOR each state
                add gamma prob at index 0 into initial count
        
                # emission counts
                FOR each index in the range of the length of the sequence
                    Access the emission count for the current state and observation from its column in the array at index i of seq
                    Add posterior state probability from gamma table
                        <logic: gamma_table is indexed by sequence position first, then state name >
        
            # transition counts
            FOR each index in the range of the length of the sequence, without going out of bounds
                FOR the current state
                    FOR the next state
                        get the variables for xi calculation
                        - alpha: forward probability for index i of current state
                        - beta: backward probability for index i+1 for next state
                        - log_emit: emission prob in log for next states emission in sequence
                        - log_trans: transition prob for current-->next
                        calculate xi(i,j) = exp(alpha_t(i) + log(alpha_ij) + log(b_j)(O_(t+1)) + beta_(t+1)(j) - log(P(O)))
                        Put into transition counts at current, next state
        
        return initial_counts, transition_counts, emission_counts, total_log_p
        
    m_step
        Add pseudocounts
        Normalize new transition and emission probs by row using axis=1 for 2D arrays
    
        # Update the model for each new probability
        (initial)
        FOR each state:
            initial probability = new initial probability at that state
    
        (emission)
        FOR each state:
            FOR each symbol:
                emission probability at that state for that symbol = the new emission probability at same indices
    
        (transition)
        FOR current state:
            FOR next state:
                transition probability for current-->next = the new transition probability for current-->next
    
        Update the log probability dictionaries by calling to_log_space()
        return init_new_probs, trans_new_probs, emit_new_probs
        
        
    baum_welch
        Initialize the previous likelihood as none (nothing before start)
        FOR our iterations
            unpack e-step
            unpack m-step
    
            IF previous log likelihood is not None
                check convergence using absolute value
                IF convergence happens before tolerance
                    be done
            put current likelihood into previous likelihood for next iteration to compare
    
        return current likelihood and all 3 new probabilities


```

### Outputs:


### Design Decisions:


### Successes


### Struggles


### Personal Reflections
#### Group Leader:

#### Other Member: Trivedi


#### Other Member: Mara


### AI Usage: