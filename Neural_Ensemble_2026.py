
import numpy as np
import matplotlib.pyplot as plt
from enum import Enum, auto
from dataclasses import dataclass, field
from typing import List, Dict, Optional, Tuple, Callable, Any, Union
from scipy import signal, integrate, sparse
from scipy.sparse import lil_matrix, csr_matrix, dok_matrix
import networkx as nx
from scipy.integrate import solve_ivp
from scipy.sparse.linalg import eigsh
import warnings
import logging
import sys
from abc import ABC, abstractmethod

warnings.filterwarnings('ignore')

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler("neural_simulation.log"),
        logging.StreamHandler(sys.stdout)
    ]
)

# ==========================================
# I. ENHANCED MATHEMATICAL FORMALISM
# ==========================================

# ==========================================
# I. ENHANCED MATHEMATICAL FORMALISM
# ==========================================

@dataclass
class PhysConstants:
    """Comprehensive Physiological Constants from HH model and beyond"""

    # Hodgkin-Huxley Parameters (from section 2.1)
    C_M: float = 1.0           # μF/cm² (membrane capacitance)
    G_NA_MAX: float = 120.0    # mS/cm² (max Na conductance)
    G_K_MAX: float = 36.0      # mS/cm² (max K conductance)
    G_L: float = 0.3           # mS/cm² (leak conductance)
    E_NA: float = 50.0         # mV (Na reversal)
    E_K: float = -77.0         # mV (K reversal)
    E_L: float = -54.387       # mV (leak reversal)
    E_EXC: float = 0.0         # mV (Glutamate reversal)
    E_INH: float = -70.0       # mV (GABA reversal)

    # Gating variable rate constants (α and β functions, section 2.1)
    ALPHA_M_V40: float = 0.1   # 0.1*(V+40)/(1-exp(-(V+40)/10))
    BETA_M_EXP: float = 4.0    # 4*exp(-(V+65)/18)
    ALPHA_H_EXP: float = 0.07  # 0.07*exp(-(V+65)/20)
    BETA_H_SIG: float = 1.0    # 1/(1+exp(-(V+35)/10))
    ALPHA_N_V55: float = 0.01  # 0.01*(V+55)/(1-exp(-(V+55)/10))
    BETA_N_EXP: float = 0.125  # 0.125*exp(-(V+65)/80)

    # Cable Theory Parameters (section 2.2)
    R_M: float = 10000.0       # Ω·cm² (membrane resistance)
    R_I: float = 200.0         # Ω·cm (axial resistivity)
    LAMBDA: float = 1.5        # mm (space constant)
    TAU_M: float = 10.0        # ms (membrane time constant)

    # Myelination factors (section 2.2)
    MYELINATED_VEL_FACTOR: float = 100.0  # m/s per μm diameter
    UNMYELINATED_VEL_FACTOR: float = 1.0   # m/s per sqrt(μm) diameter

    # Synaptic Dynamics (section 2.3)
    D_DIFF: float = 0.76       # μm²/ms (neurotransmitter diffusion coefficient)
    K_DEG: float = 0.1         # /ms (enzymatic degradation rate)
    K_UPTAKE: float = 0.05     # /ms (reuptake rate)
    SYNAPTIC_CLEFT_WIDTH: float = 0.02  # μm

    # Neurotransmitter binding kinetics (section 2.3)
    K_1_GLU: float = 5.0       # /mM·ms (AMPA binding rate 1)
    K_2_GLU: float = 2.5       # /mM·ms (AMPA binding rate 2)
    BETA_AMPA: float = 0.5     # /ms (AMPA opening rate)
    ALPHA_AMPA: float = 0.2    # /ms (AMPA closing/desensitization rate)

    # Metabolic Parameters (section 2.4)
    ATP_PER_SPIKE: float = 1.0e7  # molecules ATP per spike
    GLUCOSE_ATP_RATIO: float = 30.0  # ATP molecules per glucose
    LACTATE_TRANSPORT_MAX: float = 0.1  # mM/ms
    LACTATE_KM: float = 1.0    # mM (Michaelis constant)

    # Network Topology (section 3)
    SMALL_WORLD_K: int = 12    # Average degree (Watts-Strogatz)
    SMALL_WORLD_P: float = 0.15  # Rewiring probability
    RICH_CLUB_THRESHOLD: float = 0.8  # Degree percentile for rich club

    # Plasticity Parameters (section 6.1)
    STDP_A_PLUS: float = 0.005
    STDP_A_MINUS: float = 0.00525
    STDP_TAU_PLUS: float = 20.0  # ms
    STDP_TAU_MINUS: float = 20.0  # ms
    BCM_THETA_TAU: float = 1000.0  # ms for sliding threshold

    # Wilson-Cowan E-I Balance (section 5.2)
    W_EE: float = 1.2          # Excitatory to excitatory
    W_EI: float = 2.0          # Inhibitory to excitatory
    W_IE: float = 0.8          # Excitatory to inhibitory
    W_II: float = 0.2          # Inhibitory to inhibitory
    TAU_E: float = 10.0        # ms (excitatory population time constant)
    TAU_I: float = 5.0         # ms (inhibitory population time constant)

    # Free Energy Principle (section 5.1)
    VARIATIONAL_TEMP: float = 1.0  # Temperature for free energy
    PREDICTION_ERROR_GAIN: float = 0.1

    # Glymphatic System (section 7.2)
    GLYMPHATIC_K: float = 1e-3  # Permeability (μm²)
    GLYMPHATIC_MU: float = 0.001  # Pa·s (viscosity)
    SLEEP_FLOW_BOOST: float = 2.0  # Flow increase during sleep

    # Dopamine RPE (section 8.1)
    DISCOUNT_FACTOR: float = 0.95
    RPE_LEARNING_RATE: float = 0.01

    # Simulation
    DT: float = 0.01           # ms (integration time step)

    # Oscillation Frequencies
    THETA_FREQ: float = 6.0    # Hz
    GAMMA_FREQ: float = 40.0   # Hz
    METABOLIC_BASELINE: float = 0.01

    def validate(self) -> None:
        """Validate that all constants are physically reasonable"""
        if self.C_M <= 0:
            raise ValueError("Membrane capacitance must be positive")
        if self.DT <= 0:
            raise ValueError("Time step must be positive")
        # Add more validations as needed

class Neurotransmitter(Enum):
    GLUTAMATE = auto()    # Excitatory (major fast)
    GABA = auto()         # Inhibitory (major fast)
    DOPAMINE = auto()     # Modulatory (reward)
    ACETYLCHOLINE = auto() # Modulatory (attention)
    NOREPINEPHRINE = auto() # Modulatory (arousal)
    SEROTONIN = auto()    # Modulatory (mood)

class NeuronType(Enum):
    # Pyramidal neurons (long-range, excitatory)
    PYRAMIDAL_EXCITATORY = auto()      # Cortical output
    PYRAMIDAL_ASSOCIATIVE = auto()     # PFC executive function
    
    # Interneurons (local, inhibitory)
    INTERNEURON_GABAergic = auto()     # Fast-spiking
    INTERNEURON_SST = auto()           # Somatostatin-positive
    INTERNEURON_PV = auto()            # Parvalbumin-positive
    
    # Specialized neurons
    PURKINJE_CEREBELLAR = auto()       # Cerebellar output (inhibitory)
    MOTONEURON_SPINAL = auto()         # Alpha motor neurons
    SENSORY_AFFERENT = auto()          # DRG sensory input
    
    # Neuromodulatory
    DOPAMINERGIC_VTA = auto()          # Reward signaling
    NORADRENERGIC_LC = auto()          # Arousal signaling
    CHOLINERGIC_BF = auto()            # Attention signaling
    
    # Hippocampal
    GRANULE_CELL = auto()              # Dentate gyrus (pattern separation)
    CA3_PYRAMIDAL = auto()             # Autoassociative memory
    CA1_PYRAMIDAL = auto()             # Memory output

class BrainRegion(Enum):
    # Neocortex (System 2, deliberate)
    PREFRONTAL_CORTEX = auto()        # Executive function
    MOTOR_CORTEX = auto()             # Movement planning
    SENSORY_CORTEX = auto()           # Primary sensory
    ASSOCIATION_CORTEX = auto()       # Multimodal integration
    VISUAL_CORTEX = auto()            # Visual processing
    
    # Allocortex (System 1, automatic)
    HIPPOCAMPUS = auto()              # Memory encoding/retrieval
    AMYGDALA = auto()                 # Emotional processing
    ENTORHINAL_CORTEX = auto()        # Gateway to hippocampus
    
    # Subcortical
    BASAL_GANGLIA = auto()            # Action selection
    THALAMUS = auto()                 # Sensory relay/gating
    HYPOTHALAMUS = auto()             # Homeostatic regulation
    
    # Hindbrain
    CEREBELLUM = auto()               # Motor coordination/error correction
    BRAINSTEM = auto()                # Autonomic functions
    SPINAL_CORD = auto()              # Reflex arcs, motor output

# ==========================================
# II. IMPLEMENTATION OF KEY EQUATIONS
# ==========================================

# ==========================================
# II. IMPLEMENTATION OF KEY EQUATIONS
# ==========================================

class NeuralComponent(ABC):
    """Abstract base class for neural simulation components"""

    def __init__(self, p: PhysConstants):
        self.p = p
        self.validate_parameters()

    @abstractmethod
    def validate_parameters(self) -> None:
        """Validate component parameters"""
        pass

    @abstractmethod
    def reset(self) -> None:
        """Reset component to initial state"""
        pass

class HodgkinHuxleySolver(NeuralComponent):
    """Solves the full Hodgkin-Huxley equations (section 2.1)"""

    def validate_parameters(self) -> None:
        """Validate HH parameters"""
        if self.p.C_M <= 0:
            raise ValueError("Membrane capacitance must be positive")
        if self.p.G_NA_MAX < 0 or self.p.G_K_MAX < 0:
            raise ValueError("Conductances must be non-negative")

    def reset(self) -> None:
        """Reset solver state"""
        pass

    @staticmethod
    def alpha_m(V: float) -> float:
        """Sodium activation rate α_m(V)"""
        try:
            numerator = 0.1 * (V + 40.0)
            denominator = 1.0 - np.exp(-(V + 40.0) / 10.0)
            return numerator / denominator if abs(denominator) > 1e-10 else 0.1
        except (ZeroDivisionError, OverflowError):
            return 0.1

    @staticmethod
    def beta_m(V: float) -> float:
        """Sodium activation rate β_m(V)"""
        try:
            return 4.0 * np.exp(-(V + 65.0) / 18.0)
        except OverflowError:
            return 0.0

    @staticmethod
    def alpha_h(V: float) -> float:
        """Sodium inactivation rate α_h(V)"""
        try:
            return 0.07 * np.exp(-(V + 65.0) / 20.0)
        except OverflowError:
            return 0.0

    @staticmethod
    def beta_h(V: float) -> float:
        """Sodium inactivation rate β_h(V)"""
        try:
            return 1.0 / (1.0 + np.exp(-(V + 35.0) / 10.0))
        except OverflowError:
            return 1.0

    @staticmethod
    def alpha_n(V: float) -> float:
        """Potassium activation rate α_n(V)"""
        try:
            numerator = 0.01 * (V + 55.0)
            denominator = 1.0 - np.exp(-(V + 55.0) / 10.0)
            return numerator / denominator if abs(denominator) > 1e-10 else 0.01
        except (ZeroDivisionError, OverflowError):
            return 0.01

    @staticmethod
    def beta_n(V: float) -> float:
        """Potassium activation rate β_n(V)"""
        try:
            return 0.125 * np.exp(-(V + 65.0) / 80.0)
        except OverflowError:
            return 0.0

    @staticmethod
    def steady_state_gating(V: float, p: PhysConstants) -> Tuple[float, float, float]:
        """Calculate steady-state gating variables"""
        m_inf = HodgkinHuxleySolver.alpha_m(V) / (HodgkinHuxleySolver.alpha_m(V) + HodgkinHuxleySolver.beta_m(V))
        h_inf = HodgkinHuxleySolver.alpha_h(V) / (HodgkinHuxleySolver.alpha_h(V) + HodgkinHuxleySolver.beta_h(V))
        n_inf = HodgkinHuxleySolver.alpha_n(V) / (HodgkinHuxleySolver.alpha_n(V) + HodgkinHuxleySolver.beta_n(V))
        return m_inf, h_inf, n_inf

    @staticmethod
    def time_constants(V: float, p: PhysConstants) -> Tuple[float, float, float]:
        """Calculate time constants for gating variables"""
        tau_m = 1.0 / (HodgkinHuxleySolver.alpha_m(V) + HodgkinHuxleySolver.beta_m(V))
        tau_h = 1.0 / (HodgkinHuxleySolver.alpha_h(V) + HodgkinHuxleySolver.beta_h(V))
        tau_n = 1.0 / (HodgkinHuxleySolver.alpha_n(V) + HodgkinHuxleySolver.beta_n(V))
        return tau_m, tau_h, tau_n

    @staticmethod
    def dVdt(V: float, m: float, h: float, n: float, I_ext: float, p: PhysConstants) -> float:
        """Compute dV/dt from HH equation (section 2.1)"""
        I_Na = p.G_NA_MAX * (m**3) * h * (V - p.E_NA)
        I_K = p.G_K_MAX * (n**4) * (V - p.E_K)
        I_L = p.G_L * (V - p.E_L)
        return (I_ext - I_Na - I_K - I_L) / p.C_M

    @staticmethod
    def integrate_step(V: float, m: float, h: float, n: float, I_ext: float, dt: float, p: PhysConstants) -> Tuple[float, float, float, float]:
        """Euler integration step for HH equations"""
        # Update gating variables
        m_inf, h_inf, n_inf = HodgkinHuxleySolver.steady_state_gating(V, p)
        tau_m, tau_h, tau_n = HodgkinHuxleySolver.time_constants(V, p)

        m += (m_inf - m) * dt / tau_m
        h += (h_inf - h) * dt / tau_h
        n += (n_inf - n) * dt / tau_n

        # Update voltage
        V += HodgkinHuxleySolver.dVdt(V, m, h, n, I_ext, p) * dt

        return V, m, h, n

class CableEquationSolver:
    """Solves cable equation for signal propagation (section 2.2)"""
    
    @staticmethod
    def space_constant(r_m: float, r_i: float, radius: float) -> float:
        """Calculate space constant λ = sqrt(r_m * radius / (2 * r_i))"""
        # λ = sqrt(R_m * r / (2 * R_i))
        return np.sqrt(r_m * radius / (2.0 * r_i))
    
    @staticmethod
    def time_constant(r_m: float, c_m: float) -> float:
        """Calculate time constant τ = R_m * C_m"""
        return r_m * c_m
    
    @staticmethod
    def propagation_velocity(diameter: float, myelinated: bool, p: PhysConstants) -> float:
        """Calculate propagation velocity (section 2.2)"""
        if myelinated:
            # θ ∝ D for myelinated
            return p.MYELINATED_VEL_FACTOR * diameter  # m/s
        else:
            # θ ∝ √D for unmyelinated
            return p.UNMYELINATED_VEL_FACTOR * np.sqrt(diameter)  # m/s
    
    @staticmethod
    def cable_equation(V: np.ndarray, dx: float, dt: float, lambda_val: float, tau_m: float):
        """Solve cable equation ∂²V/∂x² = τ∂V/∂t + V (finite difference)"""
        n = len(V)
        d2V_dx2 = np.zeros(n)
        
        # Second derivative (central difference)
        for i in range(1, n-1):
            d2V_dx2[i] = (V[i+1] - 2*V[i] + V[i-1]) / (dx**2)
        
        # Cable equation: λ² ∂²V/∂x² = τ ∂V/∂t + V
        # Rearranged: ∂V/∂t = (λ²/τ) ∂²V/∂x² - V/τ
        dV_dt = (lambda_val**2 / tau_m) * d2V_dx2 - V / tau_m
        
        return dV_dt

class SynapticDynamics:
    """Models neurotransmitter diffusion and receptor kinetics (section 2.3)"""
    
    @staticmethod
    def neurotransmitter_diffusion(C: np.ndarray, dx: float, dt: float, 
                                   D: float, k_deg: float, k_uptake: float):
        """Solve reaction-diffusion equation for neurotransmitter"""
        n = len(C)
        dC_dt = np.zeros(n)
        
        # Diffusion term (central difference)
        for i in range(1, n-1):
            d2C_dx2 = (C[i+1] - 2*C[i] + C[i-1]) / (dx**2)
            dC_dt[i] = D * d2C_dx2
        
        # Reaction terms (degradation and uptake)
        dC_dt -= k_deg * C
        dC_dt -= k_uptake * C
        
        return dC_dt
    
    @staticmethod
    def ampa_receptor_kinetics(C_glu: float, dt: float, p: PhysConstants):
        """AMPA receptor state transitions (section 2.3)"""
        # Simplified 3-state model: C0 <-> C1 <-> C2 -> O -> D
        # Returns open probability
        
        # Binding rates proportional to glutamate concentration
        k1 = p.K_1_GLU * C_glu
        k2 = p.K_2_GLU * C_glu
        
        # Steady-state approximation for fast binding
        # P_open ≈ (k1*k2*β) / (complicated polynomial...)
        # Simplified: sigmoid function of glutamate concentration
        Kd = 1.0  # mM, dissociation constant
        n_hill = 2.0  # Hill coefficient
        
        P_open = C_glu**n_hill / (Kd**n_hill + C_glu**n_hill)
        
        return P_open
    
    @staticmethod
    def synaptic_current(V_post: float, P_open: float, g_max: float, E_rev: float):
        """Synaptic current I_syn = g_syn(t) * (V - E_rev)"""
        g_syn = g_max * P_open
        return g_syn * (V_post - E_rev)

class AstrocyteMetabolism:
    """Models astrocyte-neuron metabolic coupling (section 2.4)"""
    
    @staticmethod
    def lactate_flux(L_astro: float, L_neur: float, p: PhysConstants):
        """Lactate transport via MCT transporters (equation 11)"""
        # J_Lac = T_max * ([L]astro - [L]neur) / (K_m + |Δ[L]|)
        delta_L = L_astro - L_neur
        return p.LACTATE_TRANSPORT_MAX * delta_L / (p.LACTATE_KM + abs(delta_L))
    
    @staticmethod
    def atp_production(lactate: float, firing_rate: float, p: PhysConstants):
        """ATP dynamics from lactate and consumption"""
        # dATP/dt = V_TCA(lactate) - k_consume * firing_rate * ATP
        # Simplified linear model
        V_TCA = 0.1 * lactate  # ATP production rate
        k_consume = 0.01 * firing_rate  # Consumption rate
        
        # In practice, we'd solve differential equation
        # For steady-state approximation:
        if k_consume > 0:
            ATP_ss = V_TCA / k_consume
        else:
            ATP_ss = 100.0  # Max ATP
            
        return min(ATP_ss, 100.0)  # Cap at 100%

class SmallWorldNetwork:
    """Generates and analyzes small-world networks (section 3)"""
    
    @staticmethod
    def create_watts_strogatz(N: int, k: int, p: float):
        """Create Watts-Strogatz small-world network"""
        # Ensure k is less than N
        k = min(k, N - 1)
        G = nx.watts_strogatz_graph(N, k, p)
        return nx.to_numpy_array(G)
    
    @staticmethod
    def clustering_coefficient(A: np.ndarray):
        """Calculate clustering coefficient C"""
        n = A.shape[0]
        triangles = 0
        triples = 0
        
        for i in range(n):
            neighbors = np.where(A[i] > 0)[0]
            k = len(neighbors)
            
            if k < 2:
                continue
                
            # Count triangles
            for j in range(k):
                for l in range(j+1, k):
                    if A[neighbors[j], neighbors[l]] > 0:
                        triangles += 1
            
            triples += k * (k - 1) / 2
        
        return triangles / triples if triples > 0 else 0
    
    @staticmethod
    def characteristic_path_length(A: np.ndarray):
        """Calculate characteristic path length L"""
        n = A.shape[0]
        # Convert to graph
        G = nx.from_numpy_array(A)
        
        # Calculate average shortest path length
        try:
            L = nx.average_shortest_path_length(G)
        except:
            # Graph might be disconnected
            L = float('inf')
            
        return L
    
    @staticmethod
    def small_world_index(A: np.ndarray, n_random=10):
        """Calculate small-world index σ = γ/λ (equation in section 3.1)"""
        C = SmallWorldNetwork.clustering_coefficient(A)
        L = SmallWorldNetwork.characteristic_path_length(A)
        
        # Generate random graphs for comparison
        n = A.shape[0]
        k = int(np.mean(np.sum(A > 0, axis=1)))
        # Ensure k is valid for watts_strogatz
        k = min(k, n - 1)
        
        C_rand_sum = 0
        L_rand_sum = 0
        
        for _ in range(n_random):
            A_rand = SmallWorldNetwork.create_watts_strogatz(n, k, 1.0)  # p=1 -> random
            C_rand_sum += SmallWorldNetwork.clustering_coefficient(A_rand)
            L_rand_sum += SmallWorldNetwork.characteristic_path_length(A_rand)
        
        C_rand = C_rand_sum / n_random
        L_rand = L_rand_sum / n_random
        
        gamma = C / C_rand if C_rand > 0 else 0
        lambda_val = L / L_rand if L_rand > 0 else 0
        
        sigma = gamma / lambda_val if lambda_val > 0 else 0
        
        return sigma, gamma, lambda_val
    
    @staticmethod
    def rich_club_coefficient(A: np.ndarray, k_threshold: float):
        """Calculate rich-club coefficient Φ(k) (equation in section 3.2)"""
        n = A.shape[0]
        degrees = np.sum(A > 0, axis=1)
        
        # Find nodes with degree > k_threshold
        high_degree_nodes = np.where(degrees > k_threshold)[0]
        n_high = len(high_degree_nodes)
        
        if n_high < 2:
            return 0.0
        
        # Count edges between high-degree nodes
        edges_high = 0
        for i in range(n_high):
            for j in range(i+1, n_high):
                if A[high_degree_nodes[i], high_degree_nodes[j]] > 0:
                    edges_high += 1
        
        # Maximum possible edges between these nodes
        max_edges = n_high * (n_high - 1) / 2
        
        return edges_high / max_edges if max_edges > 0 else 0
    
    @staticmethod
    def eigenvector_centrality(A: np.ndarray, iterations=250, tolerance=1e-6):
        """Calculate eigenvector centrality (equation in section 3.2)"""
        n = A.shape[0]
        x = np.ones(n) / np.sqrt(n)
        
        for _ in range(iterations):
            x_new = A @ x
            x_new_norm = np.linalg.norm(x_new)
            
            if x_new_norm == 0:
                break
                
            x_new = x_new / x_new_norm
            
            if np.linalg.norm(x_new - x) < tolerance:
                break
                
            x = x_new
        
        return x

class FreeEnergyMinimization:
    """Implements Free Energy Principle for predictive coding (section 5.1)"""
    
    @staticmethod
    def variational_free_energy(q_params: Dict, p_params: Dict, 
                                sensory_input: np.ndarray, p: PhysConstants):
        """Calculate variational free energy F (section 5.1)"""
        # F = D_KL(q(ϑ)||p(ϑ)) - E_q[ln p(s|ϑ)]
        
        # KL divergence term (complexity)
        # Assume Gaussian distributions for simplicity
        q_mean = q_params.get('mean', 0)
        q_var = q_params.get('var', 1)
        p_mean = p_params.get('mean', 0)
        p_var = p_params.get('var', 1)
        
        # KL between two Gaussians
        kl_div = 0.5 * (np.log(p_var/q_var) + (q_var + (q_mean - p_mean)**2)/p_var - 1)
        
        # Accuracy term (negative log-likelihood)
        # Assume Gaussian likelihood
        pred_mean = q_mean  # Prediction from internal model
        pred_var = q_params.get('pred_var', 1)
        
        accuracy = 0
        for s in sensory_input:
            # -log p(s|ϑ) = 0.5*log(2πσ²) + (s-μ)²/(2σ²)
            accuracy += 0.5 * np.log(2 * np.pi * pred_var) + (s - pred_mean)**2 / (2 * pred_var)
        
        free_energy = kl_div - accuracy
        
        return free_energy
    
    @staticmethod
    def prediction_error(sensory_input: np.ndarray, prediction: np.ndarray):
        """Calculate prediction error ε = s - g(μ)"""
        return sensory_input - prediction
    
    @staticmethod
    def belief_update(belief_mean: float, belief_var: float, 
                      prediction_error: float, learning_rate: float):
        """Update beliefs to minimize free energy (gradient descent)"""
        # Simplified belief update
        new_mean = belief_mean + learning_rate * prediction_error
        new_var = belief_var * (1 - learning_rate)  # Reduce uncertainty
        
        return new_mean, new_var

class NeuralDarwinism:
    """Implements Neural Darwinism dynamics (section 7.1)"""
    
    @staticmethod
    def replicator_dynamics(x: np.ndarray, f: np.ndarray, dt: float):
        """Replicator dynamics: ẋ_i = x_i(f_i - f̄)"""
        f_bar = np.mean(f)
        dx_dt = x * (f - f_bar)
        return x + dx_dt * dt
    
    @staticmethod
    def circuit_fitness(activity: np.ndarray, target: np.ndarray, 
                        metabolic_cost: float):
        """Fitness of neural circuit based on performance and efficiency"""
        # Performance: correlation with target
        if len(activity) > 1:
            performance = np.corrcoef(activity, target)[0, 1]
            performance = max(performance, 0)  # Only positive correlations
        else:
            performance = 0
            
        # Efficiency: inverse of metabolic cost
        efficiency = 1.0 / (metabolic_cost + 1e-6)
        
        # Combined fitness
        fitness = performance * efficiency
        
        return fitness

# ==========================================
# III. ENHANCED NEURAL AGENT CLASSES
# ==========================================

@dataclass
class IonChannel:
    """Models individual ion channel with HH kinetics"""
    channel_type: str  # 'Na', 'K', 'Ca', etc.
    g_max: float       # Maximum conductance
    V: float           # Current membrane potential
    m: float = 0.0     # Activation gate
    h: float = 1.0     # Inactivation gate (if applicable)
    tau_m: float = 1.0  # Activation time constant
    tau_h: float = 1.0  # Inactivation time constant
    
    def update_gates(self, V: float, dt: float, p: PhysConstants):
        """Update gating variables based on voltage"""
        self.V = V
        
        if self.channel_type == 'Na':
            alpha_m = HodgkinHuxleySolver.alpha_m(V)
            beta_m = HodgkinHuxleySolver.beta_m(V)
            alpha_h = HodgkinHuxleySolver.alpha_h(V)
            beta_h = HodgkinHuxleySolver.beta_h(V)
            
            m_inf = alpha_m / (alpha_m + beta_m)
            h_inf = alpha_h / (alpha_h + beta_h)
            self.tau_m = 1.0 / (alpha_m + beta_m)
            self.tau_h = 1.0 / (alpha_h + beta_h)
            
        elif self.channel_type == 'K':
            alpha_n = HodgkinHuxleySolver.alpha_n(V)
            beta_n = HodgkinHuxleySolver.beta_n(V)
            
            m_inf = alpha_n / (alpha_n + beta_n)  # Using m for n in this implementation
            h_inf = 1.0  # K channels don't have inactivation
            self.tau_m = 1.0 / (alpha_n + beta_n)
            self.tau_h = float('inf')
        
        # Update gates
        self.m += (m_inf - self.m) * dt / self.tau_m
        if self.tau_h < float('inf'):
            self.h += (h_inf - self.h) * dt / self.tau_h
    
    def current(self, V: float):
        """Compute ion channel current"""
        if self.channel_type == 'Na':
            return self.g_max * (self.m**3) * self.h * (V - 50.0)
        elif self.channel_type == 'K':
            return self.g_max * (self.m**4) * (V + 77.0)  # E_K = -77 mV
        else:
            return 0.0

@dataclass
class Synapse:
    """Models a chemical synapse with STDP"""
    pre_neuron_id: int
    post_neuron_id: int
    weight: float = 0.1  # Synaptic weight
    neurotransmitter: Neurotransmitter = Neurotransmitter.GLUTAMATE
    release_probability: float = 0.5
    vesicle_count: float = 100.0
    max_vesicles: float = 100.0
    last_pre_spike: float = -1000.0
    last_post_spike: float = -1000.0
    eligibility_trace: float = 0.0
    P_open: float = 0.0  # Receptor open probability
    
    def release_neurotransmitter(self, spike: bool, t: float, p: PhysConstants):
        """Release neurotransmitter if presynaptic spike"""
        if spike and self.vesicle_count > 0:
            if np.random.random() < self.release_probability:
                release_amount = 1.0
                self.vesicle_count -= release_amount
                self.last_pre_spike = t
                self.eligibility_trace = 1.0
                return release_amount
        return 0.0
    
    def update_receptors(self, NT_concentration: float, dt: float, p: PhysConstants):
        """Update receptor state based on neurotransmitter concentration"""
        if self.neurotransmitter == Neurotransmitter.GLUTAMATE:
            self.P_open = SynapticDynamics.ampa_receptor_kinetics(NT_concentration, dt, p)
        # Other neurotransmitters would have different kinetics
    
    def STDP_update(self, t: float, p: PhysConstants):
        """Update weight based on spike timing (STDP)"""
        dt_spike = self.last_post_spike - self.last_pre_spike
        
        if dt_spike != 0:
            if dt_spike > 0:  # LTP: post after pre
                dw = p.STDP_A_PLUS * np.exp(-dt_spike / p.STDP_TAU_PLUS)
            else:  # LTD: pre after post
                dw = -p.STDP_A_MINUS * np.exp(dt_spike / p.STDP_TAU_MINUS)
            
            self.weight += dw * self.eligibility_trace
        
        # Decay eligibility trace
        self.eligibility_trace *= 0.95

@dataclass
class AxonSegment:
    """Models an axon segment for cable theory"""
    length: float  # μm
    diameter: float  # μm
    myelinated: bool = True
    nodes_of_ranvier: int = 10  # For myelinated axons
    
    def conduction_velocity(self, p: PhysConstants):
        """Calculate conduction velocity"""
        return CableEquationSolver.propagation_velocity(
            self.diameter, self.myelinated, p
        )
    
    def propagation_delay(self, p: PhysConstants):
        """Calculate propagation delay for this segment"""
        velocity = self.conduction_velocity(p)
        if velocity > 0:
            return self.length / (velocity * 1000)  # Convert to ms
        return float('inf')

@dataclass
class DendriticSegment:
    """Models a dendritic segment for integration"""
    length: float  # μm
    diameter: float  # μm
    synapses: List[Synapse] = field(default_factory=list)
    V: float = -70.0  # Local membrane potential
    
    def space_constant(self, p: PhysConstants):
        """Calculate space constant for passive spread"""
        r_m = p.R_M  # Ω·cm²
        r_i = p.R_I  # Ω·cm
        radius = self.diameter / 2 * 1e-4  # Convert μm to cm
        return CableEquationSolver.space_constant(r_m, r_i, radius)
    
    def integrate_inputs(self, dt: float, p: PhysConstants):
        """Integrate synaptic inputs along dendrite"""
        # Simplified integration: sum of synaptic currents
        I_total = 0.0
        
        for synapse in self.synapses:
            # Synaptic current depends on receptor state and driving force
            if synapse.neurotransmitter == Neurotransmitter.GLUTAMATE:
                E_rev = p.E_EXC
            elif synapse.neurotransmitter == Neurotransmitter.GABA:
                E_rev = p.E_INH
            else:
                E_rev = 0.0
            
            I_syn = synapse.weight * synapse.P_open * (self.V - E_rev)
            I_total += I_syn
        
        # Update dendritic potential (simplified passive membrane)
        V_inf = -70.0  # Resting potential
        self.V += (V_inf - self.V + I_total) * dt / p.TAU_M
        
        return I_total

class NeuralAgent(NeuralComponent):
    """Complete neural agent with all biophysical properties"""

    def __init__(self, agent_id: int, neuron_type: NeuronType,
                 region: BrainRegion, position: np.ndarray, p: PhysConstants):
        self.id = agent_id
        self.neuron_type = neuron_type
        self.region = region
        self.position = position
        self.p = p

        # Hodgkin-Huxley State
        self.V = -70.0  # Membrane potential
        self.m = 0.0    # Na activation
        self.h = 0.7    # Na inactivation
        self.n = 0.0    # K activation

        # Attention Gate (section 2.1)
        self.alpha = 1.0  # Attention gain
        self.attention_bias = np.random.uniform(0.5, 1.5)

        # Ion Channels
        self.ion_channels = []
        if neuron_type in [NeuronType.PYRAMIDAL_EXCITATORY,
                          NeuronType.PYRAMIDAL_ASSOCIATIVE,
                          NeuronType.MOTONEURON_SPINAL]:
            self.ion_channels.append(IonChannel('Na', p.G_NA_MAX, self.V))
            self.ion_channels.append(IonChannel('K', p.G_K_MAX, self.V))

        # Structural Properties
        self.dendrites = [DendriticSegment(length=250.0, diameter=2.0)]
        self.axon = AxonSegment(length=2500.0, diameter=1.0,
                               myelinated=(neuron_type != NeuronType.INTERNEURON_GABAergic))

        # Metabolic State
        self.atp = 100.0
        self.lactate = 10.0
        self.glucose = 10.0
        self.metabolic_rate = 0.0

        # Synaptic Connections (will be populated by ensemble)
        self.input_synapses = []  # List of synapse indices
        self.output_synapses = []  # List of synapse indices

        # Plasticity Parameters
        self.hebbian_rate = 0.01
        self.bcm_theta = 0.1  # BCM sliding threshold
        self.homeostatic_scaling = 1.0

        # Activity History
        self.spike_times = []
        self.firing_rate = 0.0
        self.last_spike = -1000.0
        self.refractory_until = 0.0

        # Neurotransmitter Synthesis
        self.nt_synthesis_rates = {
            Neurotransmitter.GLUTAMATE: 0.1,
            Neurotransmitter.GABA: 0.05,
            Neurotransmitter.DOPAMINE: 0.01 if neuron_type == NeuronType.DOPAMINERGIC_VTA else 0.0
        }

        self.nt_pools = {nt: 100.0 for nt in Neurotransmitter}

        super().__init__(p)

    def validate_parameters(self) -> None:
        """Validate neuron parameters"""
        if not isinstance(self.position, np.ndarray) or self.position.shape != (3,):
            raise ValueError("Position must be a 3D numpy array")
        if self.V < -200 or self.V > 200:
            raise ValueError("Initial voltage out of physiological range")

    def reset(self) -> None:
        """Reset neuron to initial state"""
        self.V = -70.0
        self.m = 0.0
        self.h = 0.7
        self.n = 0.0
        self.alpha = 1.0
        self.atp = 100.0
        self.lactate = 10.0
        self.glucose = 10.0
        self.metabolic_rate = 0.0
        self.spike_times.clear()
        self.firing_rate = 0.0
        self.last_spike = -1000.0
        self.refractory_until = 0.0
        for channel in self.ion_channels:
            channel.m = 0.0
            channel.h = 1.0 if channel.channel_type == 'Na' else 0.0
    
    def update_ion_channels(self, dt: float):
        """Update all ion channel gating variables"""
        for channel in self.ion_channels:
            channel.update_gates(self.V, dt, self.p)
    
    def compute_ionic_currents(self):
        """Compute total ionic current"""
        I_ionic = 0.0
        for channel in self.ion_channels:
            I_ionic += channel.current(self.V)
        
        # Add leak current
        I_ionic += self.p.G_L * (self.V - self.p.E_L)
        
        return I_ionic
    
    def dendritic_integration(self, dt: float):
        """Integrate inputs from all dendrites"""
        I_dendritic = 0.0
        for dendrite in self.dendrites:
            I_dendritic += dendrite.integrate_inputs(dt, self.p)
        
        return I_dendritic
    
    def update_metabolism(self, dt: float):
        """Update metabolic state"""
        # FIX: Clip voltage for metabolic calculation to prevent overflow/NaN
        safe_V = np.clip(self.V, -100.0, 100.0)
        
        # ATP consumption (baseline + activity-dependent)
        consumption = self.p.METABOLIC_BASELINE + 0.01 * abs(safe_V + 70)
        self.atp -= consumption * dt
        
        # Lactate to ATP conversion
        atp_production = AstrocyteMetabolism.atp_production(
            self.lactate, self.firing_rate, self.p
        )
        self.atp += atp_production * dt
        
        # Cap ATP levels
        self.atp = np.clip(self.atp, 0, 100.0)
        
        # Update metabolic rate
        self.metabolic_rate = 0.9 * self.metabolic_rate + 0.1 * consumption
    
    def step(self, I_synaptic: float, t: float, dt: float) -> bool:
        """Update neuron state for one time step"""

        # Continuously decay firing rate so it doesn't get stuck high
        self.firing_rate *= 0.99  # Exponential decay ~100ms time constant

        # Check refractory period
        if t < self.refractory_until:
            self.V = -80.0  # After-hyperpolarization
            return False

        # Update ion channels
        self.update_ion_channels(dt)

        # Compute total current
        I_ionic = self.compute_ionic_currents()
        I_dendritic = self.dendritic_integration(dt)
        I_total = I_synaptic + I_dendritic - I_ionic

        # Apply attention gate (modifies integration rate)
        I_total *= self.alpha

        # Update membrane potential using HH equations
        self.V, self.m, self.h, self.n = HodgkinHuxleySolver.integrate_step(
            self.V, self.m, self.h, self.n, I_total, dt, self.p
        )

        # Clip voltage to biological limits to prevent numerical explosion (NaNs)
        self.V = np.clip(self.V, -100.0, 100.0)

        # Check for spike
        spike_threshold = -40.0
        if self.V > spike_threshold:
            self.spike_times.append(t)
            self.last_spike = t
            self.refractory_until = t + 2.0  # 2 ms refractory period

            # After-spike reset
            self.V = -80.0
            self.m = 0.0
            self.h = 0.0
            self.n = 1.0  # K channels open

            # Update firing rate (instantaneous bump)
            if len(self.spike_times) > 1:
                isi = self.spike_times[-1] - self.spike_times[-2]
                if isi > 0:
                    # Blend instantaneous rate with history
                    inst_rate = 1000.0 / isi
                    self.firing_rate += 0.1 * (inst_rate - self.firing_rate)

            # Metabolic cost of spike
            self.atp -= self.p.ATP_PER_SPIKE * 1e-6  # Scale down for simulation

            return True

        return False
		

class AstrocyteAgent:
    """Astrocyte agent for metabolic regulation (section 2.4)"""
    
    def __init__(self, astrocyte_id: int, position: np.ndarray, p: PhysConstants):
        self.id = astrocyte_id
        self.position = position
        self.p = p
        
        # Metabolic State
        self.glucose = 100.0
        self.lactate = 20.0
        self.glycogen = 50.0
        
        # Calcium signaling
        self.Ca = 0.1  # μM, basal calcium
        
        # Associated neurons (for lactate shuttle)
        self.associated_neurons = []  # List of neuron IDs
        
        # Vascular coupling
        self.endfoot_covering = True
        self.vasodilation_signal = 0.0
    
    def update_metabolism(self, neuronal_activity: float, dt: float):
        """Update astrocyte metabolism based on neuronal demand"""
        
        # Glucose uptake proportional to activity
        glucose_uptake = 0.1 * neuronal_activity
        self.glucose += glucose_uptake * dt
        
        # Glycolysis: glucose -> lactate
        glycolytic_rate = 0.05 * self.glucose
        lactate_production = glycolytic_rate * 2.0  # 2 lactate per glucose
        
        self.glucose -= glycolytic_rate * dt
        self.lactate += lactate_production * dt
        
        # Glycogen metabolism
        if self.glucose < 5.0:
            # Break down glycogen
            glycogenolysis = 0.01 * self.glycogen
            self.glycogen -= glycogenolysis * dt
            self.glucose += glycogenolysis * dt
        
        # Cap levels
        self.glucose = np.clip(self.glucose, 0, 100.0)
        self.lactate = np.clip(self.lactate, 0, 100.0)
        self.glycogen = np.clip(self.glycogen, 0, 100.0)
    
    def lactate_shuttle(self, neuron_lactate: float, dt: float):
        """Transport lactate to neurons"""
        J_lac = AstrocyteMetabolism.lactate_flux(
            self.lactate, neuron_lactate, self.p
        )
        
        lactate_transfer = J_lac * dt
        self.lactate -= lactate_transfer
        
        return lactate_transfer
    
    def update_calcium(self, glutamate_uptake: float, dt: float):
        """Update calcium signaling (for gliotransmission)"""
        # Calcium increases with glutamate uptake
        dCa_dt = 0.1 * glutamate_uptake - 0.01 * self.Ca
        self.Ca += dCa_dt * dt
        
        # Calcium-induced calcium release (simplified)
        if self.Ca > 0.5:
            self.Ca += 0.1 * dt  # Positive feedback
    
    def regulate_blood_flow(self, metabolic_demand: float):
        """Generate vasodilation signal for functional hyperemia"""
        self.vasodilation_signal = 0.1 * metabolic_demand
        return self.vasodilation_signal

# ==========================================
# IV. COMPREHENSIVE NEURAL ENSEMBLE
# ==========================================

class NeuralEnsemble(NeuralComponent):
    """Complete neural ensemble with all agents and dynamics"""

    def __init__(self, num_neurons: int = 1000, num_astrocytes: int = 500,
                 p: Optional[PhysConstants] = None):
        self.p = p or PhysConstants()
        super().__init__(self.p)

        self.num_neurons = num_neurons
        self.num_astrocytes = num_astrocytes

        # Initialize containers
        self.neurons: List[NeuralAgent] = []
        self.astrocytes: List[AstrocyteAgent] = []
        self.synapses: List[Synapse] = []

        # Network structure
        self.connectivity: np.ndarray = None

        # Network metrics
        self.small_world_index: float = 0.0
        self.rich_club_coefficient: float = 0.0
        self.eigenvector_centrality: Optional[np.ndarray] = None
        self.hub_neurons: np.ndarray = np.array([])

        # Global state
        self.global_inhibition: float = 0.0
        self.dopamine_level: float = 0.5
        self.norepinephrine_level: float = 0.5
        self.acetylcholine_level: float = 0.5

        # Oscillation state
        self.theta_phase: np.ndarray = None
        self.gamma_phase: np.ndarray = None

        # Free energy state
        self.free_energy: float = 0.0
        self.prediction_errors: np.ndarray = None

        # Simulation state
        self.time: float = 0.0

        # Activity history
        self.spike_history: List[Tuple[float, np.ndarray]] = []
        self.lfp_history: List[Tuple[float, float]] = []
        self.metabolic_history: List[Tuple[float, float]] = []

        # Build the ensemble
        self._build_ensemble()

    def validate_parameters(self) -> None:
        """Validate ensemble parameters"""
        if self.num_neurons <= 0 or self.num_astrocytes < 0:
            raise ValueError("Number of neurons must be positive, astrocytes non-negative")
        if self.num_neurons > 10000:
            logging.warning("Large number of neurons may impact performance")

    def reset(self) -> None:
        """Reset ensemble to initial state"""
        self.time = 0.0
        self.global_inhibition = 0.0
        self.dopamine_level = 0.5
        self.norepinephrine_level = 0.5
        self.acetylcholine_level = 0.5

        # Reset all neurons and astrocytes
        for neuron in self.neurons:
            neuron.reset()
        for astrocyte in self.astrocytes:
            astrocyte.reset()

        # Reset history
        self.spike_history.clear()
        self.lfp_history.clear()
        self.metabolic_history.clear()

        # Reinitialize phases
        self.theta_phase = np.random.uniform(0, 2*np.pi, self.num_neurons)
        self.gamma_phase = np.random.uniform(0, 2*np.pi, self.num_neurons)
        self.prediction_errors = np.zeros(self.num_neurons)

    def _build_ensemble(self) -> None:
        """Build the complete neural ensemble"""
        logging.info("Building neural ensemble...")

        # Create neurons
        self._create_neurons()

        # Create astrocytes
        self._create_astrocytes()

        # Create connectivity
        self._create_connectome()

        # Create synapses
        self._create_synapses()

        # Analyze network
        self._analyze_network()

        # Initialize phases
        self.theta_phase = np.random.uniform(0, 2*np.pi, self.num_neurons)
        self.gamma_phase = np.random.uniform(0, 2*np.pi, self.num_neurons)
        self.prediction_errors = np.zeros(self.num_neurons)

        logging.info(f"Ensemble built: {self.num_neurons} neurons, {self.num_astrocytes} astrocytes, {len(self.synapses)} synapses")

    def _create_neurons(self) -> None:
        """Create neurons with appropriate distributions"""
        # Neuron type distribution based on brain anatomy
        neuron_type_probs = {
            NeuronType.PYRAMIDAL_EXCITATORY: 0.4,
            NeuronType.INTERNEURON_GABAergic: 0.3,
            NeuronType.PYRAMIDAL_ASSOCIATIVE: 0.1,
            NeuronType.DOPAMINERGIC_VTA: 0.02,
            NeuronType.NORADRENERGIC_LC: 0.01,
            NeuronType.CHOLINERGIC_BF: 0.01,
            NeuronType.GRANULE_CELL: 0.05,
            NeuronType.CA3_PYRAMIDAL: 0.05,
            NeuronType.CA1_PYRAMIDAL: 0.05,
            NeuronType.MOTONEURON_SPINAL: 0.01
        }

        # Region distribution
        region_probs = {
            BrainRegion.PREFRONTAL_CORTEX: 0.15,
            BrainRegion.MOTOR_CORTEX: 0.1,
            BrainRegion.SENSORY_CORTEX: 0.15,
            BrainRegion.ASSOCIATION_CORTEX: 0.1,
            BrainRegion.HIPPOCAMPUS: 0.15,
            BrainRegion.BASAL_GANGLIA: 0.1,
            BrainRegion.THALAMUS: 0.05,
            BrainRegion.CEREBELLUM: 0.1,
            BrainRegion.BRAINSTEM: 0.05,
            BrainRegion.SPINAL_CORD: 0.05
        }

        n_types = list(neuron_type_probs.keys())
        n_probs = list(neuron_type_probs.values())
        regions = list(region_probs.keys())
        r_probs = list(region_probs.values())

        for i in range(self.num_neurons):
            # Sample neuron type and region
            neuron_type = np.random.choice(n_types, p=n_probs)
            region = np.random.choice(regions, p=r_probs)

            # Random position in 3D space
            position = np.random.uniform(-1, 1, 3)

            neuron = NeuralAgent(i, neuron_type, region, position, self.p)
            self.neurons.append(neuron)

    def _create_astrocytes(self) -> None:
        """Create astrocytes"""
        for i in range(self.num_astrocytes):
            position = np.random.uniform(-1, 1, 3)
            astrocyte = AstrocyteAgent(i, position, self.p)
            self.astrocytes.append(astrocyte)
    
    def _create_connectome(self):
        """Create small-world connectivity matrix (section 3)"""
        # Start with Watts-Strogatz small-world network
        A = SmallWorldNetwork.create_watts_strogatz(
            self.num_neurons, self.p.SMALL_WORLD_K, self.p.SMALL_WORLD_P
        )
        
        # Apply hierarchical constraints based on regions
        for i in range(self.num_neurons):
            for j in range(self.num_neurons):
                if A[i, j] > 0:
                    # Within-region connections are stronger
                    if self.neurons[i].region == self.neurons[j].region:
                        A[i, j] *= 2.0
                    
                    # Certain region pairs have preferred connections
                    # (e.g., sensory -> association -> prefrontal)
                    if (self.neurons[i].region == BrainRegion.SENSORY_CORTEX and
                        self.neurons[j].region == BrainRegion.ASSOCIATION_CORTEX):
                        A[i, j] *= 1.5
                    
                    if (self.neurons[i].region == BrainRegion.ASSOCIATION_CORTEX and
                        self.neurons[j].region == BrainRegion.PREFRONTAL_CORTEX):
                        A[i, j] *= 1.5
                    
                    # Inhibitory neurons have specific targets
                    if (self.neurons[i].neuron_type == NeuronType.INTERNEURON_GABAergic and
                        self.neurons[j].neuron_type == NeuronType.PYRAMIDAL_EXCITATORY):
                        A[i, j] *= 1.2
        
        return A
    
    def _create_synapses(self):
        """Create synapses based on connectivity matrix"""
        for i in range(self.num_neurons):
            for j in range(self.num_neurons):
                if self.connectivity[i, j] > 0:
                    # Determine neurotransmitter type
                    if self.neurons[i].neuron_type == NeuronType.INTERNEURON_GABAergic:
                        nt = Neurotransmitter.GABA
                    elif self.neurons[i].neuron_type == NeuronType.DOPAMINERGIC_VTA:
                        nt = Neurotransmitter.DOPAMINE
                    elif self.neurons[i].neuron_type == NeuronType.NORADRENERGIC_LC:
                        nt = Neurotransmitter.NOREPINEPHRINE
                    elif self.neurons[i].neuron_type == NeuronType.CHOLINERGIC_BF:
                        nt = Neurotransmitter.ACETYLCHOLINE
                    else:
                        nt = Neurotransmitter.GLUTAMATE
                    
                    # Create synapse
                    synapse = Synapse(
                        pre_neuron_id=i,
                        post_neuron_id=j,
                        weight=self.connectivity[i, j] * 0.1,  # Scale weight
                        neurotransmitter=nt,
                        release_probability=0.3 + 0.4 * self.connectivity[i, j]
                    )
                    
                    self.synapses.append(synapse)
                    
                    # Update neuron connections
                    self.neurons[j].input_synapses.append(len(self.synapses) - 1)
                    self.neurons[i].output_synapses.append(len(self.synapses) - 1)
    
    def _analyze_network(self):
        """Analyze network topology (section 3)"""
        logging.info("Analyzing network topology...")
        
        # Convert to binary adjacency for analysis
        A_binary = (self.connectivity > 0).astype(float)
        
        # Small-world index
        self.small_world_index, gamma, lambda_val = SmallWorldNetwork.small_world_index(A_binary)
        logging.info(f"Small-world index (σ): {self.small_world_index:.3f} (γ={gamma:.3f}, λ={lambda_val:.3f})")
        
        # Rich-club coefficient
        degrees = np.sum(A_binary, axis=1)
        k_threshold = np.percentile(degrees, 80)  # Top 20%
        self.rich_club_coefficient = SmallWorldNetwork.rich_club_coefficient(A_binary, k_threshold)
        logging.info(f"Rich-club coefficient Φ(k): {self.rich_club_coefficient:.3f}")
        
        # Eigenvector centrality
        self.eigenvector_centrality = SmallWorldNetwork.eigenvector_centrality(A_binary)
        
        # Identify hub neurons
        hub_threshold = np.percentile(self.eigenvector_centrality, 90)
        self.hub_neurons = np.where(self.eigenvector_centrality > hub_threshold)[0]
        logging.info(f"Number of hub neurons: {len(self.hub_neurons)}")
    
    def step(self, external_input: np.ndarray, dt: float) -> np.ndarray:
        """Advance simulation by one time step"""
        if len(external_input) != self.num_neurons:
            raise ValueError(f"External input size {len(external_input)} does not match number of neurons {self.num_neurons}")

        self.time += dt

        # 1. Get oscillatory currents
        osc_currents = self._get_oscillation_currents()

        # 2. Compute synaptic inputs
        synaptic_inputs = self._compute_synaptic_inputs(dt)

        # 3. Add neuromodulatory effects
        neuromod_inputs = self._apply_neuromodulation()

        # 4. Update neurons (Sum all inputs: External + Synaptic + Neuromod + Oscillatory)
        total_input = external_input + synaptic_inputs + neuromod_inputs + osc_currents
        spikes = self._update_neurons(total_input, dt)

        # 5. Update oscillation phases for next step
        self._update_oscillation_phases(dt)

        # 6. Update synapses (STDP, neurotransmitter release)
        self._update_synapses(spikes, dt)

        # 7. Update astrocytes and metabolism
        self._update_metabolism(spikes, dt)

        # 8. Update plasticity
        self._update_plasticity(spikes, dt)

        # 9. Update free energy and prediction errors
        self._update_free_energy(external_input, dt)

        # 10. Record activity
        self._record_activity(spikes)

        return spikes

    def _update_oscillation_phases(self, dt: float) -> None:
        """Update theta and gamma phases"""
        # Theta oscillations (4-8 Hz)
        theta_freq = self.p.THETA_FREQ  # Hz
        self.theta_phase += 2 * np.pi * theta_freq * dt / 1000.0
        self.theta_phase %= 2 * np.pi

        # Gamma oscillations (30-100 Hz)
        gamma_freq = self.p.GAMMA_FREQ  # Hz
        self.gamma_phase += 2 * np.pi * gamma_freq * dt / 1000.0
        self.gamma_phase %= 2 * np.pi

    def _get_oscillation_currents(self) -> np.ndarray:
        """Calculate oscillatory currents input to neurons"""
        osc_currents = np.zeros(self.num_neurons)

        # Theta-gamma coupling: Gamma amplitude modulated by theta phase
        gamma_amplitude = 0.1 * (1.0 + 0.5 * np.sin(self.theta_phase))

        # Vectorized calculation for pyramidal neurons
        pyramidal_mask = np.array([neuron.neuron_type in [NeuronType.PYRAMIDAL_EXCITATORY,
                                                         NeuronType.PYRAMIDAL_ASSOCIATIVE]
                                  for neuron in self.neurons])
        osc_currents[pyramidal_mask] = gamma_amplitude[pyramidal_mask] * np.sin(self.gamma_phase[pyramidal_mask]) * 5.0

        # Vectorized calculation for interneurons
        interneuron_mask = np.array([neuron.neuron_type == NeuronType.INTERNEURON_GABAergic
                                    for neuron in self.neurons])
        osc_currents[interneuron_mask] = gamma_amplitude[interneuron_mask] * np.cos(self.gamma_phase[interneuron_mask]) * 2.0

        return osc_currents

    def _compute_synaptic_inputs(self, dt: float) -> np.ndarray:
        """Compute synaptic inputs to each neuron"""
        synaptic_inputs = np.zeros(self.num_neurons)

        # Neurotransmitter concentration in synaptic clefts (vectorized)
        NT_concentration = np.zeros(len(self.synapses))

        # Update receptor states and compute currents
        for idx, synapse in enumerate(self.synapses):
            # Simple neurotransmitter dynamics
            NT_concentration[idx] *= 0.9  # Decay

            # Update receptor state based on NT concentration
            synapse.update_receptors(NT_concentration[idx], dt, self.p)

            # Compute synaptic current
            post_neuron = self.neurons[synapse.post_neuron_id]
            if synapse.neurotransmitter == Neurotransmitter.GLUTAMATE:
                E_rev = self.p.E_EXC
            elif synapse.neurotransmitter == Neurotransmitter.GABA:
                E_rev = self.p.E_INH
            else:
                E_rev = 0.0

            I_syn = synapse.weight * synapse.P_open * (post_neuron.V - E_rev)
            synaptic_inputs[synapse.post_neuron_id] += I_syn

        return synaptic_inputs

    def _apply_neuromodulation(self) -> np.ndarray:
        """Apply neuromodulatory effects (section 8)"""
        neuromod_inputs = np.zeros(self.num_neurons)

        # Neuromodulatory factors
        dopamine_factor = 1.0 + 0.5 * self.dopamine_level
        norepinephrine_factor = 1.0 + 0.3 * self.norepinephrine_level
        acetylcholine_factor = 1.0 + 0.2 * self.acetylcholine_level

        # Apply to different neuron types
        for i, neuron in enumerate(self.neurons):
            if neuron.neuron_type in [NeuronType.PYRAMIDAL_EXCITATORY,
                                     NeuronType.PYRAMIDAL_ASSOCIATIVE]:
                neuromod_inputs[i] = 0.1 * dopamine_factor * acetylcholine_factor
            elif neuron.neuron_type == NeuronType.INTERNEURON_GABAergic:
                neuromod_inputs[i] = -0.05 * norepinephrine_factor

        return neuromod_inputs

    def _update_neurons(self, total_input: np.ndarray, dt: float) -> np.ndarray:
        """Update all neurons and return spike array"""
        spikes = np.zeros(self.num_neurons, dtype=bool)

        for i, neuron in enumerate(self.neurons):
            # Apply global inhibition
            inhibited_input = total_input[i] - self.global_inhibition * 0.1

            # Update neuron
            spiked = neuron.step(inhibited_input, self.time, dt)

            if spiked:
                spikes[i] = True

        return spikes
    
    def _update_synapses(self, spikes: np.ndarray, dt: float):
        """Update all synapses (neurotransmitter release, STDP)"""
        # Find spiking neurons
        spiking_neurons = np.where(spikes)[0]
        
        for neuron_id in spiking_neurons:
            # Release neurotransmitter from all output synapses
            for synapse_idx in self.neurons[neuron_id].output_synapses:
                synapse = self.synapses[synapse_idx]
                
                # Release neurotransmitter
                release_amount = synapse.release_neurotransmitter(True, self.time, self.p)
                
                # Update last spike time for STDP
                synapse.last_pre_spike = self.time
                
                # If postsynaptic neuron also spiked recently, update STDP
                post_neuron = self.neurons[synapse.post_neuron_id]
                if self.time - post_neuron.last_spike < 50.0:  # 50 ms window
                    synapse.last_post_spike = post_neuron.last_spike
                    synapse.STDP_update(self.time, self.p)
    
    def _update_metabolism(self, spikes: np.ndarray, dt: float):
        """Update metabolic state of neurons and astrocytes"""
        # Update neuron metabolism
        total_activity = np.sum(spikes)
        
        for neuron in self.neurons:
            neuron.update_metabolism(dt)
        
        # Update astrocyte metabolism based on neuronal activity
        for astrocyte in self.astrocytes:
            astrocyte.update_metabolism(total_activity, dt)
            
            # Lactate shuttle to associated neurons
            for neuron_id in astrocyte.associated_neurons:
                if neuron_id < len(self.neurons):
                    neuron = self.neurons[neuron_id]
                    lactate_transfer = astrocyte.lactate_shuttle(neuron.lactate, dt)
                    neuron.lactate += lactate_transfer
        
        # Update global neuromodulator levels
        self._update_neuromodulator_levels(spikes, dt)
    
    def _update_neuromodulator_levels(self, spikes: np.ndarray, dt: float):
        """Update global neuromodulator levels (section 8.1)"""
        # Dopamine: reward prediction error
        expected_spikes = np.mean([n.firing_rate for n in self.neurons]) * dt / 1000.0 * self.num_neurons
        actual_spikes = np.sum(spikes)
        
        reward_prediction_error = (actual_spikes - expected_spikes) / max(expected_spikes, 1.0)
        
        # Temporal Difference learning: δ = r + γV' - V
        # Simplified: update based on prediction error
        self.dopamine_level += self.p.RPE_LEARNING_RATE * reward_prediction_error
        self.dopamine_level = np.clip(self.dopamine_level, 0.0, 1.0)
        
        # Norepinephrine: arousal (overall activity)
        # Fix: Clip voltage for arousal calculation
        arousal = np.mean([abs(np.clip(n.V, -100, 100) + 70) for n in self.neurons]) / 70.0
        self.norepinephrine_level = 0.99 * self.norepinephrine_level + 0.01 * arousal
        
        # Acetylcholine: attention (synchronization)
        voltages = np.array([np.clip(n.V, -100, 100) for n in self.neurons])
        synchronization = 1.0 - (np.std(voltages) / (np.mean(np.abs(voltages)) + 1e-6))
        self.acetylcholine_level = 0.99 * self.acetylcholine_level + 0.01 * synchronization
    
    def _update_plasticity(self, spikes: np.ndarray, dt: float):
        """Update synaptic plasticity (STDP, BCM, homeostatic)"""
        # STDP is handled in _update_synapses
        
        # BCM theory: sliding threshold
        for neuron in self.neurons:
            # Update BCM threshold based on firing rate history
            target_rate = 10.0  # Hz
            current_rate = neuron.firing_rate
            
            # Sliding threshold: θ ← E[rate²] / E[rate]
            # Simplified exponential moving average
            neuron.bcm_theta = 0.999 * neuron.bcm_theta + 0.001 * (current_rate**2) / (current_rate + 1e-6)
            
            # Homeostatic scaling
            if abs(current_rate - target_rate) > 5.0:
                scaling = 1.0 + neuron.homeostatic_scaling * (target_rate - current_rate) / target_rate
                
                # Scale all input synapses
                for synapse_idx in neuron.input_synapses:
                    synapse = self.synapses[synapse_idx]
                    if synapse.neurotransmitter == Neurotransmitter.GLUTAMATE:
                        synapse.weight *= scaling
    
    def _update_free_energy(self, sensory_input: np.ndarray, dt: float):
        """Update free energy and prediction errors (section 5.1)"""
        # Simplified free energy calculation
        
        # Generate predictions from internal model
        predictions = np.zeros(self.num_neurons)
        for i, neuron in enumerate(self.neurons):
            # Simple prediction: based on recent activity
            if len(neuron.spike_times) > 0:
                recent_spikes = [t for t in neuron.spike_times if t > self.time - 100]
                predictions[i] = len(recent_spikes) * 10.0  # Hz
            else:
                predictions[i] = 0.0
        
        # Calculate prediction errors
        self.prediction_errors = sensory_input - predictions
        
        # Update beliefs to minimize free energy
        for i, neuron in enumerate(self.neurons):
            # Simplified belief update (gradient descent on free energy)
            if abs(self.prediction_errors[i]) > 0.1:
                # Update attention gate to reduce prediction error
                neuron.alpha += self.p.PREDICTION_ERROR_GAIN * np.sign(self.prediction_errors[i]) * dt
                neuron.alpha = np.clip(neuron.alpha, 0.1, 2.0)
        
        # Calculate total free energy
        q_params = {'mean': np.mean(predictions), 'var': np.var(predictions)}
        p_params = {'mean': np.mean(sensory_input), 'var': np.var(sensory_input)}
        
        self.free_energy = FreeEnergyMinimization.variational_free_energy(
            q_params, p_params, sensory_input, self.p
        )
    
    def _record_activity(self, spikes: np.ndarray):
        """Record activity for analysis"""
        self.spike_history.append((self.time, np.where(spikes)[0].copy()))
        
        # Local field potential (LFP) - average voltage
        # Fix: Clip voltages for LFP calculation to prevent skewing by outliers
        lfp = np.mean([np.clip(n.V, -100, 100) for n in self.neurons])
        self.lfp_history.append((self.time, lfp))
        
        # Metabolic activity
        metabolic_rate = np.mean([n.metabolic_rate for n in self.neurons])
        self.metabolic_history.append((self.time, metabolic_rate))
    
    def apply_external_stimulus(self, region: BrainRegion, amplitude: float, duration: float):
        """Apply external stimulus to a specific brain region"""
        stimulus = np.zeros(self.num_neurons)
        
        for i, neuron in enumerate(self.neurons):
            if neuron.region == region:
                # Apply stimulus with some spatial decay
                distance_factor = 1.0  # Could be based on position
                stimulus[i] = amplitude * distance_factor
        
        return stimulus
    
    def get_region_activity(self, region: BrainRegion):
        """Get activity metrics for a specific brain region"""
        region_neurons = [n for n in self.neurons if n.region == region]
        
        if not region_neurons:
            return {}
        
        voltages = [n.V for n in region_neurons]
        firing_rates = [n.firing_rate for n in region_neurons]
        
        return {
            'mean_voltage': np.mean(voltages),
            'std_voltage': np.std(voltages),
            'mean_firing_rate': np.mean(firing_rates),
            'active_neurons': sum(1 for n in region_neurons if n.firing_rate > 5.0),
            'theta_power': np.mean(np.sin(self.theta_phase[[n.id for n in region_neurons]])),
            'gamma_power': np.mean(np.sin(self.gamma_phase[[n.id for n in region_neurons]]))
        }

# ==========================================
# V. HIERARCHICAL CONTROLLER (SECTION 4)
# ==========================================

class HierarchicalController:
    """Implements hierarchical control from PFC to spinal cord (section 4)"""
    
    def __init__(self, ensemble: NeuralEnsemble):
        self.ensemble = ensemble
        self.p = ensemble.p
        
        # PFC state (executive)
        self.current_goal = None
        self.subgoals = []
        self.working_memory = []
        
        # Basal ganglia state (action selection)
        self.selected_action = None
        self.go_value = 0.0
        self.nogo_value = 0.0
        
        # Motor cortex state (trajectory planning)
        self.motor_plan = None
        self.trajectory = []
        
        # Cerebellum state (error correction)
        self.prediction_error = 0.0
        self.forward_model = {}
        
        # Spinal cord state (reflex execution)
        self.motor_units = []
        self.reflex_arcs = []
        
        # History
        self.decision_history = []
    
    def pfc_planning(self, sensory_context: Dict, reward_history: List):
        """PFC executive planning (section 4.1)"""
        # Get PFC neurons
        pfc_neurons = [n for n in self.ensemble.neurons 
                      if n.region == BrainRegion.PREFRONTAL_CORTEX]
        
        if not pfc_neurons:
            return None
        
        # Calculate PFC activation
        pfc_activation = np.mean([n.V for n in pfc_neurons])
        
        # If sufficiently activated, generate goal
        if pfc_activation > -50.0 and not self.current_goal:
            # Select goal based on context and reward history
            possible_goals = ['approach', 'avoid', 'explore', 'rest']
            
            if reward_history:
                # Use reinforcement learning to select goal
                goal_values = {}
                for goal in possible_goals:
                    # Simple value based on past rewards
                    relevant_rewards = [r for r, g in reward_history if g == goal]
                    goal_values[goal] = np.mean(relevant_rewards) if relevant_rewards else 0.0
                
                self.current_goal = max(goal_values.items(), key=lambda x: x[1])[0]
            else:
                self.current_goal = np.random.choice(possible_goals)
            
            logging.info(f"PFC selected goal: {self.current_goal}")
            
            # Decompose goal into subgoals
            self.subgoals = self._decompose_goal(self.current_goal)
            
            # Maintain in working memory (sustain PFC activity)
            for neuron in pfc_neurons:
                neuron.alpha = 1.5  # Increase attention gain
        
        return self.current_goal
    
    def _decompose_goal(self, goal: str):
        """Decompose high-level goal into subgoals"""
        decompositions = {
            'approach': ['orient', 'move_forward', 'grasp'],
            'avoid': ['detect_threat', 'move_away', 'hide'],
            'explore': ['scan', 'move_random', 'investigate'],
            'rest': ['reduce_activity', 'conserve_energy', 'sleep']
        }
        
        return decompositions.get(goal, ['plan', 'execute', 'evaluate'])
    
    def basal_ganglia_selection(self, current_state: Dict):
        """Basal ganglia action selection (Go/No-Go)"""
        # Get basal ganglia neurons
        bg_neurons = [n for n in self.ensemble.neurons 
                     if n.region == BrainRegion.BASAL_GANGLIA]
        
        if not bg_neurons or not self.subgoals:
            return None
        
        # Calculate Go and No-Go pathway activations
        go_neurons = [n for n in bg_neurons if n.V > -55.0]  # D1 receptor neurons
        nogo_neurons = [n for n in bg_neurons if n.V < -65.0]  # D2 receptor neurons
        
        self.go_value = len(go_neurons) / max(len(bg_neurons), 1)
        self.nogo_value = len(nogo_neurons) / max(len(bg_neurons), 1)
        
        # Action selection: Go if Go > No-Go
        if self.go_value > self.nogo_value and self.subgoals:
            self.selected_action = self.subgoals[0]
            self.subgoals = self.subgoals[1:]  # Remove selected subgoal
            
            logging.info(f"Basal ganglia selected action: {self.selected_action}")
            
            # Send disinhibition signal to thalamus/motor cortex
            self._send_disinhibition_signal()
            
            return self.selected_action
        
        return None
    
    def _send_disinhibition_signal(self):
        """Send disinhibition signal from basal ganglia to thalamus"""
        # Find thalamic neurons
        thalamic_neurons = [n.id for n in self.ensemble.neurons 
                          if n.region == BrainRegion.THALAMUS]
        
        # Briefly increase excitability of thalamic neurons
        for neuron_id in thalamic_neurons:
            if neuron_id < len(self.ensemble.neurons):
                self.ensemble.neurons[neuron_id].V += 5.0
    
    def motor_cortex_planning(self, action: str):
        """Motor cortex trajectory planning (section 4.2)"""
        # Get motor cortex neurons
        motor_neurons = [n for n in self.ensemble.neurons 
                        if n.region == BrainRegion.MOTOR_CORTEX]
        
        if not motor_neurons:
            return None
        
        # Generate motor plan based on action
        if action == 'move_forward':
            self.motor_plan = {'joints': ['hip', 'knee', 'ankle'],
                              'torques': [0.5, 0.3, 0.2],
                              'duration': 1000.0}  # ms
        elif action == 'grasp':
            self.motor_plan = {'joints': ['shoulder', 'elbow', 'wrist', 'fingers'],
                              'torques': [0.3, 0.4, 0.2, 0.5],
                              'duration': 500.0}
        else:
            self.motor_plan = {'joints': [], 'torques': [], 'duration': 0.0}
        
        # Activate motor cortex neurons
        for neuron in motor_neurons:
            neuron.V += 10.0  # Increase excitability
        
        return self.motor_plan
    
    def cerebellum_correction(self, sensory_feedback: Dict):
        """Cerebellar error correction (section 5.1)"""
        if not self.motor_plan:
            return 0.0
        
        # Get cerebellum neurons
        cerebellar_neurons = [n for n in self.ensemble.neurons 
                            if n.region == BrainRegion.CEREBELLUM]
        
        if not cerebellar_neurons:
            return 0.0
        
        # Simple forward model prediction
        expected_outcome = self._forward_model_prediction(self.motor_plan)
        
        # Compare with actual sensory feedback
        actual_outcome = sensory_feedback.get('position_error', 0.0)
        
        self.prediction_error = actual_outcome - expected_outcome
        
        # If error is significant, apply correction
        if abs(self.prediction_error) > 0.1:
            # Adjust motor plan
            correction_factor = -0.1 * self.prediction_error
            
            if 'torques' in self.motor_plan:
                self.motor_plan['torques'] = [t + correction_factor for t in self.motor_plan['torques']]
            
            # Activate cerebellar correction signal
            for neuron in cerebellar_neurons:
                neuron.V += 5.0 * abs(self.prediction_error)
            
            logging.info(f"Cerebellum correction: error={self.prediction_error:.3f}, correction={correction_factor:.3f}")
        
        return self.prediction_error
    
    def _forward_model_prediction(self, motor_plan: Dict):
        """Simple forward model for predicting sensory consequences"""
        # Simplified: predict based on motor command magnitude
        if 'torques' in motor_plan:
            return np.mean(motor_plan['torques']) * 0.5
        return 0.0
    
    def spinal_execution(self):
        """Spinal cord reflex execution (section 4.2)"""
        if not self.motor_plan:
            return []
        
        # Get spinal cord neurons
        spinal_neurons = [n for n in self.ensemble.neurons 
                         if n.region == BrainRegion.SPINAL_CORD]
        
        if not spinal_neurons:
            return []
        
        # Convert motor plan to motor neuron activations
        motor_commands = []
        
        for i, torque in enumerate(self.motor_plan.get('torques', [])):
            # Henneman's size principle: small motor units first
            if torque < 0.3:
                # Activate small motor neurons
                small_neurons = [n for n in spinal_neurons if isinstance(n, NeuralAgent) 
                               and n.neuron_type == NeuronType.MOTONEURON_SPINAL]
                
                for neuron in small_neurons[:int(torque * 10)]:
                    neuron.V += 20.0 * torque
                    motor_commands.append({
                        'neuron_id': neuron.id,
                        'muscle': self.motor_plan['joints'][i] if i < len(self.motor_plan.get('joints', [])) else 'unknown',
                        'activation': torque
                    })
        
        return motor_commands

# ==========================================
# VI. GLOBAL WORKSPACE & CONSCIOUSNESS (SECTION 9)
# ==========================================

class GlobalWorkspace:
    """Implements Global Workspace Theory for consciousness (section 9)"""
    
    def __init__(self, ensemble: NeuralEnsemble):
        self.ensemble = ensemble
        self.p = ensemble.p
        
        # Workspace state
        self.conscious_content = None
        self.ignition_threshold = 25.0
        self.broadcast_strength = 0.0
        
        # Competing coalitions
        self.coalitions = {
            'sensory': {'activation': 0.0, 'content': None, 'neurons': []},
            'memory': {'activation': 0.0, 'content': None, 'neurons': []},
            'executive': {'activation': 0.0, 'content': None, 'neurons': []}
        }
        
        # Attention
        self.attention_focus = np.zeros(ensemble.num_neurons)
        
        # History
        self.consciousness_history = []
    
    def update_coalitions(self):
        """Update activation of competing coalitions"""
        # Sensory coalition (sensory cortex)
        sensory_neurons = [n.id for n in self.ensemble.neurons 
                          if n.region == BrainRegion.SENSORY_CORTEX]
        
        if sensory_neurons:
            sensory_activation = np.mean([self.ensemble.neurons[i].V for i in sensory_neurons])
            self.coalitions['sensory']['activation'] = sensory_activation
            self.coalitions['sensory']['neurons'] = sensory_neurons
            
            # Content: simplified feature vector
            features = [self.ensemble.neurons[i].V for i in sensory_neurons[:10]]
            self.coalitions['sensory']['content'] = {
                'type': 'sensory',
                'features': features,
                'salience': sensory_activation
            }
        
        # Memory coalition (hippocampus)
        memory_neurons = [n.id for n in self.ensemble.neurons 
                         if n.region == BrainRegion.HIPPOCAMPUS]
        
        if memory_neurons:
            memory_activation = np.mean([self.ensemble.neurons[i].V for i in memory_neurons])
            self.coalitions['memory']['activation'] = memory_activation
            self.coalitions['memory']['neurons'] = memory_neurons
            
            # Content: memory trace
            self.coalitions['memory']['content'] = {
                'type': 'memory',
                'trace': memory_activation,
                'age': self.ensemble.time
            }
        
        # Executive coalition (prefrontal cortex)
        executive_neurons = [n.id for n in self.ensemble.neurons 
                           if n.region == BrainRegion.PREFRONTAL_CORTEX]
        
        if executive_neurons:
            executive_activation = np.mean([self.ensemble.neurons[i].V for i in executive_neurons])
            self.coalitions['executive']['activation'] = executive_activation
            self.coalitions['executive']['neurons'] = executive_neurons
            
            # Content: goal or decision
            self.coalitions['executive']['content'] = {
                'type': 'executive',
                'goal': 'active' if executive_activation > -55.0 else 'inactive'
            }
    
    def competition(self):
        """Competition between coalitions for workspace access"""
        # Find coalition with highest activation
        winner = None
        max_activation = 0.0
        
        for name, coalition in self.coalitions.items():
            if coalition['activation'] > max_activation:
                max_activation = coalition['activation']
                winner = name
        
        # Check ignition threshold
        if winner and max_activation > self.ignition_threshold:
            self.conscious_content = self.coalitions[winner]['content']
            self.broadcast_strength = 0.1 * max_activation
            
            # Global broadcasting
            self._global_broadcast(winner)
            
            logging.info(f"Global Workspace ignition: {winner} coalition "
                  f"(activation={max_activation:.1f})")
            
            return True
        else:
            self.conscious_content = None
            self.broadcast_strength *= 0.95  # Decay
            
            return False
    
    def _global_broadcast(self, winning_coalition: str):
        """Broadcast winning coalition's information globally"""
        if winning_coalition not in self.coalitions:
            return
        
        winning_neurons = self.coalitions[winning_coalition]['neurons']
        
        # Apply attention modulation
        self.attention_focus = np.zeros(self.ensemble.num_neurons)
        for neuron_id in winning_neurons:
            if neuron_id < len(self.attention_focus):
                self.attention_focus[neuron_id] = 1.0
        
        # Global excitation (broadcast)
        for neuron in self.ensemble.neurons:
            # Neurons not in the winning coalition receive broadcast
            if neuron.id not in winning_neurons:
                neuron.V += self.broadcast_strength * 5.0
        
        # Sustain reverberation (working memory)
        for neuron_id in winning_neurons:
            if neuron_id < len(self.ensemble.neurons):
                neuron = self.ensemble.neurons[neuron_id]
                neuron.alpha = 1.5  # Increase attention gain
    
    def calculate_integrated_information(self, time_window: float = 100.0):
        """Calculate integrated information Φ (simplified proxy)"""
        # Simplified Φ calculation based on differentiation and integration
        
        # Get recent activity
        recent_spikes = [(t, neurons) for t, neurons in self.ensemble.spike_history 
                        if t > self.ensemble.time - time_window]
        
        if not recent_spikes:
            return 0.0
        
        # Calculate differentiation (D): how different are regions?
        region_activities = {}
        for region in BrainRegion:
            region_neurons = [n.id for n in self.ensemble.neurons if n.region == region]
            if region_neurons:
                # Average firing rate in this region
                region_firing = []
                for t, spiking_neurons in recent_spikes:
                    region_spikes = sum(1 for nid in spiking_neurons if nid in region_neurons)
                    region_firing.append(region_spikes / len(region_neurons))
                
                if region_firing:
                    region_activities[region] = np.mean(region_firing)
        
        if len(region_activities) < 2:
            return 0.0
        
        # Differentiation: variance across regions
        D = np.var(list(region_activities.values()))
        
        # Integration (I): global synchronization
        # Calculate phase coherence across regions
        I = 0.0
        for region1, act1 in region_activities.items():
            for region2, act2 in region_activities.items():
                if region1 != region2:
                    # Correlation as measure of integration
                    # This is a simplified proxy
                    I += np.abs(act1 - act2)
        
        I = 1.0 / (I + 1e-6)  # Inverse of differences
        
        # Φ proxy: balance of differentiation and integration
        phi = D * I
        
        return phi
    
    def record_state(self):
        """Record current conscious state"""
        phi = self.calculate_integrated_information()
        
        self.consciousness_history.append({
            'time': self.ensemble.time,
            'conscious_content': self.conscious_content,
            'phi': phi,
            'broadcast_strength': self.broadcast_strength,
            'coalition_activations': {k: v['activation'] for k, v in self.coalitions.items()}
        })

# ==========================================
# VII. SIMULATION FRAMEWORK
# ==========================================

class NeuralEnsembleSimulation:
    """Complete simulation framework integrating all components"""
    
    def __init__(self, num_neurons: int = 1000, num_astrocytes: int = 500):
        logging.info("Initializing Neural Ensemble Simulation...")
        
        # Create physical constants
        self.p = PhysConstants()
        
        # Create neural ensemble
        self.ensemble = NeuralEnsemble(num_neurons, num_astrocytes, self.p)
        
        # Create hierarchical controller
        self.controller = HierarchicalController(self.ensemble)
        
        # Create global workspace
        self.workspace = GlobalWorkspace(self.ensemble)
        
        # Simulation state
        self.time = 0.0
        self.dt = self.p.DT
        self.running = False
        
        # Task framework
        self.current_task = None
        self.task_history = []
        self.reward_history = []
        
        # Visualization data
        self.visualization_data = {
            'time': [],
            'voltages': [],
            'spikes': [],
            'firing_rates': [],
            'metabolic_rate': [],
            'dopamine': [],
            'phi': [],
            'conscious_content': [],
            'region_activities': {region: [] for region in BrainRegion}
        }
    
    def run(self, duration_ms: float = 1000.0, 
            task_sequence: List[Dict] = None):
        """Run simulation for specified duration"""
        logging.info(f"Running simulation for {duration_ms} ms...")
        
        self.running = True
        num_steps = int(duration_ms / self.dt)
        task_sequence = task_sequence or []
        current_task_idx = 0
        
        for step in range(num_steps):
            self.time = step * self.dt
            
            # 1. Generate sensory input based on current task
            sensory_input = self._generate_sensory_input(current_task_idx, task_sequence)
            
            # 2. Update neural ensemble
            spikes = self.ensemble.step(sensory_input, self.dt)
            
            # 3. Hierarchical control cycle
            self._update_hierarchical_control()
            
            # 4. Global workspace competition
            self.workspace.update_coalitions()
            conscious = self.workspace.competition()
            
            # 5. Update task state
            if task_sequence and step % 1000 == 0:  # Every 10 ms
                if self._check_task_completion(current_task_idx, task_sequence):
                    # Task completed, move to next
                    current_task_idx = (current_task_idx + 1) % len(task_sequence)
                    self._update_reward_history(task_sequence[current_task_idx - 1])
            
            # 6. Record visualization data (downsample)
            if step % 10 == 0:  # Record every 0.1 ms
                self._record_visualization_data(conscious)
            
            # 7. Global workspace recording
            if step % 100 == 0:  # Every 1 ms
                self.workspace.record_state()
            
            # Progress indicator
            if step % 1000 == 0:
                progress = step / num_steps * 100
                logging.info(f"Progress: {progress:.1f}%")
        
        self.running = False
        logging.info("Simulation complete.")
        
        return self.visualization_data
    
    def _generate_sensory_input(self, task_idx: int, task_sequence: List[Dict]):
        """Generate sensory input based on current task"""
        sensory_input = np.zeros(self.ensemble.num_neurons)
        
        if task_sequence and task_idx < len(task_sequence):
            task = task_sequence[task_idx]
            
            # Apply task-specific stimulus
            if 'stimulus_type' in task:
                if task['stimulus_type'] == 'sensory_activation':
                    # Activate sensory cortex
                    sensory_neurons = [n.id for n in self.ensemble.neurons 
                                      if n.region == BrainRegion.SENSORY_CORTEX]
                    
                    amplitude = task.get('amplitude', 10.0)
                    for neuron_id in sensory_neurons[:100]:  # First 100 neurons
                        sensory_input[neuron_id] = amplitude
                
                elif task['stimulus_type'] == 'pattern_recognition':
                    # Present a pattern to sensory neurons
                    pattern = task.get('pattern', np.random.randn(100))
                    sensory_neurons = [n.id for n in self.ensemble.neurons 
                                      if n.region == BrainRegion.SENSORY_CORTEX]
                    
                    for i, neuron_id in enumerate(sensory_neurons[:len(pattern)]):
                        sensory_input[neuron_id] = pattern[i] * 5.0
        
        # Add noise
        sensory_input += np.random.normal(0, 0.1, self.ensemble.num_neurons)
        
        return sensory_input
    
    def _update_hierarchical_control(self):
        """Update hierarchical control system"""
        # PFC planning (every 10 ms)
        if int(self.time) % 10 == 0:
            self.controller.pfc_planning(
                sensory_context=self._get_sensory_context(),
                reward_history=self.reward_history
            )
        
        # Basal ganglia action selection (every 5 ms)
        if int(self.time) % 5 == 0:
            action = self.controller.basal_ganglia_selection(
                current_state=self._get_current_state()
            )
            
            if action:
                # Motor planning
                self.controller.motor_cortex_planning(action)
        
        # Cerebellar error correction (every 2 ms)
        if int(self.time) % 2 == 0:
            sensory_feedback = self._get_sensory_feedback()
            self.controller.cerebellum_correction(sensory_feedback)
        
        # Spinal execution (continuous)
        motor_commands = self.controller.spinal_execution()
    
    def _get_sensory_context(self):
        """Extract sensory context from ensemble state"""
        sensory_neurons = [n for n in self.ensemble.neurons 
                          if n.region == BrainRegion.SENSORY_CORTEX]
        
        if sensory_neurons:
            voltages = [n.V for n in sensory_neurons]
            return {
                'mean_voltage': np.mean(voltages),
                'std_voltage': np.std(voltages),
                'active_neurons': sum(1 for n in sensory_neurons if n.V > -55.0)
            }
        
        return {}
    
    def _get_current_state(self):
        """Get current state of the system"""
        return {
            'time': self.time,
            'ensemble_activity': np.mean([n.V for n in self.ensemble.neurons]),
            'dopamine_level': self.ensemble.dopamine_level,
            'free_energy': self.ensemble.free_energy
        }
    
    def _get_sensory_feedback(self):
        """Get sensory feedback for error correction"""
        # Simplified: use prediction errors
        return {
            'position_error': np.mean(self.ensemble.prediction_errors),
            'voltage_error': np.std([n.V for n in self.ensemble.neurons])
        }
    
    def _check_task_completion(self, task_idx: int, task_sequence: List[Dict]):
        """Check if current task is complete"""
        if task_idx >= len(task_sequence):
            return False
        
        task = task_sequence[task_idx]
        
        # Check completion criteria
        if 'completion_criteria' in task:
            criteria = task['completion_criteria']
            
            if 'min_activity' in criteria:
                # Check if specific region has minimum activity
                region = criteria['min_activity'].get('region', BrainRegion.SENSORY_CORTEX)
                threshold = criteria['min_activity'].get('threshold', 20.0)
                
                region_activity = self.ensemble.get_region_activity(region)
                if region_activity and region_activity.get('mean_voltage', -100) > threshold:
                    return True
        
        return False
    
    def _update_reward_history(self, completed_task: Dict):
        """Update reward history based on completed task"""
        reward = completed_task.get('reward', 0.0)
        goal = completed_task.get('goal', 'unknown')
        
        self.reward_history.append((reward, goal))
        
        # Keep only recent history
        if len(self.reward_history) > 100:
            self.reward_history = self.reward_history[-100:]
    
    def _record_visualization_data(self, conscious: bool):
        """Record data for visualization"""
        self.visualization_data['time'].append(self.time)
        
        # Record voltages (sample of neurons)
        sample_neurons = self.ensemble.neurons[:100]  # First 100 neurons
        voltages = [n.V for n in sample_neurons]
        self.visualization_data['voltages'].append(voltages)
        
        # Record spike counts
        recent_spikes = [(t, neurons) for t, neurons in self.ensemble.spike_history 
                        if t > self.time - 1.0]  # Last 1 ms
        spike_count = sum(len(neurons) for t, neurons in recent_spikes)
        self.visualization_data['spikes'].append(spike_count)
        
        # Record firing rates
        firing_rates = [n.firing_rate for n in sample_neurons]
        self.visualization_data['firing_rates'].append(np.mean(firing_rates))
        
        # Record metabolic rate
        metabolic_rate = np.mean([n.metabolic_rate for n in sample_neurons])
        self.visualization_data['metabolic_rate'].append(metabolic_rate)
        
        # Record dopamine level
        self.visualization_data['dopamine'].append(self.ensemble.dopamine_level)
        
        # Record phi (integrated information)
        phi = self.workspace.calculate_integrated_information()
        self.visualization_data['phi'].append(phi)
        
        # Record conscious content
        if conscious and self.workspace.conscious_content:
            content_type = self.workspace.conscious_content.get('type', 'none')
            self.visualization_data['conscious_content'].append(content_type)
        else:
            self.visualization_data['conscious_content'].append('none')
        
        # Record region activities
        for region in BrainRegion:
            activity = self.ensemble.get_region_activity(region)
            if activity:
                self.visualization_data['region_activities'][region].append(
                    activity.get('mean_voltage', 0.0)
                )
            else:
                self.visualization_data['region_activities'][region].append(0.0)

# ==========================================
# VIII. VISUALIZATION AND ANALYSIS
# ==========================================

class NeuralEnsembleVisualizer:
    """Visualization tools for the neural ensemble"""
    
    @staticmethod
    def plot_comprehensive_report(simulation: NeuralEnsembleSimulation):
        """Generate comprehensive visualization report"""
        data = simulation.visualization_data
        
        fig = plt.figure(figsize=(20, 16))
        
        # 1. Neural Activity Raster
        ax1 = plt.subplot(4, 4, 1)
        if data['spikes']:
            ax1.plot(data['time'], data['spikes'], 'k-', alpha=0.7, linewidth=0.5)
        ax1.set_xlabel('Time (ms)')
        ax1.set_ylabel('Spike Count')
        ax1.set_title('I. Population Spike Count')
        ax1.grid(True, alpha=0.3)
        
        # 2. Membrane Potentials
        ax2 = plt.subplot(4, 4, 2)
        if data['voltages']:
            voltages_array = np.array(data['voltages'])
            for i in range(min(10, voltages_array.shape[1])):
                ax2.plot(data['time'], voltages_array[:, i], alpha=0.5, linewidth=0.5)
        ax2.set_xlabel('Time (ms)')
        ax2.set_ylabel('Voltage (mV)')
        ax2.set_title('II. Sample Neuron Voltages')
        ax2.grid(True, alpha=0.3)
        
        # 3. Firing Rates
        ax3 = plt.subplot(4, 4, 3)
        ax3.plot(data['time'], data['firing_rates'], 'b-', alpha=0.7)
        ax3.set_xlabel('Time (ms)')
        ax3.set_ylabel('Firing Rate (Hz)')
        ax3.set_title('III. Population Firing Rate')
        ax3.grid(True, alpha=0.3)
        
        # 4. Metabolic Rate
        ax4 = plt.subplot(4, 4, 4)
        ax4.plot(data['time'], data['metabolic_rate'], 'g-', alpha=0.7)
        ax4.set_xlabel('Time (ms)')
        ax4.set_ylabel('Metabolic Rate')
        ax4.set_title('IV. Metabolic Activity')
        ax4.grid(True, alpha=0.3)
        
        # 5. Dopamine Level
        ax5 = plt.subplot(4, 4, 5)
        ax5.plot(data['time'], data['dopamine'], 'orange', alpha=0.7)
        ax5.set_xlabel('Time (ms)')
        ax5.set_ylabel('Dopamine Level')
        ax5.set_title('V. Dopamine (Reward Signal)')
        ax5.grid(True, alpha=0.3)
        
        # 6. Integrated Information (Φ)
        ax6 = plt.subplot(4, 4, 6)
        ax6.plot(data['time'], data['phi'], 'purple', alpha=0.7)
        ax6.set_xlabel('Time (ms)')
        ax6.set_ylabel('Φ (Integrated Information)')
        ax6.set_title('VI. Consciousness Proxy (Φ)')
        ax6.grid(True, alpha=0.3)
        
        # 7. Conscious Content
        ax7 = plt.subplot(4, 4, 7)
        content_types = ['sensory', 'memory', 'executive', 'none']
        colors = {'sensory': 'blue', 'memory': 'green', 'executive': 'red', 'none': 'gray'}
        
        for i, content in enumerate(data['conscious_content']):
            ax7.scatter(data['time'][i], 0, color=colors.get(content, 'gray'), 
                       s=10, alpha=0.5)
        
        ax7.set_xlabel('Time (ms)')
        ax7.set_ylabel('Conscious Content')
        ax7.set_title('VII. Conscious Content Type')
        ax7.set_yticks([])
        
        # 8. Region Activities
        ax8 = plt.subplot(4, 4, 8)
        regions_to_plot = list(BrainRegion)[:5]  # First 5 regions
        colors = plt.cm.Set3(np.linspace(0, 1, len(regions_to_plot)))
        
        for i, region in enumerate(regions_to_plot):
            if region in data['region_activities']:
                ax8.plot(data['time'], data['region_activities'][region], 
                        color=colors[i], label=region.name, alpha=0.7)
        
        ax8.set_xlabel('Time (ms)')
        ax8.set_ylabel('Mean Voltage (mV)')
        ax8.set_title('VIII. Region Activities')
        ax8.legend(fontsize=8, loc='upper right')
        ax8.grid(True, alpha=0.3)
        
        # 9. Small-World Network Visualization
        ax9 = plt.subplot(4, 4, (9, 10))
        # Plot connectivity matrix
        connectivity = simulation.ensemble.connectivity[:50, :50]  # First 50 neurons
        im = ax9.imshow(connectivity, cmap='viridis', aspect='auto')
        plt.colorbar(im, ax=ax9)
        ax9.set_xlabel('Presynaptic Neuron')
        ax9.set_ylabel('Postsynaptic Neuron')
        ax9.set_title('IX. Connectivity Matrix (50x50 subset)')
        
        # 10. Phase Space
        ax10 = plt.subplot(4, 4, (11, 12))
        if len(data['voltages']) > 10:
            voltages_array = np.array(data['voltages'])
            if voltages_array.shape[1] >= 2:
                ax10.scatter(voltages_array[:, 0], voltages_array[:, 1], 
                           c=data['time'], cmap='viridis', s=1, alpha=0.5)
                ax10.set_xlabel('Neuron 1 Voltage (mV)')
                ax10.set_ylabel('Neuron 2 Voltage (mV)')
                ax10.set_title('X. Neural Phase Space')
        
        # 11. Power Spectrum
        ax11 = plt.subplot(4, 4, 13)
        if data['firing_rates'] and len(data['firing_rates']) > 1:
            # Compute power spectrum
            rates = np.array(data['firing_rates'])  # Convert to numpy array for signal.welch
            
            # Calculate sampling frequency from time data
            if len(data['time']) > 1:
                dt_avg = data['time'][1] - data['time'][0]
                if dt_avg > 0:
                    fs = 1000.0 / dt_avg  # Sampling frequency in Hz
                    
                    # Compute Welch's periodogram
                    # nperseg must be <= len(rates)
                    nperseg = min(256, len(rates))
                    f, Pxx = signal.welch(rates, fs=fs, nperseg=nperseg)
                    
                    ax11.semilogy(f, Pxx, 'b-', alpha=0.7)
                    ax11.set_xlabel('Frequency (Hz)')
                    ax11.set_ylabel('Power')
                    ax11.set_title('XI. Power Spectrum')
                    ax11.grid(True, alpha=0.3)
        
        # 12. Free Energy Minimization
        ax12 = plt.subplot(4, 4, 14)
        # Plot free energy if available
        ax12.set_xlabel('Time (ms)')
        ax12.set_ylabel('Free Energy')
        ax12.set_title('XII. Free Energy Minimization')
        ax12.grid(True, alpha=0.3)
        
        plt.tight_layout()
        # Add explicit spacing to prevent overlap
        plt.subplots_adjust(hspace=0.5, wspace=0.3)
        plt.show()
    
    @staticmethod
    def plot_network_analysis(ensemble: NeuralEnsemble):
        """Plot network analysis results"""
        fig, axes = plt.subplots(2, 3, figsize=(15, 10))
        
        # 1. Degree distribution
        ax1 = axes[0, 0]
        degrees = np.sum(ensemble.connectivity > 0, axis=1)
        ax1.hist(degrees, bins=30, alpha=0.7, edgecolor='black')
        ax1.set_xlabel('Degree')
        ax1.set_ylabel('Count')
        ax1.set_title('Degree Distribution')
        ax1.grid(True, alpha=0.3)
        
        # 2. Eigenvector centrality
        ax2 = axes[0, 1]
        if ensemble.eigenvector_centrality is not None:
            ax2.hist(ensemble.eigenvector_centrality, bins=30, alpha=0.7, edgecolor='black')
            ax2.set_xlabel('Eigenvector Centrality')
            ax2.set_ylabel('Count')
            ax2.set_title('Centrality Distribution')
            ax2.grid(True, alpha=0.3)
        
        # 3. Small-world properties
        ax3 = axes[0, 2]
        sigma = ensemble.small_world_index
        ax3.bar(['Small-World\nIndex (σ)'], [sigma], alpha=0.7, color='blue')
        ax3.set_ylabel('σ value')
        ax3.set_title(f'Small-World Index: {sigma:.3f}')
        ax3.grid(True, alpha=0.3)
        
        # 4. Rich-club coefficient
        ax4 = axes[1, 0]
        phi = ensemble.rich_club_coefficient
        ax4.bar(['Rich-Club\nCoefficient (Φ)'], [phi], alpha=0.7, color='green')
        ax4.set_ylabel('Φ value')
        ax4.set_title(f'Rich-Club Coefficient: {phi:.3f}')
        ax4.grid(True, alpha=0.3)
        
        # 5. Hub neurons
        ax5 = axes[1, 1]
        hub_count = len(ensemble.hub_neurons) if hasattr(ensemble, 'hub_neurons') else 0
        ax5.bar(['Hub Neurons'], [hub_count], alpha=0.7, color='red')
        ax5.set_ylabel('Count')
        ax5.set_title(f'Hub Neurons: {hub_count}')
        ax5.grid(True, alpha=0.3)
        
        # 6. Region connectivity
        ax6 = axes[1, 2]
        regions = list(BrainRegion)
        region_degrees = []
        
        for region in regions:
            region_neurons = [n.id for n in ensemble.neurons if n.region == region]
            if region_neurons:
                avg_degree = np.mean(degrees[region_neurons])
                region_degrees.append(avg_degree)
            else:
                region_degrees.append(0)
        
        ax6.bar(range(len(regions)), region_degrees, alpha=0.7)
        ax6.set_xlabel('Brain Region')
        ax6.set_ylabel('Average Degree')
        ax6.set_title('Region Connectivity')
        ax6.set_xticks(range(len(regions)))
        ax6.set_xticklabels([r.name[:3] for r in regions], rotation=45, ha='right')
        ax6.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.subplots_adjust(hspace=0.4, wspace=0.3)
        plt.show()

# ==========================================
# IX. MAIN EXECUTION
# ==========================================

def run_complete_simulation():
    """Run a complete simulation with visualization"""
    logging.info("=" * 60)
    logging.info("NEURAL ENSEMBLE ORCHESTRATION SIMULATION")
    logging.info("Modeling the Human Nervous System as a Distributed Ensemble")
    logging.info("=" * 60)

    try:
        # Create simulation with smaller size for testing
        simulation = NeuralEnsembleSimulation(
            num_neurons=250,    # Reduced from 500 for faster execution
            num_astrocytes=125  # Reduced from 250
        )

        # Define task sequence
        tasks = [
            {
                'name': 'sensory_processing',
                'stimulus_type': 'sensory_activation',
                'amplitude': 15.0,
                'duration': 30.0,
                'reward': 1.0,
                'goal': 'sensory_processing',
                'completion_criteria': {
                    'min_activity': {
                        'region': BrainRegion.SENSORY_CORTEX,
                        'threshold': -55.0
                    }
                }
            },
            {
                'name': 'pattern_recognition',
                'stimulus_type': 'pattern_recognition',
                'pattern': np.random.randn(100),
                'duration': 30.0,
                'reward': 2.0,
                'goal': 'pattern_recognition',
                'completion_criteria': {
                    'min_activity': {
                        'region': BrainRegion.ASSOCIATION_CORTEX,
                        'threshold': -50.0
                    }
                }
            },
            {
                'name': 'executive_decision',
                'stimulus_type': 'sensory_activation',
                'amplitude': 10.0,
                'duration': 40.0,
                'reward': 3.0,
                'goal': 'executive_decision',
                'completion_criteria': {
                    'min_activity': {
                        'region': BrainRegion.PREFRONTAL_CORTEX,
                        'threshold': -45.0
                    }
                }
            }
        ]

        # Run simulation
        logging.info("\nStarting simulation...")
        data = simulation.run(duration_ms=250.0, task_sequence=tasks)

        # Generate visualizations
        logging.info("\nGenerating visualizations...")
        NeuralEnsembleVisualizer.plot_comprehensive_report(simulation)
        NeuralEnsembleVisualizer.plot_network_analysis(simulation.ensemble)

        # Print summary statistics
        _print_simulation_summary(simulation, data)

        # Save data for later analysis
        logging.info("\nSaving simulation data...")
        _save_simulation_data(data)

        return simulation, data

    except Exception as e:
        logging.error(f"Simulation failed: {e}")
        raise
    
    conscious_contents = data['conscious_content']
    content_counts = {}
    for content in conscious_contents:
        content_counts[content] = content_counts.get(content, 0) + 1
    
    logging.info(f"  • Conscious episodes: {sum(1 for c in conscious_contents if c != 'none')}")
    for content, count in content_counts.items():
        logging.info(f"    - {content}: {count} frames ({count/len(conscious_contents)*100:.1f}%)")
    
    # Neuromodulator statistics
    logging.info(f"\nNeuromodulator Statistics:")
    logging.info(f"  • Mean dopamine: {np.mean(data['dopamine']):.3f}")
    logging.info(f"  • Max dopamine: {np.max(data['dopamine']):.3f}")
    
    # Metabolic statistics
    logging.info(f"\nMetabolic Statistics:")
    logging.info(f"  • Mean metabolic rate: {np.mean(data['metabolic_rate']):.3f}")
    logging.info(f"  • Total ATP consumption: {np.sum(data['metabolic_rate']):.1f}")
    
    logging.info("\n" + "=" * 60)
    logging.info("Simulation complete. Data available for further analysis.")

    return simulation, data

def _print_simulation_summary(simulation: NeuralEnsembleSimulation, data: Dict) -> None:
    """Print comprehensive simulation summary"""
    logging.info("\n" + "=" * 60)
    logging.info("SIMULATION SUMMARY")
    logging.info("=" * 60)

    ensemble = simulation.ensemble

    # Network statistics
    logging.info("Network Statistics:")
    logging.info(f"  • Total neurons: {ensemble.num_neurons}")
    logging.info(f"  • Total astrocytes: {ensemble.num_astrocytes}")
    logging.info(f"  • Small-world index (σ): {ensemble.small_world_index:.3f}")
    logging.info(f"  • Rich-club coefficient (Φ): {ensemble.rich_club_coefficient:.3f}")
    logging.info(f"  • Hub neurons: {len(ensemble.hub_neurons) if hasattr(ensemble, 'hub_neurons') else 0}")

    # Activity statistics
    total_spikes = sum(data['spikes'])
    logging.info("\nActivity Statistics:")
    logging.info(f"  • Total spikes: {total_spikes}")
    logging.info(f"  • Mean firing rate: {np.mean(data['firing_rates']):.2f} Hz")
    logging.info(f"  • Peak firing rate: {np.max(data['firing_rates']):.2f} Hz")

    # Consciousness metrics
    phi_values = data['phi']
    logging.info("\nConsciousness Metrics:")
    logging.info(f"  • Mean Φ (integrated information): {np.mean(phi_values):.4f}")
    logging.info(f"  • Max Φ: {np.max(phi_values):.4f}")

    conscious_contents = data['conscious_content']
    content_counts = {}
    for content in conscious_contents:
        content_counts[content] = content_counts.get(content, 0) + 1

    logging.info(f"  • Conscious episodes: {sum(1 for c in conscious_contents if c != 'none')}")
    for content, count in content_counts.items():
        logging.info(f"    - {content}: {count} frames ({count/len(conscious_contents)*100:.1f}%)")

    # Neuromodulator statistics
    logging.info("\nNeuromodulator Statistics:")
    logging.info(f"  • Mean dopamine: {np.mean(data['dopamine']):.3f}")
    logging.info(f"  • Max dopamine: {np.max(data['dopamine']):.3f}")

    # Metabolic statistics
    logging.info("\nMetabolic Statistics:")

    logging.info("\n" + "=" * 60)
    logging.info("Simulation complete. Data available for further analysis.")

def _save_simulation_data(data: Dict) -> None:
    """Save simulation data to file"""
    try:
        np.savez('neural_ensemble_simulation.npz',
                 time=data['time'],
                 spikes=data['spikes'],
                 firing_rates=data['firing_rates'],
                 dopamine=data['dopamine'],
                 phi=data['phi'],
                 conscious_content=data['conscious_content'])
        logging.info("Data saved to 'neural_ensemble_simulation.npz'")
    except Exception as e:
        logging.error(f"Failed to save data: {e}")

if __name__ == "__main__":
    # Run the complete simulation
    simulation, data = run_complete_simulation()
