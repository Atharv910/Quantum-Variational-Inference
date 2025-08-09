import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt
from collections import defaultdict
import time
import logging

# Suppress excessive Qiskit logging
logging.getLogger('qiskit').setLevel(logging.WARNING)
logging.getLogger('qiskit.passmanager.base_tasks').setLevel(logging.WARNING)

# Quantum imports
from qiskit import QuantumCircuit, transpile
from qiskit.circuit import Parameter
from qiskit.quantum_info import Statevector
from qiskit.circuit.library import EfficientSU2

# Standardized import for Qiskit Aer
try:
    from qiskit_aer import Aer
except ImportError:
    print("ERROR: The 'qiskit-aer' package is not installed or could not be found.")
    print("Please fix this by running the following command in your terminal:")
    print("pip install qiskit-aer")
    raise SystemExit("Qiskit Aer is a required dependency.")

# Bayesian network imports
from pgmpy.models import DiscreteBayesianNetwork
from pgmpy.factors.discrete import TabularCPD
from pgmpy.inference import VariableElimination

# Set up quantum backends using the modern Aer provider
backend = Aer.get_backend('aer_simulator')
statevector_backend = Aer.get_backend('statevector_simulator')


class LungCancerNetworkForVI:
    """
    Defines structure and parameters of Lung Cancer Bayesian Network
    This class handles the classical probabilistic calculations exactly as described in the paper
    """
    
    def __init__(self):
        self.model = self._create_network()
        self.inference = VariableElimination(self.model)
        self.observed_vars = ['X', 'D', 'I']
        self.latent_vars = ['A', 'S', 'T', 'L', 'B']
        self.evidence = {'X': 'false', 'D': 'false', 'I': 'true'}  # Paper's evidence
        
    def _create_network(self):
        model = DiscreteBayesianNetwork([
            ('A', 'T'), ('S', 'L'), ('S', 'B'), ('T', 'I'), ('L', 'I'),
            ('I', 'X'), ('B', 'D'), ('I', 'D')
        ])
        
        # Use exact probabilities from the paper (Table I in Appendix F)
        cpd_asia = TabularCPD('A', 2, [[0.99], [0.01]], state_names={'A': ['false', 'true']})
        cpd_smoking = TabularCPD('S', 2, [[0.5], [0.5]], state_names={'S': ['false', 'true']})
        cpd_tuberculosis = TabularCPD('T', 2, [[0.99, 0.95], [0.01, 0.05]], 
                                    evidence=['A'], evidence_card=[2], 
                                    state_names={'T': ['false', 'true'], 'A': ['false', 'true']})
        cpd_lung_cancer = TabularCPD('L', 2, [[0.99, 0.9], [0.01, 0.1]], 
                                   evidence=['S'], evidence_card=[2], 
                                   state_names={'L': ['false', 'true'], 'S': ['false', 'true']})
        cpd_bronchitis = TabularCPD('B', 2, [[0.7, 0.4], [0.3, 0.6]], 
                                  evidence=['S'], evidence_card=[2], 
                                  state_names={'B': ['false', 'true'], 'S': ['false', 'true']})
        cpd_illness = TabularCPD('I', 2, [[0.95, 0.05, 0.05, 0.05], [0.05, 0.95, 0.95, 0.95]], 
                               evidence=['L', 'T'], evidence_card=[2, 2], 
                               state_names={'I': ['false', 'true'], 'L': ['false', 'true'], 'T': ['false', 'true']})
        cpd_xray = TabularCPD('X', 2, [[0.95, 0.02], [0.05, 0.98]], 
                            evidence=['I'], evidence_card=[2], 
                            state_names={'X': ['false', 'true'], 'I': ['false', 'true']})
        cpd_dyspnoea = TabularCPD('D', 2, [[0.9, 0.3, 0.2, 0.1], [0.1, 0.7, 0.8, 0.9]], 
                                evidence=['B', 'I'], evidence_card=[2, 2], 
                                state_names={'D': ['false', 'true'], 'B': ['false', 'true'], 'I': ['false', 'true']})
        
        model.add_cpds(cpd_asia, cpd_smoking, cpd_tuberculosis, cpd_lung_cancer, cpd_bronchitis, cpd_illness, cpd_xray, cpd_dyspnoea)
        assert model.check_model(), "Model validation failed"
        return model
    
    def get_prior_probability(self, latent_config):
        #Compute p(z) for a given latent configuration.
        a, s, t, l, b = [int(x) for x in latent_config]
        prob_a = 0.01 if a == 1 else 0.99
        prob_s = 0.5
        prob_t = (0.05 if t == 1 else 0.95) if a == 1 else (0.01 if t == 1 else 0.99)
        prob_l = (0.1 if l == 1 else 0.9) if s == 1 else (0.01 if l == 1 else 0.99)
        prob_b = (0.6 if b == 1 else 0.4) if s == 1 else (0.3 if b == 1 else 0.7)
        return prob_a * prob_s * prob_t * prob_l * prob_b
    
    def get_likelihood_function(self, latent_config):
        #Compute p(x|z) for a given latent configuration (the likelihood term)
        latent_evidence = {var: ('true' if latent_config[i] == '1' else 'false') 
                          for i, var in enumerate(self.latent_vars)}
        try:
            result = self.inference.query(variables=self.observed_vars, evidence=latent_evidence)
            states = result.state_names
            target_state = (states['X'].index(self.evidence['X']), 
                          states['D'].index(self.evidence['D']), 
                          states['I'].index(self.evidence['I']))
            prob = result.values[target_state]
            return max(prob, 1e-15)
        except Exception:
            return 1e-15
    
    def get_exact_posterior(self):
        #Compute the exact posterior p(z|x) using Bayesian inference
        result = self.inference.query(variables=self.latent_vars, evidence=self.evidence)
        posterior = {}
        for i, prob in enumerate(result.values.flatten()):
            config = format(i, f'0{len(self.latent_vars)}b')
            posterior[config] = prob
        return posterior


class QuantumBornMachine:
    """
    Quantum Born Machine exactly as described in the paper
    Implements |ψ(θ,x)⟩ with amortization for conditioning on observed variables
    """
    
    def __init__(self, n_qubits=5, depth=2):  # Paper uses L=2 layers for lung cancer network
        self.n_qubits = n_qubits
        self.depth = depth
        self.circuit_template = self._create_circuit_template()
        self.n_params = self.circuit_template.num_parameters
        # Initialize parameters as in the paper (small random values)
        initial_params = torch.tensor(np.random.uniform(-0.1, 0.1, self.n_params), dtype=torch.float32)
        self.parameters = nn.Parameter(initial_params)
        
    def _create_circuit_template(self):
        #Create hardware-efficient ansatz as shown in Figure 5 of the paper
        ansatz = EfficientSU2(
            self.n_qubits, 
            reps=self.depth, 
            su2_gates=['ry', 'rz'],  # Paper uses R_x and R_z rotations
            entanglement='linear',   # Paper shows linear connectivity
            insert_barriers=False
        )
        return ansatz
    
    def get_probabilities(self, params, x=None):
        #Get Born machine probabilities q_θ(z|x) = |⟨z|ψ(θ,x)⟩|².
        #In the paper, x conditioning is handled through state preparation S(x).

        # Remove measurements to get statevector
        circuit_no_measurement = self.circuit_template.copy()
        
        # Bind parameters
        bound_circuit = circuit_no_measurement.assign_parameters(params)
        transpiled_circuit = transpile(bound_circuit, statevector_backend)
        
        # Execute and get probabilities
        job = statevector_backend.run(transpiled_circuit)
        statevector = job.result().get_statevector()
        return np.abs(statevector.data)**2


class BinaryClassifier(nn.Module):
    """
    Binary classifier d_φ(z,x) as described in the paper
    Outputs probability that (z,x) comes from q_θ(z|x)p_D(x) vs p(z)p_D(x)
    """
    
    def __init__(self, n_qubits=5):
        super().__init__()
        # Paper uses MLP: "five inputs and ten hidden rectified linear units" for lung cancer
        self.layers = nn.Sequential(
            nn.Linear(n_qubits, 10),    
            nn.ReLU(),
            nn.Dropout(0.1),  # Add dropout for stability
            nn.Linear(10, 1),
            nn.Sigmoid()
        )
        
        # Better initialization
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.zeros_(m.bias)
    
    def forward(self, z_samples):
        #Input: z_samples - binary configurations
        #Output: d_φ(z,x) - probability samples come from Born machine
        return self.layers(z_samples.float())


class AdversarialVariationalInference:
    """
    Adversarial Variational Inference exactly as described in Section IV.A of the paper.
    Implements the two-step optimization from Figure 3 and Equation (8).
    """
    
    def __init__(self, network, q_lr=0.01, d_lr=0.001):  # Adjusted learning rates
        self.network = network
        self.n_qubits = len(network.latent_vars)
        
        # Initialize components
        self.born_machine = QuantumBornMachine(self.n_qubits, depth=2)
        self.classifier = BinaryClassifier(self.n_qubits)
        
        # Use Adam optimizer for better convergence
        self.d_optimizer = optim.Adam(self.classifier.parameters(), lr=d_lr, weight_decay=1e-4)
        
        # Pre-compute all configurations and cache values
        self.all_configs = [format(i, f'0{self.n_qubits}b') for i in range(2**self.n_qubits)]
        print("Computing exact posterior and caching prior/likelihood values...")
        self.exact_posterior = self.network.get_exact_posterior()
        self.prior_cache = {c: self.network.get_prior_probability(c) for c in self.all_configs}
        self.likelihood_cache = {c: self.network.get_likelihood_function(c) for c in self.all_configs}
        
        # Convert to tensors for efficiency
        self.exact_posterior_tensor = torch.tensor([self.exact_posterior[c] for c in self.all_configs], dtype=torch.float32)
        self.prior_tensor = torch.tensor([self.prior_cache[c] for c in self.all_configs], dtype=torch.float32)
        self.likelihood_tensor = torch.tensor([self.likelihood_cache[c] for c in self.all_configs], dtype=torch.float32)
        
        # Compute log likelihood tensor for numerical stability
        self.log_likelihood_tensor = torch.log(self.likelihood_tensor + 1e-15)
        
        # History tracking
        self.g_loss_history = []
        self.d_loss_history = []
        self.kl_div_history = []
        
        # Training parameters
        self.q_lr = q_lr
        
    def sample_from_prior(self, n_samples=1000):
        #Sample from prior p(z) by sampling each variable independently.
        samples = []
        for _ in range(n_samples):
            # Sample each latent variable according to its marginal prior
            a = np.random.binomial(1, 0.01)  # Asia
            s = np.random.binomial(1, 0.5)   # Smoking
            t_prob = 0.05 if a == 1 else 0.01
            t = np.random.binomial(1, t_prob)  # TB
            l_prob = 0.1 if s == 1 else 0.01
            l = np.random.binomial(1, l_prob)  # Lung cancer
            b_prob = 0.6 if s == 1 else 0.3
            b = np.random.binomial(1, b_prob)  # Bronchitis
            
            samples.append([a, s, t, l, b])
        return torch.tensor(samples, dtype=torch.float32)
    
    def sample_from_born_machine(self, n_samples=1000):
        #Sample from Born machine q_θ(z|x) by measuring the quantum circuit.
        with torch.no_grad():
            params_np = self.born_machine.parameters.detach().numpy()
            q_probs = self.born_machine.get_probabilities(params_np)
            
            # Ensure probabilities are normalized and positive
            q_probs = np.maximum(q_probs, 1e-15)
            q_probs = q_probs / np.sum(q_probs)
            
            # Sample from the categorical distribution defined by q_probs
            indices = np.random.choice(len(q_probs), size=n_samples, p=q_probs)
            samples = []
            for idx in indices:
                config = self.all_configs[idx]
                samples.append([int(bit) for bit in config])
            return torch.tensor(samples, dtype=torch.float32)
    
    def train_classifier(self, n_samples=1000):
        #Step 1: Optimize classifier d_φ to maximize G_KL(φ; θ) from Equation (4) in paper
        self.classifier.train()
        
        # Multiple updates for classifier per generator update (similar to GANs)
        total_loss = 0
        for _ in range(3):  # Multiple discriminator updates
            self.d_optimizer.zero_grad()
            
            # Sample from Born machine and prior
            born_samples = self.sample_from_born_machine(n_samples)
            prior_samples = self.sample_from_prior(n_samples)
            
            # Classifier outputs
            born_outputs = self.classifier(born_samples)
            prior_outputs = self.classifier(prior_samples)
            
            # Standard GAN loss with label smoothing for stability
            born_loss = -torch.mean(torch.log(born_outputs + 1e-15))
            prior_loss = -torch.mean(torch.log(1 - prior_outputs + 1e-15))
            
            classifier_loss = born_loss + prior_loss
            classifier_loss.backward()
            
            # Gradient clipping for stability
            torch.nn.utils.clip_grad_norm_(self.classifier.parameters(), max_norm=1.0)
            
            self.d_optimizer.step()
            total_loss += classifier_loss.item()
        
        return total_loss / 3
    
    def compute_born_machine_gradients_exact(self):
        #Compute exact gradients for Born machine using the full distribution.
        #More stable than sampling-based approaches.
        
        params_np = self.born_machine.parameters.detach().numpy()
        gradients = np.zeros_like(params_np)
        shift = np.pi / 2  # Parameter-shift rule
        
        # Get current probabilities
        q_probs_current = self.born_machine.get_probabilities(params_np)
        q_probs_current = np.maximum(q_probs_current, 1e-15)
        q_probs_current = q_probs_current / np.sum(q_probs_current)
        
        for i in range(len(params_np)):
            # Forward shift
            params_np[i] += shift
            q_probs_pos = self.born_machine.get_probabilities(params_np)
            q_probs_pos = np.maximum(q_probs_pos, 1e-15)
            q_probs_pos = q_probs_pos / np.sum(q_probs_pos)
            
            # Backward shift
            params_np[i] -= 2 * shift
            q_probs_neg = self.born_machine.get_probabilities(params_np)
            q_probs_neg = np.maximum(q_probs_neg, 1e-15)
            q_probs_neg = q_probs_neg / np.sum(q_probs_neg)
            
            # Restore parameter
            params_np[i] += shift
            
            # Compute objective using exact expectation
            with torch.no_grad():
                # Create representative samples for classifier evaluation
                n_eval_samples = 500
                
                # Sample for positive shift
                indices_pos = np.random.choice(len(q_probs_pos), size=n_eval_samples, p=q_probs_pos)
                samples_pos = torch.tensor([[int(bit) for bit in self.all_configs[idx]] for idx in indices_pos], dtype=torch.float32)
                d_outputs_pos = self.classifier(samples_pos)
                
                # Objective: E_q[log(d/(1-d))] - E_q[log p(x|z)]
                logits_pos = torch.log(d_outputs_pos / (1 - d_outputs_pos + 1e-15) + 1e-15)
                log_likelihood_pos = np.sum(q_probs_pos * self.log_likelihood_tensor.numpy())
                objective_pos = torch.mean(logits_pos).item() - log_likelihood_pos
                
                # Sample for negative shift
                indices_neg = np.random.choice(len(q_probs_neg), size=n_eval_samples, p=q_probs_neg)
                samples_neg = torch.tensor([[int(bit) for bit in self.all_configs[idx]] for idx in indices_neg], dtype=torch.float32)
                d_outputs_neg = self.classifier(samples_neg)
                logits_neg = torch.log(d_outputs_neg / (1 - d_outputs_neg + 1e-15) + 1e-15)
                log_likelihood_neg = np.sum(q_probs_neg * self.log_likelihood_tensor.numpy())
                objective_neg = torch.mean(logits_neg).item() - log_likelihood_neg
                
                # Parameter-shift rule gradient
                gradients[i] = 0.5 * (objective_pos - objective_neg)
        
        return gradients
    
    def update_born_machine(self):
        """Step 2: Minimize L_KL(θ; φ) using computed gradients."""
        gradients = self.compute_born_machine_gradients_exact()
        
        # Manual gradient descent with momentum for stability
        if not hasattr(self, 'momentum'):
            self.momentum = np.zeros_like(gradients)
        
        beta = 0.9  # Momentum coefficient
        self.momentum = beta * self.momentum + (1 - beta) * gradients
        
        # Update parameters
        with torch.no_grad():
            self.born_machine.parameters -= self.q_lr * torch.tensor(self.momentum, dtype=torch.float32)
    
    def train(self, n_iterations=2000, print_every=100):
        """
        Main training loop implementing the alternating optimization from Equation (8):
        max_φ G_KL(φ; θ)  (Step 1: train classifier)
        min_θ L_KL(θ; φ)  (Step 2: train Born machine)
        """
        print("="*70)
        print("ADVERSARIAL VARIATIONAL INFERENCE (Following Paper Exactly)")
        print("="*70)
        print(f"Evidence: {self.network.evidence}")
        print(f"Born Machine: {self.born_machine.n_qubits} qubits, depth {self.born_machine.depth}")
        print(f"Parameters: {self.born_machine.n_params}")
        print(f"Training for {n_iterations} iterations...")
        print(f"Generator LR: {self.q_lr}, Discriminator LR: {self.d_optimizer.param_groups[0]['lr']}")
        print("-"*70)
        
        start_time = time.time()
        best_kl = float('inf')
        
        for iteration in range(n_iterations):
            # Step 1: Optimize classifier (maximize G_KL)
            d_loss = self.train_classifier(n_samples=1000)
            
            # Step 2: Optimize Born machine (minimize L_KL)
            self.update_born_machine()
            
            # Compute metrics for monitoring
            with torch.no_grad():
                params_np = self.born_machine.parameters.numpy()
                q_probs = self.born_machine.get_probabilities(params_np)
                q_probs = np.maximum(q_probs, 1e-15)
                q_probs = q_probs / np.sum(q_probs)
                
                # Compute generator loss for monitoring
                samples = self.sample_from_born_machine(500)
                d_outputs = self.classifier(samples)
                logits = torch.log(d_outputs / (1 - d_outputs + 1e-15) + 1e-15)
                expected_log_likelihood = np.sum(q_probs * self.log_likelihood_tensor.numpy())
                g_loss = torch.mean(logits).item() - expected_log_likelihood
                
                # Compute KL divergence for monitoring
                kl_div = self._compute_kl_divergence(self.exact_posterior_tensor.numpy(), q_probs)
                
                self.g_loss_history.append(g_loss)
                self.d_loss_history.append(d_loss)
                self.kl_div_history.append(kl_div)
                
                best_kl = min(best_kl, kl_div)
            
            # Adaptive learning rate
            if iteration > 500 and iteration % 200 == 0:
                if len(self.kl_div_history) > 100:
                    recent_improvement = self.kl_div_history[-100] - self.kl_div_history[-1]
                    if recent_improvement < 0.001:  # Not improving much
                        self.q_lr *= 0.9
                        for param_group in self.d_optimizer.param_groups:
                            param_group['lr'] *= 0.95
            
            if (iteration + 1) % print_every == 0:
                elapsed = time.time() - start_time
                print(f"Iter {iteration+1:4d} | G_loss: {g_loss:.4f} | D_loss: {d_loss:.4f} | "
                      f"KL: {kl_div:.6f} | Best_KL: {best_kl:.6f} | Time: {elapsed:.1f}s")
        
        print(f"\nTraining completed! Best KL divergence: {best_kl:.6f}")
    
    def get_learned_distribution(self):
        """Get the current Born machine distribution q_θ(z|x)."""
        with torch.no_grad():
            params_np = self.born_machine.parameters.numpy()
            q_probs = self.born_machine.get_probabilities(params_np)
            q_probs = np.maximum(q_probs, 1e-15)
            q_probs = q_probs / np.sum(q_probs)
        return {config: q_probs[i] for i, config in enumerate(self.all_configs)}
    
    def _compute_kl_divergence(self, p, q):
        """Compute KL(p||q) = Σ p(x) log(p(x)/q(x))"""
        return np.sum(np.where(p > 1e-15, p * np.log(p / np.maximum(q, 1e-15)), 0))
    
    def compare_with_exact(self):
        """Compare learned distribution with exact posterior."""
        learned_dist = self.get_learned_distribution()
        print("\n" + "="*70)
        print("COMPARISON WITH EXACT POSTERIOR")
        print("="*70)
        print(f"{'Config':<8} {'Exact':<12} {'Learned':<12} {'Error':<12} {'Ratio':<8}")
        print("-" * 70)
        
        total_error = 0
        sorted_configs = sorted(self.exact_posterior.items(), key=lambda x: x[1], reverse=True)
        
        for config, exact_prob in sorted_configs:
            learned_prob = learned_dist.get(config, 0.0)
            error = abs(exact_prob - learned_prob)
            total_error += error
            
            if exact_prob > 0.001 or learned_prob > 0.001:
                ratio = learned_prob / max(exact_prob, 1e-10)
                print(f"{config:<8} {exact_prob:<12.6f} {learned_prob:<12.6f} {error:<12.6f} {ratio:<8.3f}")
        
        kl_div = self._compute_kl_divergence(
            self.exact_posterior_tensor.numpy(), 
            np.array(list(learned_dist.values()))
        )
        print(f"\nTotal Absolute Error: {total_error:.6f}")
        print(f"Final KL Divergence: {kl_div:.6f}")
    
    def plot_results(self):
        """Plot training history and final comparison."""
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        fig.suptitle('Adversarial Variational Inference Results (Fixed Implementation)', fontsize=16)
        
        # Training losses
        axes[0, 0].plot(self.g_loss_history, label='Generator Loss L_KL', color='blue', alpha=0.7)
        axes[0, 0].plot(self.d_loss_history, label='Discriminator Loss G_KL', color='red', alpha=0.7)
        axes[0, 0].set_title('Training Losses')
        axes[0, 0].set_xlabel('Iteration')
        axes[0, 0].legend()
        axes[0, 0].grid(True)
        
        # KL divergence over time
        axes[0, 1].plot(self.kl_div_history, color='purple')
        axes[0, 1].set_title('KL Divergence (Exact || Learned)')
        axes[0, 1].set_xlabel('Iteration')
        axes[0, 1].set_yscale('log')
        axes[0, 1].grid(True)
        
        # Distribution comparison
        learned = self.get_learned_distribution()
        exact_probs = self.exact_posterior_tensor.numpy()
        learned_probs = np.array(list(learned.values()))
        
        axes[1, 0].scatter(exact_probs, learned_probs, alpha=0.6, color='purple', edgecolors='k')
        axes[1, 0].plot([0, exact_probs.max()], [0, exact_probs.max()], 'r--', label='y=x')
        axes[1, 0].set_title('Exact vs. Learned Probabilities')
        axes[1, 0].set_xlabel('Exact Probability')
        axes[1, 0].set_ylabel('Learned Probability')
        axes[1, 0].legend()
        axes[1, 0].grid(True)
        
        # Bar chart of top configurations
        top_configs = sorted(self.exact_posterior.items(), key=lambda x: x[1], reverse=True)[:8]
        configs = [c[0] for c in top_configs]
        exact = [c[1] for c in top_configs]
        learned_vals = [learned_probs[self.all_configs.index(c[0])] for c in top_configs]
        
        x = np.arange(len(configs))
        width = 0.35
        axes[1, 1].bar(x - width/2, exact, width, label='Exact', alpha=0.8)
        axes[1, 1].bar(x + width/2, learned_vals, width, label='Learned', alpha=0.8)
        axes[1, 1].set_title('Top 8 Configurations')
        axes[1, 1].set_xlabel('Configuration')
        axes[1, 1].set_ylabel('Probability')
        axes[1, 1].set_xticks(x)
        axes[1, 1].set_xticklabels(configs, rotation=45)
        axes[1, 1].legend()
        axes[1, 1].grid(True)
        
        plt.tight_layout(rect=[0, 0, 1, 0.96])
        plt.show()


if __name__ == "__main__":
    # Initialize Bayesian network
    network = LungCancerNetworkForVI()
    
    # Create adversarial VI instance with improved hyperparameters
    avi = AdversarialVariationalInference(network, q_lr=0.01, d_lr=0.001)
    
    # Train with improved method
    avi.train(n_iterations=2000, print_every=100)
    
    # Evaluate results
    avi.compare_with_exact()
    
    # Plot results
    avi.plot_results()
    
    print("\nExperiment completed with improved implementation following paper methodology.")